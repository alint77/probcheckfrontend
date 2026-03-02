"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- untied weights for token embedding and lm_head
- relu^2 activation in MLP
- norm after token embedding
- no learnable params in rmsnorm
- no bias in linear layers
- Group-Query Attention (GQA) support for more efficient inference
- Flash Attention 3 integration
- mHC-lite multi-stream residual connections (optional, toggle USE_MHC_LITE)
"""

from functools import partial
from dataclasses import dataclass
from contextlib import nullcontext
import math
from itertools import permutations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from nanochat.common import get_dist_info, print0
from nanochat.optim import MuonAdamW, DistMuonAdamW

# Our custom Flash Attention module that automatically uses FA3 on Hopper+ and SDPA fallback elsewhere
from nanochat.flash_attention import flash_attn

# =============================================================================
# mHC-lite toggle: set to True to wrap every transformer Block with mHC-lite
# multi-stream residual connections.  When False the model is identical to the
# vanilla GPT defined below.
# =============================================================================
USE_MHC_LITE = True

# Number of parallel mHC-lite streams.  4 is required for the Triton-fused path.
MHC_N_STREAMS = 4

# Use Triton-fused kernels for mHC-lite (CUDA + bfloat16 only, falls back to
# pure PyTorch automatically when conditions are not met).
MHC_TRITON_FUSED = True

# Checkpoint the mHC-lite pre-map and post-res stages to save activation memory.
# Trades compute for memory: recomputes these stages during backward.
MHC_ACTIVATION_CHECKPOINTING = True

# Inject x0 (initial embedding) into stream 0 before each mHC-lite block.
# This is the mHC-compatible version of x0_lambdas: only stream 0 gets the
# injection so we don't pollute streams 1..n-1 or break H_res's doubly-stochastic
# structure.  resid_lambdas remain disabled (they multiplicatively distort all
# streams before H_res).
USE_X0_LAMBDAS_WITH_MHC = False

# =============================================================================
# mHC-lite implementation
# Adapted from /workspace/flash-mHC/src/flash_mhc/block.py
# Paper: x_{l+1} = H^res_l @ x_l + H^post_l * f(H^pre_l @ x_l)
# =============================================================================

def _build_permutation_matrices(n: int) -> tuple[torch.Tensor, int]:
    """Return (n!, n*n) flattened permutation matrices and identity index."""
    perms = list(permutations(range(n)))
    mats = torch.zeros(len(perms), n * n)
    for i, perm in enumerate(perms):
        for row, col in enumerate(perm):
            mats[i, row * n + col] = 1.0
    return mats, 0  # identity is always first permutation


class MHCLiteBlock(nn.Module):
    """mHC-lite wrapper.

    Wraps a residual layer that maps (B, T, C) -> (B, T, C).
    Internally operates on streams of shape (B*T, n, C) or (T, n, C).

    Forward:
        x_streams: (..., n, C)  ->  (..., n, C)

    The wrapped layer receives a single (B, T, C) tensor (stream 0 weighted
    mix) and returns (B, T, C).
    """

    def __init__(self, n_streams: int, hidden_size: int, layer: nn.Module, triton_fused: bool = True, activation_checkpointing: bool = False) -> None:
        super().__init__()
        self.n = n_streams
        self.C = hidden_size
        self.nC = n_streams * hidden_size
        self.layer = layer
        self.triton_fused = triton_fused
        self.activation_checkpointing = activation_checkpointing

        n_fact = math.factorial(n_streams)
        self.n_fact = n_fact

        self.alpha_pre = nn.Parameter(torch.tensor([0.01]))
        self.alpha_post = nn.Parameter(torch.tensor([0.01]))
        self.alpha_res = nn.Parameter(torch.tensor([0.01]))

        total_out = n_streams + n_streams + n_fact
        self.W_all = nn.Linear(self.nC, total_out, bias=True)

        perm_flat, self.identity_idx = _build_permutation_matrices(n_streams)
        self.register_buffer("perm_mat", perm_flat)

    def _use_activation_checkpointing(self, x_streams: torch.Tensor) -> bool:
        return (
            self.activation_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and x_streams.requires_grad
        )

    # ------------------------------------------------------------------
    # PyTorch path (always works, any device/dtype)
    # ------------------------------------------------------------------

    def _mhc_coeffs(self, x_streams: torch.Tensor):
        """Compute h_pre, h_post, H_merged from x_streams (..., n, C)."""
        n = self.n
        dt = x_streams.dtype

        x_flat = x_streams.reshape(*x_streams.shape[:-2], self.nC)
        x_norm = F.rms_norm(x_flat, (self.nC,))

        all_proj = F.linear(x_norm, self.W_all.weight.to(dt), None)
        pre_proj, post_proj, res_proj = all_proj.split([n, n, self.n_fact], dim=-1)

        bias = self.W_all.bias.to(dt)
        h_pre  = torch.sigmoid(self.alpha_pre.to(dt)  * pre_proj  + bias[:n])
        h_post = 2.0 * torch.sigmoid(self.alpha_post.to(dt) * post_proj + bias[n:2*n])
        a_res  = F.softmax(self.alpha_res.to(dt) * res_proj + bias[2*n:], dim=-1)

        H_res    = torch.matmul(a_res, self.perm_mat.to(dt)).unflatten(-1, (n, n))
        H_merged = H_res - h_post.unsqueeze(-1) * h_pre.unsqueeze(-2)
        return h_pre, h_post, H_merged

    def _pre_map_pytorch(self, x_streams: torch.Tensor):
        h_pre, h_post, H_merged = self._mhc_coeffs(x_streams)
        layer_input = torch.matmul(h_pre.unsqueeze(-2), x_streams).squeeze(-2)
        return layer_input, H_merged, h_post

    def _post_res_pytorch(self, x_streams, layer_output, H_merged, h_post):
        return (
            torch.matmul(H_merged, x_streams)
            + h_post.unsqueeze(-1) * layer_output.unsqueeze(-2)
        )

    def _forward_pytorch(self, x_streams: torch.Tensor, **kwargs) -> torch.Tensor:
        use_ckpt = self._use_activation_checkpointing(x_streams)
        if use_ckpt:
            layer_input, H_merged, h_post = _checkpoint(
                self._pre_map_pytorch, x_streams, use_reentrant=False,
            )
        else:
            layer_input, H_merged, h_post = self._pre_map_pytorch(x_streams)

        layer_output = self.layer(layer_input, **kwargs)

        if use_ckpt:
            return _checkpoint(
                self._post_res_pytorch, x_streams, layer_output, H_merged, h_post, use_reentrant=False,
            )
        return self._post_res_pytorch(x_streams, layer_output, H_merged, h_post)

    # ------------------------------------------------------------------
    # Triton-fused path (CUDA + bfloat16 + 3D tensor + n==4 only)
    # ------------------------------------------------------------------

    def _pre_map_triton(self, x_streams: torch.Tensor):
        n = self.n
        dt = x_streams.dtype
        T = x_streams.shape[0]

        x_flat = x_streams.reshape(T, self.nC)
        all_proj, _ = torch.ops.flash_mhc.fused_rmsnorm_project(x_flat, self.W_all.weight.to(dt))
        pre_proj, post_proj, res_proj = all_proj.split([n, n, self.n_fact], dim=-1)

        bias = self.W_all.bias.to(dt)
        h_pre  = torch.sigmoid(self.alpha_pre.to(dt)  * pre_proj  + bias[:n])
        h_post = 2.0 * torch.sigmoid(self.alpha_post.to(dt) * post_proj + bias[n:2*n])
        a_res  = F.softmax(self.alpha_res.to(dt) * res_proj + bias[2*n:], dim=-1)

        H_res    = torch.matmul(a_res, self.perm_mat.to(dt)).unflatten(-1, (n, n))
        H_merged = H_res - h_post.unsqueeze(-1) * h_pre.unsqueeze(-2)

        layer_input = torch.ops.flash_mhc.fused_pre_map(x_streams, h_pre.float())
        return layer_input, H_merged.float(), h_post.float()

    def _post_res_triton(self, x_streams, layer_output, H_merged, h_post):
        return torch.ops.flash_mhc.fused_post_res(x_streams, layer_output, H_merged, h_post)

    def _forward_triton(self, x_streams: torch.Tensor, **kwargs) -> torch.Tensor:
        from flash_mhc import ops as _mhc_ops  # noqa: ensure ops are registered
        use_ckpt = self._use_activation_checkpointing(x_streams)
        autotune_ctx = nullcontext() if self.training else _mhc_ops.disable_autotune_temporarily()

        with autotune_ctx:
            if use_ckpt:
                layer_input, H_merged, h_post = _checkpoint(
                    self._pre_map_triton, x_streams, use_reentrant=False,
                )
            else:
                layer_input, H_merged, h_post = self._pre_map_triton(x_streams)

            layer_output = self.layer(layer_input, **kwargs)

            if use_ckpt:
                return _checkpoint(
                    self._post_res_triton, x_streams, layer_output, H_merged, h_post, use_reentrant=False,
                )
            return self._post_res_triton(x_streams, layer_output, H_merged, h_post)

    def forward(self, x_streams: torch.Tensor, **kwargs) -> torch.Tensor:
        use_triton = (
            self.triton_fused
            and x_streams.is_cuda
            and x_streams.dtype == torch.bfloat16
            and x_streams.dim() == 3   # (T, n, C) — no batch dim
            and self.n == 4
        )
        if use_triton:
            return self._forward_triton(x_streams, **kwargs)
        return self._forward_pytorch(x_streams, **kwargs)


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6 # number of query heads
    n_kv_head: int = 6 # number of key/value heads (GQA)
    n_embd: int = 768
    # Sliding window attention pattern string, tiled across layers. Final layer always L.
    # Characters: L=long (full context), S=short (half context)
    # Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
    window_pattern: str = "SSSL"
    # mHC-lite settings (only used when USE_MHC_LITE=True)
    mhc_n_streams: int = MHC_N_STREAMS
    mhc_triton_fused: bool = MHC_TRITON_FUSED
    mhc_activation_checkpointing: bool = MHC_ACTIVATION_CHECKPOINTING


def norm(x):
    # Purely functional rmsnorm with no learnable params
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Returns True if GPT layer should have Value Embedding (alternating, last layer always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2

def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D) - FA3's native layout, no transpose needed!
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head), range (0, 2)
            v = v + gate.unsqueeze(-1) * ve

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k) # QK norm

        # Flash Attention (FA3 on Hopper+, PyTorch SDPA fallback elsewhere)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        if kv_cache is None:
            # Training: causal attention with optional sliding window
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
            )
            # Advance position after last layer processes
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        # Re-assemble the heads and project back to residual stream
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class _BlockMHCAdapter(nn.Module):
    """Adapts a Block so it can be used as the inner layer of MHCLiteBlock.

    MHCLiteBlock calls layer(layer_input, **kwargs) where layer_input is the
    pre-mapped (BT, C) tensor and kwargs carries the auxiliary arguments
    (ve, cos_sin, window_size, kv_cache, _B) that Block.forward expects.

    We unflatten BT -> (B, T) before the Block and re-flatten after.
    """
    def __init__(self, block: "Block") -> None:
        super().__init__()
        self.block = block

    def forward(self, x, **kwargs):
        # x: (BT, C) — flatten of (B, T, C)
        ve          = kwargs.get("ve", None)
        cos_sin     = kwargs["cos_sin"]
        window_size = kwargs["window_size"]
        kv_cache    = kwargs.get("kv_cache", None)
        B           = kwargs["_B"]
        # Unflatten to (B, T, C) for Block which expects 3D input
        BT, C = x.shape
        T = BT // B
        x3d = x.reshape(B, T, C)
        out = self.block(x3d, ve, cos_sin, window_size, kv_cache)
        return out.reshape(BT, C)


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        """
        NOTE a major footgun: this __init__ function runs in meta device context (!!)
        Therefore, any calculations inside here are shapes and dtypes only, no actual data.
        => We actually initialize all data (parameters, buffers, etc.) in init_weights() instead.
        """
        super().__init__()
        self.config = config
        self.use_mhc_lite = USE_MHC_LITE
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")

        # Build transformer blocks, optionally wrapped with mHC-lite
        if USE_MHC_LITE:
            n_streams = config.mhc_n_streams
            print0(f"Using mHC-lite with {n_streams} streams (triton_fused={config.mhc_triton_fused}, activation_checkpointing={config.mhc_activation_checkpointing})")
            blocks = nn.ModuleList([
                MHCLiteBlock(
                    n_streams=n_streams,
                    hidden_size=config.n_embd,
                    layer=_BlockMHCAdapter(Block(config, layer_idx)),
                    triton_fused=config.mhc_triton_fused,
                    activation_checkpointing=config.mhc_activation_checkpointing,
                )
                for layer_idx in range(config.n_layer)
            ])
        else:
            blocks = nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)])

        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": blocks,
        })
        self.lm_head = nn.Linear(config.n_embd, padded_vocab_size, bias=False)
        # Per-layer learnable scalars (inspired by modded-nanogpt)
        # resid_lambdas: scales the residual stream at each layer (init 1.0 = neutral)
        #   Always disabled with mHC-lite — H_res already owns the residual path.
        # x0_lambdas: blends initial embedding back in at each layer
        #   With mHC-lite: only injected into stream 0 (USE_X0_LAMBDAS_WITH_MHC).
        if USE_MHC_LITE:
            self.register_parameter("resid_lambdas", None)
            if USE_X0_LAMBDAS_WITH_MHC:
                self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
            else:
                self.register_parameter("x0_lambdas", None)
        else:
            self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # fake init, real init in init_weights()
            self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # fake init, real init in init_weights()
        # Value embeddings (ResFormer-style): alternating layers, last layer always included
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute should be enough, TODO make nicer?
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros
        """

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal

        # Helper to unwrap a Block whether or not it's wrapped in MHCLiteBlock
        def _get_block(h_entry):
            if isinstance(h_entry, MHCLiteBlock):
                return h_entry.layer.block  # _BlockMHCAdapter.block -> Block
            return h_entry  # plain Block

        for h_entry in self.transformer.h:
            block = _get_block(h_entry)
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s) # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # Per-layer scalars (not used with mHC-lite)
        if self.resid_lambdas is not None:
            self.resid_lambdas.fill_(1.0)   # 1.0 => typical residual connections at init
        if self.x0_lambdas is not None:
            self.x0_lambdas.fill_(0.1)      # 0.1 => small initial weight for skip connection to input embedding

        # Value embeddings (init like c_v: uniform with same std)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)

        # Gate weights init to zero so gates start at sigmoid(0) = 0.5, scaled by 2 -> 1.0 (neutral)
        for h_entry in self.transformer.h:
            block = _get_block(h_entry)
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)

        # mHC-lite blocks: initialize for identity-like behavior at start of training
        if USE_MHC_LITE:
            for mhc in self.transformer.h:
                assert isinstance(mhc, MHCLiteBlock)
                n_s = mhc.n
                torch.nn.init.zeros_(mhc.W_all.weight)
                bias = mhc.W_all.bias.data
                # pre bias: stream 0 gets full weight, others near-zero
                bias[:n_s].fill_(-1.0)
                bias[0] = 1.0
                # post bias: same pattern
                bias[n_s:2*n_s].fill_(-1.0)
                bias[n_s] = 1.0
                # residual bias: strongly favour identity permutation
                bias[2*n_s:].fill_(-8.0)
                bias[2*n_s + mhc.identity_idx] = 0.0
                mhc.alpha_pre.data.fill_(0.01)
                mhc.alpha_post.data.fill_(0.01)
                mhc.alpha_res.data.fill_(0.01)

        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

        # Cast embeddings to bf16: optimizer can tolerate it and it saves memory
        if self.transformer.wte.weight.device.type == "cuda":
            self.transformer.wte.to(dtype=torch.bfloat16)
            for ve in self.value_embeds.values():
                ve.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        # TODO: bump base theta more? e.g. 100K is more common more recently
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16() # keep them in bfloat16
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def _compute_window_sizes(self, config):
        """
        Compute per-layer window sizes for sliding window attention.

        Returns list of (left, right) tuples for FA3's window_size parameter:
        - left: how many tokens before current position to attend to (-1 = unlimited)
        - right: how many tokens after current position to attend to (0 for causal)

        Pattern string is tiled across layers. Final layer always gets L (full context).
        Characters: L=long (full context), S=short (half context)
        """
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        # Map characters to window sizes
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        # Tile pattern across layers
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # Final layer always gets full context
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def estimate_flops(self):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, 12 * h * q * effective_seq_len accounts for key @ query matmul flops inside attention.
        With sliding windows, effective_seq_len varies per layer (capped by window size).
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        nparams = sum(p.numel() for p in self.parameters())
        # Exclude non-matmul params: embeddings and per-layer scalars
        value_embeds_numel = sum(ve.weight.numel() for ve in self.value_embeds.values())
        scalar_numel = (
            (self.resid_lambdas.numel() if self.resid_lambdas is not None else 0) +
            (self.x0_lambdas.numel() if self.x0_lambdas is not None else 0)
        )
        nparams_exclude = self.transformer.wte.weight.numel() + value_embeds_numel + scalar_numel
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * (nparams - nparams_exclude) + attn_flops
        return num_flops_per_token

    def num_scaling_params(self):
        """
        Return detailed parameter counts for scaling law analysis.
        Different papers use different conventions:
        - Kaplan et al. excluded embedding parameters
        - Chinchilla included all parameters
        Ref: https://arxiv.org/abs/2203.15556 (Chinchilla paper)
        Ref: https://arxiv.org/abs/2001.08361 (Kaplan et al. original scaling laws paper)

        Returns a dict with counts for each parameter group, so downstream analysis
        can experiment with which combination gives the cleanest scaling laws.
        """
        # Count each group separately (mirrors the grouping in setup_optimizers)
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        scalars = (
            (self.resid_lambdas.numel() if self.resid_lambdas is not None else 0) +
            (self.x0_lambdas.numel() if self.x0_lambdas is not None else 0)
        )
        if USE_MHC_LITE:
            mhc_params, block_params = self._split_mhc_params()
            transformer_matrices = sum(p.numel() for p in block_params)
            mhc = sum(p.numel() for p in mhc_params)
        else:
            transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
            mhc = 0
        total = wte + value_embeds + lm_head + transformer_matrices + mhc + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'value_embeds': value_embeds,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'mhc_lite': mhc,
            'scalars': scalars,
            'total': total,
        }

    def _split_mhc_params(self):
        """Split transformer.h params into (mhc_params, inner_block_matrix_params).

        mHC-lite mixing params (W_all weight+bias, alpha_*) go to AdamW.
        Inner Block matrix params (attn/mlp weights) go to Muon.
        """
        assert USE_MHC_LITE
        mhc_params = []
        block_params = []
        for mhc_block in self.transformer.h:
            mhc_params.append(mhc_block.W_all.weight)
            mhc_params.append(mhc_block.W_all.bias)
            mhc_params.append(mhc_block.alpha_pre)
            mhc_params.append(mhc_block.alpha_post)
            mhc_params.append(mhc_block.alpha_res)
            # Inner Block params (attn + mlp matrices)
            block_params.extend(mhc_block.layer.block.parameters())
        return mhc_params, block_params

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5):
        model_dim = self.config.n_embd
        ddp, rank, local_rank, world_size = get_dist_info()

        # Separate out all parameters into groups
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas] if self.resid_lambdas is not None else []
        x0_params = [self.x0_lambdas] if self.x0_lambdas is not None else []

        if USE_MHC_LITE:
            mhc_params, matrix_params = self._split_mhc_params()
        else:
            mhc_params = []
            matrix_params = list(self.transformer.h.parameters())

        assert len(list(self.parameters())) == (
            len(matrix_params) + len(mhc_params) +
            len(embedding_params) + len(lm_head_params) +
            len(value_embeds_params) + len(resid_params) + len(x0_params)
        )

        # Scale the LR for the AdamW parameters by ∝1/√dmodel (tuned for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit
        param_groups = [
            # AdamW groups (embeddings, lm_head)
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
        ]
        # resid/x0 scalars only exist in vanilla (non-mHC-lite) mode
        if resid_params:
            param_groups.append(dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=adam_betas, eps=1e-10, weight_decay=0.0))
        if x0_params:
            param_groups.append(dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0))
        # mHC-lite mixing params go to AdamW (they include biases and small alphas)
        if mhc_params:
            param_groups.append(dict(kind='adamw', params=mhc_params, lr=scalar_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0))
        # Muon groups (matrix params, grouped by shape for stacking)
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=weight_decay,
            ))

        Factory = DistMuonAdamW if ddp else MuonAdamW
        optimizer = Factory(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        B, T = idx.size()

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == torch.bfloat16, "Rotary embeddings must be in bfloat16"
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length

        # Forward the trunk of the Transformer
        x = self.transformer.wte(idx) # embed current token
        x = norm(x)
        x0 = x  # save initial normalized embedding for x0 residual (vanilla path only)

        if USE_MHC_LITE:
            n_streams = self.config.mhc_n_streams
            # Expand (B, T, C) -> (B*T, n, C): stream 0 = x, streams 1..n-1 = 0
            # Triton kernels require 3D (T, n, C) with no batch dim, so flatten B and T.
            BT = B * T
            x_streams = F.pad(x.reshape(BT, 1, -1), (0, 0, 0, n_streams - 1))  # (BT, n, C)
            x0_flat = x0.reshape(BT, -1) if self.x0_lambdas is not None else None

            for i, mhc_block in enumerate(self.transformer.h):
                # x0 injection into stream 0 only (doesn't break H_res stability)
                if x0_flat is not None:
                    x_streams = x_streams.clone()
                    x_streams[:, 0, :] = x_streams[:, 0, :] + self.x0_lambdas[i] * x0_flat
                ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
                # Pass aux args through kwargs so _BlockMHCAdapter can unpack them
                x_streams = mhc_block(
                    x_streams,
                    ve=ve,
                    cos_sin=cos_sin,
                    window_size=self.window_sizes[i],
                    kv_cache=kv_cache,
                    _B=B,
                )

            # Compress: take stream 0 as the output representation -> (B, T, C)
            x = x_streams[:, 0, :].reshape(B, T, -1)
        else:
            for i, block in enumerate(self.transformer.h):
                x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
                ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
                x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)

        x = norm(x)

        # Forward the lm_head (compute logits)
        softcap = 15 # smoothly cap the logits to the range [-softcap, softcap]
        logits = self.lm_head(x) # (B, T, padded_vocab_size) <- very big tensor, large amount of memory
        logits = logits[..., :self.config.vocab_size] # slice to remove padding
        logits = logits.float() # switch to fp32 for logit softcap and loss computation
        logits = softcap * torch.tanh(logits / softcap) # squash the logits

        if targets is not None:
            # training: given the targets, compute and return the loss
            # TODO experiment with chunked cross-entropy?
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            # inference: just return the logits directly
            return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
