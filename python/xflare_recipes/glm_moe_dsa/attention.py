# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 MLA attention with native DSA sparse selection and fused Triton kernels.

The layer writes packed 656-byte latent records into paged storage:

    [512 x E4M3 latent | 4 x FP32 block scales | 64 x BF16 RoPE key]

For full-indexer layers, a second FP8 index cache is written and queried to select
the top-k physical records for each token.  Shared layers reuse the selection made
by the preceding full layer.  Attention itself is the native sparse MLA operator.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ..fp8_indexer import PreparedFP8Indexer, write_fp8_index_keys
from hyperflare_recipes.components.linear import (
    BatchedUnquantizedProjection,
    UnquantizedProjection,
    prepare_projection,
)
from hyperflare_recipes.components.sparse_mla import PreparedSparseMLA

from .config import ModelConfig
from .pool import INDEX_RECORD_BYTES, KV_DTYPE, KV_RECORD_BYTES, PAGE_TOKENS

ROPE_SCALE = 1.0
ATTN_SUBCHUNK = 65536  # TODO: restore 8192 once the ragged tail chunk is handled


# ---------------------------------------------------------------------------
# Fused Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _triton_rms_norm_kernel(
    X,
    W,
    Out,
    stride_x,
    stride_out,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)

    var = 0.0
    for start in range(0, DIM, BLOCK):
        offs = start + cols
        mask = offs < DIM
        x = tl.load(X + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        var += tl.sum(x * x, axis=0)

    var = var / DIM
    rstd = tl.rsqrt(var + EPS)

    for start in range(0, DIM, BLOCK):
        offs = start + cols
        mask = offs < DIM
        x = tl.load(X + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        norm = (x * rstd).to(tl.bfloat16)
        w = tl.load(W + offs, mask=mask, other=0.0)
        y = norm * w
        tl.store(Out + row * stride_out + offs, y, mask=mask)


def triton_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMSNorm a BF16 ``(rows, dim)`` tensor with FP32 statistics."""
    if out is None:
        out = torch.empty_like(x)
    rows, dim = x.shape
    block = min(4096, triton.next_power_of_2(dim))
    torch.library.wrap_triton(_triton_rms_norm_kernel)[(rows,)](
        x,
        weight,
        out,
        x.stride(0),
        out.stride(0),
        DIM=dim,
        EPS=eps,
        BLOCK=block,
        num_warps=8,
    )
    return out


@triton.jit
def _triton_add_rms_norm_kernel(
    Residual,
    Delta,
    W,
    OutHidden,
    OutNorm,
    stride_r,
    stride_d,
    stride_h,
    stride_n,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    r = Residual + row * stride_r
    d = Delta + row * stride_d
    h_out = OutHidden + row * stride_h
    n_out = OutNorm + row * stride_n

    var = 0.0
    for start in range(0, DIM, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < DIM
        rv = tl.load(r + offs, mask=mask, other=0.0).to(tl.float32)
        dv = tl.load(d + offs, mask=mask, other=0.0).to(tl.float32)
        h = rv + dv
        tl.store(h_out + offs, h.to(tl.bfloat16), mask=mask)
        var += tl.sum(h * h, axis=0)

    rstd = 1.0 / tl.sqrt(var / DIM + EPS)
    for start in range(0, DIM, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < DIM
        h = tl.load(h_out + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        norm = (h * rstd).to(tl.bfloat16).to(tl.float32) * w
        tl.store(n_out + offs, norm.to(tl.bfloat16), mask=mask)


def triton_add_rms_norm(
    residual: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out_hidden: torch.Tensor | None = None,
    out_norm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``out_hidden = residual + delta`` and RMSNorm(out_hidden)."""
    residual = residual.contiguous()
    delta = delta.contiguous()
    weight = weight.contiguous()

    hidden_shape = residual.shape
    dim = hidden_shape[-1]
    rows = residual.numel() // dim

    if out_hidden is None:
        out_hidden = torch.empty_like(residual)
    if out_norm is None:
        out_norm = torch.empty_like(residual)

    block = min(4096, triton.next_power_of_2(dim))
    torch.library.wrap_triton(_triton_add_rms_norm_kernel)[(rows,)](
        residual,
        delta,
        weight,
        out_hidden,
        out_norm,
        residual.stride(-2) if residual.dim() > 1 else 0,
        delta.stride(-2) if delta.dim() > 1 else 0,
        out_hidden.stride(-2) if out_hidden.dim() > 1 else 0,
        out_norm.stride(-2) if out_norm.dim() > 1 else 0,
        DIM=dim,
        EPS=eps,
        BLOCK=block,
        num_warps=8,
    )
    return out_hidden, out_norm


@triton.jit
def _triton_silu_mul_kernel(
    GateUp,
    Out,
    stride_gu,
    stride_out,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    pid_c = tl.program_id(1)
    cols = pid_c * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER

    gate = tl.load(GateUp + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(GateUp + row * stride_gu + INTER + cols, mask=mask, other=0.0).to(tl.float32)
    y = (gate * tl.sigmoid(gate)) * up
    tl.store(Out + row * stride_out + cols, y.to(tl.bfloat16), mask=mask)


def triton_silu_mul(gate_up: torch.Tensor, inter: int) -> torch.Tensor:
    """Apply SwiGLU to a BF16 ``(rows, 2 * inter)`` tensor."""
    rows = gate_up.shape[0]
    out = torch.empty((rows, inter), dtype=torch.bfloat16, device=gate_up.device)
    block = min(1024, triton.next_power_of_2(inter))
    grid = (rows, triton.cdiv(inter, block))
    torch.library.wrap_triton(_triton_silu_mul_kernel)[grid](
        gate_up,
        out,
        gate_up.stride(0),
        out.stride(0),
        INTER=inter,
        BLOCK=block,
        num_warps=4,
    )
    return out


@triton.jit
def _triton_interleaved_rope_q_kernel(
    Q,
    COS,
    SIN,
    Out,
    stride_qt,
    stride_qh,
    stride_ot,
    stride_oh,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
    d = tl.arange(0, 64)
    hmask = h < H

    even = (d % 2) == 0
    k = d // 2
    partner_d = tl.where(even, d + 1, d - 1)

    q = tl.load(
        Q + row * stride_qt + h * stride_qh + d[None, :],
        mask=hmask,
        other=0.0,
    ).to(tl.float32)
    q_partner = tl.load(
        Q + row * stride_qt + h * stride_qh + partner_d[None, :],
        mask=hmask,
        other=0.0,
    ).to(tl.float32)

    # The indexer selects physical records, so RoPE is applied to the raw key
    # before the cache write.  cos/sin are 1-D per token and broadcast over heads.
    cos = tl.load(COS + row * 32 + k)[None, :]
    sin = tl.load(SIN + row * 32 + k)[None, :]

    rotated = tl.where(
        even[None, :],
        q * cos - q_partner * sin,
        q_partner * sin + q * cos,
    )

    tl.store(
        Out + row * stride_ot + h * stride_oh + d[None, :],
        rotated.to(tl.bfloat16),
        mask=hmask,
    )


def triton_interleaved_rope_q(
    q_rope: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Apply interleaved RoPE to ``[T, H, 64]`` query heads in place or out-of-place."""
    tokens, heads, _ = q_rope.shape
    grid = (tokens, triton.cdiv(heads, 8))
    torch.library.wrap_triton(_triton_interleaved_rope_q_kernel)[grid](
        q_rope,
        cos,
        sin,
        out,
        q_rope.stride(0),
        q_rope.stride(1),
        out.stride(0),
        out.stride(1),
        H=heads,
        BLOCK_H=8,
        num_warps=4,
    )


@triton.jit
def _triton_pack_write_glm_nsa_kv_kernel(
    Latent,
    KRopeRaw,
    COS,
    SIN,
    Slots,
    Cache,
    stride_latent,
    stride_krope,
    s_page,
    s_tok,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot >= 0:
        page = slot // 64
        off = slot % 64
        base = Cache + page * s_page + off * s_tok

        # 512 latent values -> four independently scaled FP8 blocks.
        for b in tl.static_range(4):
            cols = b * 128 + tl.arange(0, 128)
            x = tl.load(Latent + row * stride_latent + cols).to(tl.float32)
            scale = tl.max(tl.abs(x), axis=0) / 448.0
            scale = tl.where(scale > 0.0, scale, 1.0)
            q = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                (base + b * 128).to(tl.pointer_type(tl.float8e4nv)) + tl.arange(0, 128),
                q,
            )
            tl.store(
                (base + 512 + b * 4).to(tl.pointer_type(tl.float32)),
                scale,
            )

        # 64 BF16 RoPE values, interleaved pairs.
        d = tl.arange(0, 64)
        even = (d % 2) == 0
        k = d // 2
        partner_d = tl.where(even, d + 1, d - 1)

        x = tl.load(KRopeRaw + row * stride_krope + d).to(tl.float32)
        x_partner = tl.load(KRopeRaw + row * stride_krope + partner_d).to(tl.float32)
        cos = tl.load(COS + row * 32 + k)
        sin = tl.load(SIN + row * 32 + k)
        rotated = tl.where(
            even,
            x * cos - x_partner * sin,
            x_partner * sin + x * cos,
        )
        tl.store(
            (base + 528).to(tl.pointer_type(tl.bfloat16)) + d,
            rotated.to(tl.bfloat16),
        )


def triton_pack_write_glm_nsa_kv(
    latent: torch.Tensor,
    k_rope_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    cache_u8: torch.Tensor,
) -> None:
    """Pack latent + RoPE key records into the paged GLM-5.3 KV cache."""
    tokens = latent.shape[0]
    torch.library.wrap_triton(_triton_pack_write_glm_nsa_kv_kernel)[(tokens,)](
        latent,
        k_rope_raw,
        cos,
        sin,
        slots,
        cache_u8,
        latent.stride(0),
        k_rope_raw.stride(0),
        cache_u8.stride(0),
        cache_u8.stride(1),
        num_warps=4,
    )


@triton.jit
def _triton_indexer_knorm_rope_kernel(
    RawK,
    Weight,
    Bias,
    COS,
    SIN,
    Out,
    stride_raw,
    stride_out,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, 128)

    x = tl.load(RawK + row * stride_raw + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / 128.0
    centered = x - mean
    var = tl.sum(centered * centered, axis=0) / 128.0
    rstd = tl.rsqrt(var + EPS)

    # Only the first 64 dims are rotated; the remaining 64 pass through.
    d = tl.arange(0, 64)
    even = (d % 2) == 0
    k = d // 2
    partner_d = tl.where(even, d + 1, d - 1)

    x0 = tl.load(RawK + row * stride_raw + d).to(tl.float32)
    centered0 = x0 - mean
    w0 = tl.load(Weight + d).to(tl.float32)
    b0 = tl.load(Bias + d).to(tl.float32)
    norm0 = ((centered0 * rstd) * w0 + b0).to(tl.bfloat16).to(tl.float32)

    partner0 = tl.load(RawK + row * stride_raw + partner_d).to(tl.float32)
    centered_partner = partner0 - mean
    w_partner = tl.load(Weight + partner_d).to(tl.float32)
    b_partner = tl.load(Bias + partner_d).to(tl.float32)
    norm_partner = ((centered_partner * rstd) * w_partner + b_partner).to(tl.bfloat16).to(tl.float32)

    cos0 = tl.load(COS + row * 32 + k)
    sin0 = tl.load(SIN + row * 32 + k)
    rotated = tl.where(
        even,
        norm0 * cos0 - norm_partner * sin0,
        norm_partner * sin0 + norm0 * cos0,
    )

    tl.store(Out + row * stride_out + d, rotated.to(tl.bfloat16))

    # Store the tail dims [64:128] unchanged.
    tail = tl.arange(0, 64) + 64
    tail_x = tl.load(RawK + row * stride_raw + tail).to(tl.float32)
    tail_centered = tail_x - mean
    tail_w = tl.load(Weight + tail).to(tl.float32)
    tail_b = tl.load(Bias + tail).to(tl.float32)
    tail_norm = ((tail_centered * rstd) * tail_w + tail_b).to(tl.bfloat16)
    tl.store(Out + row * stride_out + tail, tail_norm)


def triton_indexer_knorm_rope(
    raw_k: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> None:
    """LayerNorm(128) + interleaved RoPE on the first 64 index-key dims."""
    tokens = raw_k.shape[0]
    torch.library.wrap_triton(_triton_indexer_knorm_rope_kernel)[(tokens,)](
        raw_k,
        weight,
        bias,
        cos,
        sin,
        out,
        raw_k.stride(0),
        out.stride(0),
        EPS=eps,
        BLOCK=128,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# Scratch
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttentionScratch:
    """Per-call working set; every buffer is token-major and row contiguous."""

    input: torch.Tensor
    q_lora: torch.Tensor
    q: torch.Tensor
    kv: torch.Tensor
    q_abs: torch.Tensor
    attended: torch.Tensor
    expanded: torch.Tensor
    output: torch.Tensor
    idx_q: torch.Tensor
    idx_k: torch.Tensor
    idx_w: torch.Tensor
    idx_sel: torch.Tensor
    idx_lengths: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    selected: torch.Tensor

    @classmethod
    def allocate(
        cls,
        config: ModelConfig,
        tokens: int,
        device,
        *,
        dtype=torch.bfloat16,
        buffers=None,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        selected: torch.Tensor | None = None,
        topk: int = 2048,
    ):
        geometry = config.attention(0)
        heads = geometry.heads
        nope = geometry.qk_nope_head_dim
        rope = geometry.qk_rope_head_dim
        kv_lora = geometry.kv_lora_rank
        v_head = geometry.v_head_dim
        q_lora = config.text["q_lora_rank"]
        sub = min(tokens, ATTN_SUBCHUNK)

        if buffers is None:
            from ignition.preparation.scratch import GraphBufferPool

            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()

        # Selection metadata is shared across layers and must survive the
        # per-layer fork that owns the transient projection buffers.
        cos = cos if cos is not None else buffers.zeros((tokens, rope // 2), torch.float32)
        sin = sin if sin is not None else buffers.zeros((tokens, rope // 2), torch.float32)
        selected = selected if selected is not None else buffers.zeros((tokens, topk), torch.int32)

        zero = lambda *shape, dt=dtype: buffers.zeros(shape, dt)
        return cls(
            input=zero(sub, config.hidden),
            q_lora=zero(sub, q_lora),
            q=zero(sub, heads, nope + rope),
            kv=zero(sub, config.kv_row_elements),
            q_abs=zero(sub, heads, kv_lora + rope),
            attended=zero(sub, heads, kv_lora),
            expanded=zero(sub, heads, v_head),
            output=zero(sub, config.hidden),
            idx_q=zero(sub, 32 * 128),
            idx_k=zero(sub, 128),
            idx_w=zero(sub, 32),
            idx_sel=zero(sub, topk, dt=torch.int32),
            idx_lengths=zero(sub, dt=torch.int32),
            cos=cos,
            sin=sin,
            selected=selected,
        )

    def rows(self, tokens: int) -> "AttentionScratch":
        sub = min(tokens, self.input.shape[0])
        sliced = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if name in ("cos", "sin", "selected"):
                sliced[name] = value[:tokens]
            else:
                sliced[name] = value[:sub]
        return type(self)(**sliced)


# ---------------------------------------------------------------------------
# Prepared layer
# ---------------------------------------------------------------------------


class PreparedGlmAttention:
    """MLA projections, packed cache writes, DSA selection, and sparse attention."""

    def __init__(
        self,
        config: ModelConfig,
        weights,
        layer: int,
        cache: torch.Tensor,
        *,
        session,
        name: str,
        workspace,
        buffers,
        mode: str,
        caps,
        eps: float,
        scratch: AttentionScratch,
        positions: torch.Tensor,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        starts: torch.Tensor,
        token_page_table=None,
        index_cache: torch.Tensor | None = None,
        cache_only: bool = False,
    ):
        if mode not in ("decode", "verify", "prefill"):
            raise ValueError("GLM attention requires decode, verify, or prefill")

        self.config, self.layer, self.mode = config, layer, mode
        self.geometry = geometry = config.attention(layer)
        self.heads = geometry.heads
        self.nope = geometry.qk_nope_head_dim
        self.rope = geometry.qk_rope_head_dim
        self.kv_lora = geometry.kv_lora_rank
        self.v_head = geometry.v_head_dim
        self.eps = eps
        self.scratch = scratch
        self.sub_tokens = scratch.input.shape[0]
        self.cache_only = bool(cache_only)
        self.is_full = (
            (bool(geometry.indexer) or layer >= config.layers)
            and index_cache is not None
            and weights.indexer is not None
        )

        # Keep the byte plane for the Triton writer and expose the typed view to
        # the native sparse MLA operator.
        self.cache_bytes = cache.view(torch.uint8) if cache.dtype == KV_DTYPE else cache
        self.cache_u8 = self.cache_bytes.view(-1, PAGE_TOKENS, KV_RECORD_BYTES)

        self.positions = positions
        self.page_table = page_table
        self.token_page_table = token_page_table
        self.lengths = lengths
        self.starts = starts

        # -- projections -------------------------------------------------------
        q_a_norm = weights.q_a_norm
        kv_a_norm = weights.kv_a_norm

        self.kv_a = prepare_projection(
            scratch.input,
            weights.kv_a,
            scratch.kv,
            session=session,
            name=name + ".kv_a",
            workspace=workspace,
        )
        if hasattr(self.kv_a, "functional") and type(self.kv_a).__name__ == "BlockFP8Projection":
            self.kv_a = self.kv_a.functional(session=session)
        self.kv_a_norm_weight = kv_a_norm

        if self.cache_only:
            # Layer 78 MTP absorption: materialize only the KV / index-key write path.
            self.q_a = self.q_b = self.o_proj = self.q_a_norm_weight = None
            self.w_uv_t = self.absorb = self.attend = None
            self.indexer = self.idx_wq_b = self.idx_weights_proj = None
            self.index_cache = index_cache if self.is_full else None
            self.idx_k_norm_weight = weights.indexer.k_norm_weight if self.is_full else None
            self.idx_k_norm_bias = weights.indexer.k_norm_bias if self.is_full else None
            self.idx_wk = None
            if self.is_full:
                self.idx_wk = UnquantizedProjection(
                    scratch.input,
                    weights.indexer.wk,
                    scratch.idx_k,
                    session=session,
                    name=name + ".indexer.wk",
                ).functional(session=session)
            return

        self.q_a = prepare_projection(
            scratch.input,
            weights.q_a,
            scratch.q_lora,
            session=session,
            name=name + ".q_a",
            workspace=workspace,
        )
        if hasattr(self.q_a, "functional") and type(self.q_a).__name__ == "BlockFP8Projection":
            self.q_a = self.q_a.functional(session=session)

        self.q_b = prepare_projection(
            scratch.q_lora,
            weights.q_b,
            scratch.q.view(scratch.q.shape[0], -1),
            session=session,
            name=name + ".q_b",
            workspace=workspace,
        )
        if hasattr(self.q_b, "functional") and type(self.q_b).__name__ == "BlockFP8Projection":
            self.q_b = self.q_b.functional(session=session)

        self.o_proj = prepare_projection(
            scratch.expanded.view(scratch.expanded.shape[0], -1),
            weights.o_proj,
            scratch.output,
            session=session,
            name=name + ".o",
            workspace=workspace,
        )
        if hasattr(self.o_proj, "functional") and type(self.o_proj).__name__ == "BlockFP8Projection":
            self.o_proj = self.o_proj.functional(session=session)

        self.q_a_norm_weight = q_a_norm

        # -- absorbed per-head projections -------------------------------------
        kv_b = weights.kv_b
        if isinstance(kv_b, tuple):
            w_uk, w_uv_t = kv_b
        else:
            per_head = self.nope + self.v_head
            reshaped = kv_b.view(self.heads, per_head, self.kv_lora)
            w_uk = reshaped[:, : self.nope].contiguous()
            w_uv_t = reshaped[:, self.nope :].transpose(1, 2).contiguous()

        self.w_uv_t = w_uv_t
        self.absorb = BatchedUnquantizedProjection(
            scratch.q[:, :, : self.nope].transpose(0, 1).contiguous(),
            w_uk,
            scratch.q_abs[:, :, : self.kv_lora].transpose(0, 1),
            major="n",
            session=session,
            name=name + ".absorb",
        )

        # -- native sparse MLA --------------------------------------------------
        self.attend = PreparedSparseMLA(
            scratch.q_abs,
            self.cache_u8,
            scratch.idx_sel,
            lengths,
            scratch.idx_lengths,
            scratch.attended,
            caps=caps,
            session=session,
            name=name + ".sparse_mla",
            workspace=workspace,
        ).functional(session=session)

        # -- DSA indexer --------------------------------------------------------
        self.indexer = None
        self.index_cache = None
        self.idx_wq_b = None
        self.idx_wk = None
        self.idx_weights_proj = None
        self.idx_k_norm_weight = None
        self.idx_k_norm_bias = None

        if self.is_full:
            self.index_cache = index_cache
            idx_weights = weights.indexer
            self.idx_k_norm_weight = idx_weights.k_norm_weight
            self.idx_k_norm_bias = idx_weights.k_norm_bias

            sub = self.sub_tokens
            idx_pages_ex = (
                token_page_table[:sub]
                if token_page_table is not None
                else (page_table[:1].expand(sub, -1) if mode != "decode" else page_table[:sub])
            )

            self.idx_wq_b = UnquantizedProjection(
                scratch.q_lora,
                idx_weights.wq_b,
                scratch.idx_q,
                session=session,
                name=name + ".indexer.wq_b",
            ).functional(session=session)

            self.idx_wk = UnquantizedProjection(
                scratch.input,
                idx_weights.wk,
                scratch.idx_k,
                session=session,
                name=name + ".indexer.wk",
            ).functional(session=session)

            self.idx_weights_proj = UnquantizedProjection(
                scratch.input,
                idx_weights.weights_proj,
                scratch.idx_w,
                session=session,
                name=name + ".indexer.weights_proj",
            ).functional(session=session)

            self.indexer = PreparedFP8Indexer(
                scratch.idx_q.view(sub, 32, 128),
                scratch.idx_w,
                index_cache,
                idx_pages_ex,
                scratch.idx_lengths,
                None,
                scratch.idx_sel,
                mode="prefill" if mode == "prefill" else "decode",
                session=session,
                name=name + ".indexer",
                workspace=workspace,
                topk=config.indexer_topk,
                prefill_records_per_call=16384,
                hadamard=False,
                key_power_of_two=False,
                output_index_space="physical",
            ).functional(session=session)

    # -- helpers ---------------------------------------------------------------
    def _slots(self, positions: torch.Tensor, token_page_table: torch.Tensor) -> torch.Tensor:
        """Map token positions to flat physical cache slots, or -1 for padding."""
        tokens = positions.shape[0]
        positions = positions[:tokens].long()
        local = positions.clamp(min=0)
        block = (local // PAGE_TOKENS).clamp(0, token_page_table.shape[1] - 1)
        pages = (
            token_page_table[:tokens]
            .contiguous()
            .gather(1, block[:, None])
            .squeeze(1)
            .long()
        )
        live = (positions >= 0) & (pages >= 0)
        return torch.where(live, pages * PAGE_TOKENS + (local % PAGE_TOKENS), -1)

    # -- cache-only absorption (MTP layer 78) ----------------------------------
    def write_cache_only(
        self,
        source: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_indices: torch.Tensor,
    ) -> None:
        """Write KV latent + index keys for one chunk; no attention, no projections."""
        tokens = source.shape[0]
        for c0 in range(0, tokens, self.sub_tokens):
            c1 = min(c0 + self.sub_tokens, tokens)
            n = c1 - c0
            src_c = source[c0:c1].contiguous()
            cos_c, sin_c = cos[c0:c1], sin[c0:c1]
            slots_c = slot_indices[c0:c1]

            kv = self.kv_a(src_c)
            latent = triton_rms_norm(
                kv[:, : self.kv_lora],
                self.kv_a_norm_weight,
                self.eps,
                out=self.scratch.kv[:n, : self.kv_lora],
            )
            triton_pack_write_glm_nsa_kv(
                latent,
                kv[:, self.kv_lora :],
                cos_c,
                sin_c,
                slots_c,
                self.cache_u8,
            )

            if self.is_full:
                triton_indexer_knorm_rope(
                    self.idx_wk(src_c),
                    self.idx_k_norm_weight,
                    self.idx_k_norm_bias,
                    cos_c,
                    sin_c,
                    1e-6,
                    self.scratch.idx_k[:n],
                )
                write_fp8_index_keys(
                    self.scratch.idx_k[:n],
                    slots_c,
                    self.index_cache,
                    hadamard=False,
                    power_of_two=False,
                )

    # -- forward ---------------------------------------------------------------
    def _run_chunk(
        self,
        source,
        cos,
        sin,
        positions,
        token_page_table,
        page_table,
        lengths,
        starts,
        chunk_offset: int,
        cache_seqlens_1d,
        row_cache_lengths,
        row_selected_lengths,
        slots,
    ):
        tokens = source.shape[0]
        source_contig = source.contiguous()

        if type(self.q_a).__name__ == "BlockFP8Projection":
            q_a_in = source
        else:
            self.scratch.input[:tokens].copy_(source.view_as(self.scratch.input[:tokens]))
            q_a_in = self.scratch.input[:tokens]

        q_lora = triton_rms_norm(
            self.q_a(q_a_in),
            self.q_a_norm_weight,
            self.eps,
            out=self.scratch.q_lora[:tokens],
        )
        q = self.q_b(q_lora).view(tokens, self.heads, self.nope + self.rope)

        kv = self.kv_a(source_contig)
        latent = triton_rms_norm(
            kv[:, : self.kv_lora],
            self.kv_a_norm_weight,
            self.eps,
            out=self.scratch.kv[:tokens, : self.kv_lora],
        )
        k_rope_raw = kv[:, self.kv_lora :]

        if self.is_full:
            q_idx = self.idx_wq_b(q_lora).view(tokens, 32, 128)
            triton_interleaved_rope_q(q_idx[:, :, :64], cos, sin, q_idx[:, :, :64])

            triton_indexer_knorm_rope(
                self.idx_wk(source_contig),
                self.idx_k_norm_weight,
                self.idx_k_norm_bias,
                cos,
                sin,
                1e-6,
                self.scratch.idx_k[:tokens],
            )
            write_fp8_index_keys(
                self.scratch.idx_k[:tokens],
                slots,
                self.index_cache,
                hadamard=False,
                power_of_two=False,
            )

            idx_w = self.idx_weights_proj(source_contig)
            idx_pages_c = (
                token_page_table[:tokens]
                if token_page_table is not None
                else (
                    page_table[:1].expand(tokens, -1)
                    if self.mode != "decode"
                    else page_table[:tokens]
                )
            )
            sel_c = self.indexer(q_idx, idx_w, idx_pages_c, row_cache_lengths)
            self.scratch.selected[chunk_offset : chunk_offset + tokens].copy_(sel_c)
        else:
            sel_c = self.scratch.selected[chunk_offset : chunk_offset + tokens]

        triton_pack_write_glm_nsa_kv(
            latent,
            k_rope_raw,
            cos,
            sin,
            slots,
            self.cache_u8,
        )

        self.absorb(q[:, :, : self.nope].transpose(0, 1))
        triton_interleaved_rope_q(
            q[:, :, self.nope :],
            cos,
            sin,
            self.scratch.q_abs[:tokens, :, self.kv_lora :],
        )

        expanded = self.attend.attend_and_expand(
            self.scratch.q_abs[:tokens],
            sel_c,
            cache_seqlens_1d,
            row_selected_lengths,
            self.w_uv_t,
        )

        if self.mode != "decode" or tokens > 1:
            live = (positions[:tokens] >= 0)[:, None, None]
            expanded = torch.where(live, expanded, expanded.new_zeros(()))

        return self.o_proj(expanded.reshape(tokens, self.heads * self.v_head))

    def run(
        self,
        source: torch.Tensor,
        metadata=None,
        cache_seqlens: torch.Tensor | None = None,
        slot_indices: torch.Tensor | None = None,
        row_cache_lengths: torch.Tensor | None = None,
        row_selected_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        positions = self.positions if metadata is None else metadata.positions
        token_page_table = self.token_page_table if metadata is None else metadata.token_page_table
        page_table = self.page_table if metadata is None else metadata.page_table
        starts = self.starts if metadata is None else metadata.query_start_loc
        lengths = self.lengths if cache_seqlens is None else cache_seqlens

        tokens = source.shape[0]
        pos_t = positions[:tokens]

        if row_cache_lengths is None:
            row_cache_lengths = torch.where(pos_t >= 0, pos_t + 1, 0).to(torch.int32)
        if row_selected_lengths is None:
            row_selected_lengths = row_cache_lengths.clamp(max=self.config.indexer_topk)

        if slot_indices is None:
            slot_indices = self._slots(pos_t, token_page_table)

        if tokens <= self.sub_tokens:
            return self._run_chunk(
                source,
                self.scratch.cos[:tokens],
                self.scratch.sin[:tokens],
                pos_t,
                token_page_table,
                page_table,
                lengths,
                starts,
                chunk_offset=0,
                cache_seqlens_1d=lengths,
                row_cache_lengths=row_cache_lengths,
                row_selected_lengths=row_selected_lengths,
                slots=slot_indices[:tokens],
            )

        out = torch.empty_like(source)
        req_starts = (
            metadata.starts if hasattr(metadata, "starts") else starts[:1]
        ).to(lengths.dtype)
        zero_i32 = starts.new_zeros(())

        for s0 in range(0, tokens, self.sub_tokens):
            s1 = s0 + self.sub_tokens
            pos_c = pos_t[s0:s1]
            n_k = (pos_c >= 0).sum(dtype=starts.dtype)
            starts_c = torch.stack((zero_i32, n_k))
            lengths_c = torch.where(
                n_k > 0,
                req_starts + s0 + n_k,
                req_starts.new_zeros(()),
            )

            out_c = self._run_chunk(
                source[s0:s1],
                self.scratch.cos[s0:s1],
                self.scratch.sin[s0:s1],
                pos_c,
                token_page_table[s0:s1],
                page_table,
                lengths_c,
                starts_c,
                chunk_offset=s0,
                cache_seqlens_1d=lengths_c,
                row_cache_lengths=row_cache_lengths[s0:s1],
                row_selected_lengths=row_selected_lengths[s0:s1],
                slots=slot_indices[s0:s1],
            )
            out[s0:s1].copy_(out_c)

        return out
