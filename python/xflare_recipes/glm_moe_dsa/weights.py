# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""Rank-local direct transfers of GLM-5.3 (``glm_moe_dsa``) checkpoint weights.

The checkpoint is ModelOpt mixed precision: the dense projections are blockwise FP8 with a
per-block E4M3 scale plus one tensor scale, the routed experts are NVFP4 with a 16-element
block scale plus tensor and activation scales, and layer 78 (the NextN layer) stays BF16.
The DSA indexer only exists on the ``full`` layers; every other layer reuses the previous
full indexer's weights, so the loader returns them once per layer but only reads them for
the layers that own them.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import torch

from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig


@dataclass(frozen=True)
class _MiniExperts:
    """Row-layout expert tensors shared by the hybrid hot, staged, and pool paths."""

    w13: torch.Tensor
    s13: torch.Tensor
    g13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    g2: torch.Tensor
    nvfp4: bool

PREFIX = "model"

#: The xflare binding installs a hybrid runtime here; ``load_experts`` then returns the GPU-hot
#: slots only, and ``PreparedRoutedExperts`` dispatches to the CPU expert engine (xflare hook).
_HYBRID: dict = {}


def hybrid_mailbox_view():
    """The mapped-host mailbox tensor the Core must publish as a buffer."""
    runtime = _HYBRID.get("runtime")
    return None if runtime is None else runtime.mailbox.device_view


def hybrid_mailbox_bytes() -> int:
    """Mapped-host bytes the Core must declare for the CPU expert engine's mailbox."""
    runtime = _HYBRID.get("runtime")
    return 0 if runtime is None else int(runtime.config.mailbox_bytes)


def install_hybrid_experts(runtime, *, hot_ids: list[list[int]]) -> None:
    """Route routed-expert loading through a ``HybridMoeRuntime`` (xflare's TP1 path)."""
    _HYBRID["runtime"] = runtime
    _HYBRID["hot_ids"] = hot_ids

#: The NextN layer keeps BF16 MLA/MoE tensors that this recipe does not serve.
NEXTN_LAYER = 78


@dataclass(frozen=True)
class IndexerWeights:
    """The DSA indexer of one ``full`` layer; shared layers point at the same tensors."""

    wq_b: torch.Tensor
    wk: torch.Tensor
    k_norm_weight: torch.Tensor
    k_norm_bias: torch.Tensor
    weights_proj: torch.Tensor
    owner: int


@dataclass(frozen=True)
class LayerWeights:
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    #: MLA projections: ``q_a`` [q_lora, hidden], ``q_b`` [heads*qk_head_dim, q_lora],
    #: ``kv_a`` [kv_lora + rope, hidden], ``kv_b`` [heads*(qk_nope + v), kv_lora], ``o`` [hidden, heads*v]
    q_a: object
    q_a_norm: torch.Tensor
    q_b: object
    kv_a: object
    kv_a_norm: torch.Tensor
    kv_b: object
    o_proj: object
    router: torch.Tensor
    correction_bias: torch.Tensor
    shared_gate_up: object
    shared_down: object
    dense_gate_up: object | None
    dense_down: object | None
    experts: object | None
    indexer: IndexerWeights | None


@dataclass(frozen=True)
class MtpWeights:
    enorm: torch.Tensor
    hnorm: torch.Tensor
    eh_proj: object
    shared_head_norm: torch.Tensor
    layer: LayerWeights


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    #: This recipe serves no draft and no vision tower; the generation forward reads both.
    draft: object | None = None
    vision: object | None = None
    mtp: MtpWeights | None = None

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, core_storage=None,
             include_mtp: bool = False):
        before = torch.cuda.memory_allocated(device)
        # The hybrid path's expert tensors outlive preparation (hot slots are swapped at serve
        # time), so they must not be allocated from CoreStorage's transient pool.
        hybrid = _HYBRID.get("runtime") is not None
        loading = nullcontext if (core_storage is None or hybrid) else core_storage.transient
        with loading(), GlmWeightLoader(manifest, device, shard=shard, progress=progress) as loader:
            config = loader.config
            first, last = shard.partition(config.hidden)
            embedding = loader.load_tensor(PREFIX + ".embed_tokens.weight",
                                           extent=(slice(None), slice(first, last)))
            norm = loader.load_tensor(PREFIX + ".norm.weight")
            head_first, head_last, width = config.vocabulary_partition(shard)
            head = torch.zeros((width, config.hidden), dtype=torch.bfloat16, device=device)
            loader._copy(head[:head_last - head_first], loader._sources["lm_head.weight"][head_first:head_last])
            loader._session.flush()
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
            mtp = loader.load_mtp(NEXTN_LAYER) if include_mtp else None
        return cls(config, shard, embedding, norm, head, layers,
                   torch.cuda.memory_allocated(device) - before, mtp=mtp)


import os

from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
from ignition.preparation.persistent import persistent_copy, persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor


def _quantize_block_fp8(weight: torch.Tensor):
    if (os.environ.get("GLM_BLOCK_FP8", "1") == "0"
            or not isinstance(weight, torch.Tensor)
            or weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or weight.shape[0] % 128 != 0
            or weight.shape[1] % 128 != 0):
        return weight
    n, k = weight.shape
    wf = weight.float().reshape(n // 128, 128, k // 128, 128)
    amax = wf.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float32)
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k).contiguous()
    s = scale.reshape(n // 128, k // 128).contiguous()
    q_p = persistent_copy(q)
    s_p = persistent_copy(s)
    record_numeric_tensor(q_p)
    record_numeric_tensor(s_p)
    return BlockFP8Weight(q_p, s_p)


def _nvfp4_to_mxfp4_gpu(packed_u8: torch.Tensor, scale16_f8: torch.Tensor,
                        scale2_f32: float) -> tuple[torch.Tensor, torch.Tensor]:
    r, packed_cols = packed_u8.shape
    c = packed_cols * 2
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32, device=packed_u8.device,
    )
    lo = (packed_u8 & 0x0F).long()
    hi = (packed_u8 >> 4).long()
    w = torch.empty((r, c), dtype=torch.float32, device=packed_u8.device)
    w[:, 0::2] = lut[lo]
    w[:, 1::2] = lut[hi]
    w = w * scale16_f8.float().repeat_interleave(16, dim=-1) * float(scale2_f32)
    w = w.reshape(r, c // 32, 32)

    max_abs = w.abs().amax(dim=-1)
    nonzero = max_abs > 0.0
    exp = torch.ceil(torch.log2(max_abs.clamp_min(1e-38) / 6.0)).to(torch.int32)
    s_byte = torch.where(nonzero, (exp + 127).clamp(0, 254), torch.zeros_like(exp)).to(torch.uint8)
    scale = torch.where(nonzero, torch.pow(2.0, (s_byte.to(torch.int32) - 127).float()),
                        torch.zeros_like(max_abs))
    x = torch.where(nonzero.unsqueeze(-1), w / scale.unsqueeze(-1).clamp_min(1e-38),
                    torch.zeros_like(w))
    mag = x.abs()
    code = ((mag >= 0.25).to(torch.uint8)
            + (mag >= 0.75).to(torch.uint8)
            + (mag >= 1.25).to(torch.uint8)
            + (mag >= 1.75).to(torch.uint8)
            + (mag >= 2.5).to(torch.uint8)
            + (mag >= 3.5).to(torch.uint8)
            + (mag >= 5.0).to(torch.uint8))
    nib = torch.where((x < 0.0) & (code != 0), code | 0x8, code)
    lo_out = nib[..., 0::2]
    hi_out = nib[..., 1::2]
    out_u8 = (lo_out | (hi_out << 4)).reshape(r, c // 2).contiguous()
    return out_u8, s_byte.contiguous()


def _bf16_to_mxfp4_gpu(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 ``[r, c]`` tensor to MXFP4 packed uint8 + E8M0 block-32 scales."""
    r, c = w_bf16.shape
    if c % 32 != 0:
        raise ValueError("MXFP4 conversion requires the last dimension to be a multiple of 32")
    w = w_bf16.float().reshape(r, c // 32, 32)

    max_abs = w.abs().amax(dim=-1)
    nonzero = max_abs > 0.0
    exp = torch.ceil(torch.log2(max_abs.clamp_min(1e-38) / 6.0)).to(torch.int32)
    s_byte = torch.where(nonzero, (exp + 127).clamp(0, 254), torch.zeros_like(exp)).to(torch.uint8)
    scale = torch.where(nonzero, torch.pow(2.0, (s_byte.to(torch.int32) - 127).float()),
                        torch.zeros_like(max_abs))
    x = torch.where(nonzero.unsqueeze(-1), w / scale.unsqueeze(-1).clamp_min(1e-38),
                    torch.zeros_like(w))
    mag = x.abs()
    code = ((mag >= 0.25).to(torch.uint8)
            + (mag >= 0.75).to(torch.uint8)
            + (mag >= 1.25).to(torch.uint8)
            + (mag >= 1.75).to(torch.uint8)
            + (mag >= 2.5).to(torch.uint8)
            + (mag >= 3.5).to(torch.uint8)
            + (mag >= 5.0).to(torch.uint8))
    nib = torch.where((x < 0.0) & (code != 0), code | 0x8, code)
    lo_out = nib[..., 0::2]
    hi_out = nib[..., 1::2]
    out_u8 = (lo_out | (hi_out << 4)).reshape(r, c // 2).contiguous()
    return out_u8, s_byte.contiguous()


class GlmWeightLoader(DirectWeightLoader):
    """Reads GLM-5.3's per-expert NVFP4 experts and shared DSA indexers."""

    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None):
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self.config, self.shard = ModelConfig.load(manifest.snapshot), shard
        self.config.validate_shard(shard)
        self._indexer_cache: dict[int, IndexerWeights] = {}

    def _selected_names(self):
        return {n for n in super()._selected_names()
                if n.startswith(PREFIX + ".") or n == "lm_head.weight"}

    # -- one layer -------------------------------------------------------------
    def load_layer(self, layer: int) -> LayerWeights:
        config, shard = self.config, self.shard
        prefix = f"{PREFIX}.layers.{layer}"
        attn, mlp = prefix + ".self_attn", prefix + ".mlp"
        geometry = config.attention(min(layer, config.layers - 1))
        use_fp8 = os.environ.get("GLM_BLOCK_FP8", "1") != "0"

        def tensor(name, *, fp32=False):
            value = self.load_tensor(name)
            return value.float() if fp32 else value

        q_a = self.load_linear(attn + ".q_a_proj",
                               rows=shard.partition(geometry.q_lora_rank, alignment=64),
                               temporary=use_fp8)
        q_b = self.load_linear(attn + ".q_b_proj",
                               columns=shard.partition(geometry.q_lora_rank, alignment=64),
                               temporary=use_fp8)
        kv_row = config.kv_row_elements
        kv_a = self.load_linear(attn + ".kv_a_proj_with_mqa",
                                rows=(0, kv_row) if shard.world_size == 1 else shard.partition(kv_row, alignment=64))
        kv_b_raw = self.load_linear(attn + ".kv_b_proj",
                                    columns=shard.partition(geometry.kv_lora_rank, alignment=64),
                                    temporary=True)
        per_head = geometry.qk_nope_head_dim + geometry.v_head_dim
        kv_b_view = kv_b_raw.view(geometry.heads, per_head, geometry.kv_lora_rank)
        w_uk = persistent_copy(kv_b_view[:, :geometry.qk_nope_head_dim].contiguous())
        w_uv_t = persistent_copy(kv_b_view[:, geometry.qk_nope_head_dim:].transpose(1, 2).contiguous())
        record_numeric_tensor(w_uk)
        record_numeric_tensor(w_uv_t)
        del kv_b_raw, kv_b_view
        kv_b = (w_uk, w_uv_t)
        o_proj = self.load_linear(attn + ".o_proj",
                                  rows=shard.partition(config.hidden, alignment=64),
                                  temporary=use_fp8)
        if use_fp8:
            q_a = _quantize_block_fp8(q_a)
            q_b = _quantize_block_fp8(q_b)
            o_proj = _quantize_block_fp8(o_proj)

        dense = layer < config.dense_layers
        if dense:
            dense_rows = shard.partition(config.dense_intermediate, alignment=64)
            dense_gate_up = (self.load_linear(mlp + ".gate_proj", rows=dense_rows),
                             self.load_linear(mlp + ".up_proj", rows=dense_rows))
            dense_down = self.load_linear(mlp + ".down_proj",
                                          columns=shard.partition(config.dense_intermediate, alignment=64))
            shared_gate_up = shared_down = None
            experts = None
        else:
            shared_rows = shard.partition(config.moe_intermediate, alignment=64)
            if use_fp8:
                shared_gate = self.load_linear(mlp + ".shared_experts.gate_proj",
                                               rows=shared_rows, temporary=True)
                shared_up = self.load_linear(mlp + ".shared_experts.up_proj",
                                             rows=shared_rows, temporary=True)
                shared_gate_up = _quantize_block_fp8(torch.cat((shared_gate, shared_up), dim=0))
                del shared_gate, shared_up
                shared_down = self.load_linear(
                    mlp + ".shared_experts.down_proj",
                    columns=shard.partition(config.moe_intermediate, alignment=64),
                    temporary=True,
                )
                shared_down = _quantize_block_fp8(shared_down)
            else:
                shared_gate_up = (self.load_linear(mlp + ".shared_experts.gate_proj", rows=shared_rows),
                                  self.load_linear(mlp + ".shared_experts.up_proj", rows=shared_rows))
                shared_down = self.load_linear(mlp + ".shared_experts.down_proj",
                                               columns=shard.partition(config.moe_intermediate, alignment=64))
            dense_gate_up = dense_down = None
            experts = self.load_experts(layer)

        return LayerWeights(
            input_norm=tensor(prefix + ".input_layernorm.weight"),
            post_attention_norm=tensor(prefix + ".post_attention_layernorm.weight"),
            q_a=q_a, q_a_norm=tensor(attn + ".q_a_layernorm.weight"), q_b=q_b,
            kv_a=kv_a, kv_a_norm=tensor(attn + ".kv_a_layernorm.weight"), kv_b=kv_b, o_proj=o_proj,
            router=None if dense else tensor(mlp + ".gate.weight", fp32=True),
            correction_bias=None if dense else tensor(mlp + ".gate.e_score_correction_bias", fp32=True),
            shared_gate_up=shared_gate_up, shared_down=shared_down,
            dense_gate_up=dense_gate_up, dense_down=dense_down, experts=experts,
            indexer=self.load_indexer(layer),
        )

    # -- routed experts --------------------------------------------------------
    def load_experts(self, layer: int, *, expert_ids=None):
        """NVFP4 routed experts, one projection set per expert in the checkpoint."""
        config, shard = self.config, self.shard
        prefix = f"{PREFIX}.layers.{layer}.mlp.experts"
        count, hidden, inter = config.experts, config.hidden, config.moe_intermediate
        ids = tuple(range(count)) if expert_ids is None else tuple(expert_ids)
        if not ids or len(set(ids)) != len(ids) or any(not 0 <= i < count for i in ids):
            raise ValueError("expert IDs must be distinct valid checkpoint indices")
        first, last = shard.partition(inter, alignment=64)

        runtime = _HYBRID.get("runtime")
        if runtime is not None and expert_ids is None:
            return self._load_hybrid_experts(layer, runtime, first, last)

        src_w = self._sources[f"{prefix}.0.gate_proj.weight"]
        if src_w.dtype != torch.uint8:
            return self._mxfp4_bf16_experts(prefix, ids, first, last)

        def stack(suffix: str, projections=("gate_proj", "up_proj", "down_proj")):
            rows = [self._sources[f"{prefix}.{i}.{p}.{suffix}"] for i in ids for p in projections]
            shape = (len(ids), len(projections)) + tuple(rows[0].shape)
            return torch.stack(rows).reshape(shape).float()

        for name in ("gate_proj", "up_proj", "down_proj"):
            weight = self._sources[f"{prefix}.0.{name}.weight"]
            if weight.dtype != torch.uint8:
                raise ValueError(f"{prefix}: expected NVFP4 (uint8) expert storage for {name}")
        gate_up_gain = stack("weight_scale_2", ("up_proj", "gate_proj"))     # physical w13 order: up, gate
        down_gain = stack("weight_scale_2", ("down_proj",)).squeeze(1)
        gate_up_act = stack("input_scale", ("gate_proj", "up_proj"))
        down_act = stack("input_scale", ("down_proj",)).squeeze(1)
        a1 = torch.maximum(gate_up_act[:, 0], gate_up_act[:, 1])
        if not torch.isfinite(a1).all() or not (a1 > 0).all():
            raise ValueError(f"{prefix}: fused gate/up requires finite positive activation scales")
        return self.load_fp4_experts(
            tuple(f"{prefix}.{i}" for i in ids),
            hidden_size=hidden, intermediate_size=inter, intermediate_range=(first, last),
            format="nvfp4", activation_mode="a4",
            scale_vectors=(gate_up_gain.contiguous(), down_gain.contiguous(),
                           a1.reciprocal().contiguous(), down_act.reciprocal().contiguous()),
        )

    def _nvfp4_experts(self, prefix: str, ids: tuple[int, ...], first: int, last: int):
        """Native ModelOpt NVFP4 expert tensors: checkpoint block scales kept verbatim.

        The XFW2 pool stores the same layout, so hot and staged experts need no re-encode.
        ``g13``/``g2`` carry the outer ``(amax, denominator)`` pair the kernels expect;
        ModelOpt exports ``weight_scale_2 = amax / 6``, so ``(6 * scale_2, 6)`` reproduces
        the checkpoint's outer scale exactly.
        """
        config = self.config
        hidden = config.hidden
        local = last - first
        count = len(ids)
        device = self.device

        up_w = torch.empty((count, local, hidden // 2), dtype=torch.uint8, device=device)
        up_s = torch.empty((count, local, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
        gate_w = torch.empty((count, local, hidden // 2), dtype=torch.uint8, device=device)
        gate_s = torch.empty((count, local, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
        down_w = torch.empty((count, hidden, local // 2), dtype=torch.uint8, device=device)
        down_s = torch.empty((count, hidden, local // 16), dtype=torch.float8_e4m3fn, device=device)

        up_s2: list[float] = []
        gate_s2: list[float] = []
        down_s2: list[float] = []
        for idx, expert_id in enumerate(ids):
            ep = f"{prefix}.{expert_id}"
            up_s2.append(float(self._sources[f"{ep}.up_proj.weight_scale_2"].item()))
            gate_s2.append(float(self._sources[f"{ep}.gate_proj.weight_scale_2"].item()))
            down_s2.append(float(self._sources[f"{ep}.down_proj.weight_scale_2"].item()))
            self._copy(up_w[idx], self._sources[f"{ep}.up_proj.weight"][first:last], numeric=False)
            self._copy(up_s[idx], self._sources[f"{ep}.up_proj.weight_scale"][first:last], numeric=False)
            self._copy(gate_w[idx], self._sources[f"{ep}.gate_proj.weight"][first:last], numeric=False)
            self._copy(gate_s[idx], self._sources[f"{ep}.gate_proj.weight_scale"][first:last], numeric=False)
            self._copy(down_w[idx], self._sources[f"{ep}.down_proj.weight"][:, first // 2:last // 2], numeric=False)
            self._copy(down_s[idx], self._sources[f"{ep}.down_proj.weight_scale"][:, first // 16:last // 16], numeric=False)
        self._session.flush()

        w13 = persistent_zeros((count, 2 * local, hidden // 2), dtype=torch.uint8, device=device)
        s13 = persistent_zeros((count, 2 * local, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
        w2 = persistent_zeros((count, hidden, local // 2), dtype=torch.uint8, device=device)
        s2 = persistent_zeros((count, hidden, local // 16), dtype=torch.float8_e4m3fn, device=device)
        # `MiniExperts` rows are `gate[r] -> 2*r`, `up[r] -> 2*r+1` (the same order the
        # NVFP4 stage repacker emits), so the fused gate/up projection interleaves.
        w13[:, 0::2].copy_(gate_w)
        w13[:, 1::2].copy_(up_w)
        s13[:, 0::2].copy_(gate_s)
        s13[:, 1::2].copy_(up_s)
        w2.copy_(down_w)
        s2.copy_(down_s)
        del up_w, up_s, gate_w, gate_s, down_w, down_s

        gate_up = torch.tensor([[6.0 * g, 6.0] for g in gate_s2], dtype=torch.float32, device=device)
        down = torch.tensor([[6.0 * d, 6.0] for d in down_s2], dtype=torch.float32, device=device)
        g13 = persistent_copy(gate_up.t().contiguous())
        g2 = persistent_copy(down.t().contiguous())
        for tensor in (w13, s13, w2, s2, g13, g2):
            record_numeric_tensor(tensor)
        return _MiniExperts(w13=w13, s13=s13, g13=g13, w2=w2, s2=s2, g2=g2, nvfp4=True)

    def _hybrid_experts(self, prefix: str, ids: tuple[int, ...], first: int, last: int,
                        runtime) -> object:
        """Hot experts in the format the runtime was exported for (native NVFP4 or MXFP4)."""
        if runtime.config.format_for_layer(self._layer_for_prefix(prefix)) == 1:
            # Row-layout native ModelOpt NVFP4 expert tensors: the checkpoint's block-16
            # scales and (amax, denominator) pair are kept verbatim, so the hot slots match
            # the XFW2 pool bytes and run on the fast-tile kernel (no b12x twin layout).
            return self._nvfp4_experts(prefix, ids, first, last)
        return self._mxfp4_experts(prefix, ids, first, last)

    @staticmethod
    def _layer_for_prefix(prefix: str) -> int:
        # ``model.layers.<L>.mlp.experts`` -> L
        return int(prefix.split("layers.", 1)[1].split(".", 1)[0])

    def _mxfp4_experts(self, prefix: str, ids: tuple[int, ...], first: int, last: int):
        from b12x.moe import fused_moe as moe

        config = self.config
        hidden = config.hidden
        local = last - first
        count = len(ids)
        device = self.device

        up_w = torch.empty((count, local, hidden // 2), dtype=torch.uint8, device=device)
        up_s = torch.empty((count, local, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
        gate_w = torch.empty((count, local, hidden // 2), dtype=torch.uint8, device=device)
        gate_s = torch.empty((count, local, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
        down_w = torch.empty((count, hidden, local // 2), dtype=torch.uint8, device=device)
        down_s = torch.empty((count, hidden, local // 16), dtype=torch.float8_e4m3fn, device=device)

        up_s2: list[float] = []
        gate_s2: list[float] = []
        down_s2: list[float] = []
        for idx, expert_id in enumerate(ids):
            ep = f"{prefix}.{expert_id}"
            up_s2.append(float(self._sources[f"{ep}.up_proj.weight_scale_2"].item()))
            gate_s2.append(float(self._sources[f"{ep}.gate_proj.weight_scale_2"].item()))
            down_s2.append(float(self._sources[f"{ep}.down_proj.weight_scale_2"].item()))

            self._copy(up_w[idx], self._sources[f"{ep}.up_proj.weight"][first:last], numeric=False)
            self._copy(up_s[idx], self._sources[f"{ep}.up_proj.weight_scale"][first:last], numeric=False)
            self._copy(gate_w[idx], self._sources[f"{ep}.gate_proj.weight"][first:last], numeric=False)
            self._copy(gate_s[idx], self._sources[f"{ep}.gate_proj.weight_scale"][first:last], numeric=False)
            self._copy(down_w[idx], self._sources[f"{ep}.down_proj.weight"][:, first // 2:last // 2], numeric=False)
            self._copy(down_s[idx], self._sources[f"{ep}.down_proj.weight_scale"][:, first // 16:last // 16], numeric=False)

        self._session.flush()

        w13 = torch.empty((count, 2 * local, hidden // 2), dtype=torch.uint8, device=device)
        w2 = torch.empty((count, hidden, local // 2), dtype=torch.uint8, device=device)
        s13 = torch.empty((count, 2 * local, hidden // 32), dtype=torch.uint8, device=device)
        s2 = torch.empty((count, hidden, local // 32), dtype=torch.uint8, device=device)

        for idx in range(count):
            up_q, up_sb = _nvfp4_to_mxfp4_gpu(up_w[idx], up_s[idx], up_s2[idx])
            gate_q, gate_sb = _nvfp4_to_mxfp4_gpu(gate_w[idx], gate_s[idx], gate_s2[idx])
            down_q, down_sb = _nvfp4_to_mxfp4_gpu(down_w[idx], down_s[idx], down_s2[idx])
            w13[idx, :local].copy_(up_q)
            w13[idx, local:].copy_(gate_q)
            w2[idx].copy_(down_q)
            s13[idx, :local].copy_(up_sb)
            s13[idx, local:].copy_(gate_sb)
            s2[idx].copy_(down_sb)

        del up_w, up_s, gate_w, gate_s, down_w, down_s

        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden, intermediate_size=local),
            constraints=moe.WeightPlanConstraints(scale_compression=None),
        )
        g13 = persistent_copy(torch.ones(count, dtype=torch.float32, device=device))
        g2 = persistent_copy(torch.ones(count, dtype=torch.float32, device=device))
        record_numeric_tensor(g13)
        record_numeric_tensor(g2)
        packed = moe.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=g13, w2_global_scales=g2,
        )
        prepared = moe.prepare_weights(plan=plan, weights=packed, scale_scratch=None,
                                       allocate=persistent_empty)
        del w13, w2, s13, s2, packed
        for attr in ("w1_fp4", "w1_blockscale", "w2_fp4", "w2_blockscale"):
            t = getattr(prepared, attr, None)
            if t is not None:
                record_numeric_tensor(t)
        return prepared

    def _mxfp4_bf16_experts(self, prefix: str, ids: tuple[int, ...], first: int, last: int):
        from b12x.moe import fused_moe as moe

        config = self.config
        hidden = config.hidden
        local = last - first
        count = len(ids)
        device = self.device

        up_w = torch.empty((count, local, hidden), dtype=torch.bfloat16, device=device)
        gate_w = torch.empty((count, local, hidden), dtype=torch.bfloat16, device=device)
        down_w = torch.empty((count, hidden, local), dtype=torch.bfloat16, device=device)

        for idx, expert_id in enumerate(ids):
            ep = f"{prefix}.{expert_id}"
            self._copy(up_w[idx], self._sources[f"{ep}.up_proj.weight"][first:last], numeric=False)
            self._copy(gate_w[idx], self._sources[f"{ep}.gate_proj.weight"][first:last], numeric=False)
            self._copy(down_w[idx], self._sources[f"{ep}.down_proj.weight"][:, first:last], numeric=False)

        self._session.flush()

        w13 = torch.empty((count, 2 * local, hidden // 2), dtype=torch.uint8, device=device)
        w2 = torch.empty((count, hidden, local // 2), dtype=torch.uint8, device=device)
        s13 = torch.empty((count, 2 * local, hidden // 32), dtype=torch.uint8, device=device)
        s2 = torch.empty((count, hidden, local // 32), dtype=torch.uint8, device=device)

        for idx in range(count):
            up_q, up_sb = _bf16_to_mxfp4_gpu(up_w[idx])
            gate_q, gate_sb = _bf16_to_mxfp4_gpu(gate_w[idx])
            down_q, down_sb = _bf16_to_mxfp4_gpu(down_w[idx])
            w13[idx, :local].copy_(up_q)
            w13[idx, local:].copy_(gate_q)
            w2[idx].copy_(down_q)
            s13[idx, :local].copy_(up_sb)
            s13[idx, local:].copy_(gate_sb)
            s2[idx].copy_(down_sb)

        del up_w, gate_w, down_w

        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=moe.ActivationSpec(mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16),
            geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden, intermediate_size=local),
            constraints=moe.WeightPlanConstraints(scale_compression=None),
        )
        g13 = persistent_copy(torch.ones(count, dtype=torch.float32, device=device))
        g2 = persistent_copy(torch.ones(count, dtype=torch.float32, device=device))
        record_numeric_tensor(g13)
        record_numeric_tensor(g2)
        packed = moe.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=g13, w2_global_scales=g2,
        )
        prepared = moe.prepare_weights(plan=plan, weights=packed, scale_scratch=None,
                                       allocate=persistent_empty)
        del w13, w2, s13, s2, packed
        for attr in ("w1_fp4", "w1_blockscale", "w2_fp4", "w2_blockscale"):
            t = getattr(prepared, attr, None)
            if t is not None:
                record_numeric_tensor(t)
        return prepared

    def _load_hybrid_experts(self, layer: int, runtime, first: int, last: int):
        """Load only this layer's GPU-hot experts; the cold ones stay in the XFW1 pool."""
        from xflare_recipes.hybrid_moe import HybridLayerExperts

        config = self.config
        prefix = f"{PREFIX}.layers.{layer}.mlp.experts"
        hot = _HYBRID["hot_ids"]
        slot_layer = layer - config.dense_layers           # the runtime numbers routed layers
        if not 0 <= slot_layer < len(hot):
            raise ValueError(f"layer {layer} has no hot-expert row")
        ids = tuple(hot[slot_layer])
        src_w = self._sources[f"{prefix}.0.gate_proj.weight"]
        if src_w.dtype == torch.uint8:
            hot_weights = self._hybrid_experts(prefix, ids, first, last, runtime)
        else:
            hot_weights = self._mxfp4_bf16_experts(prefix, ids, first, last)
        staged = staged_1 = None
        if (layer == config.dense_layers and runtime.config.stage_prefill
                and runtime.config.host_mode == "mailbox"):
            # Prefill above the single-shot token budget runs through the staged tile path, which
            # needs one layer's tile experts registered up front (xflare's loader does this too).
            tile = min(runtime.config.stage_tile_experts, config.experts)
            stage_ids = tuple(range(tile))
            fmt = runtime.config.format_for_layer(layer)
            if fmt == 1:
                # Stage-DMA rings upload native NVFP4 tiles, so the staged container keeps the
                # checkpoint bytes and the (amax, denominator) pair the format-aware ring expects.
                staged = self._nvfp4_experts(prefix, stage_ids, first, last)
                staged_1 = (self._nvfp4_experts(prefix, stage_ids, first, last)
                            if runtime.config.stage_dma else None)
                runtime.register_stage_experts_for_format(fmt, staged, staged_1)
            else:
                staged = self._mxfp4_experts(prefix, stage_ids, first, last)
                staged_1 = (self._mxfp4_experts(prefix, stage_ids, first, last)
                            if runtime.config.stage_dma else None)
                runtime.register_stage_experts(staged, staged_1)
        slot_map = runtime.register_layer_map(layer, list(ids))
        if runtime.config.host_mode == "mailbox":
            runtime.register_layer_weights(layer, hot_weights)
        return HybridLayerExperts(layer=layer, hot_weights=hot_weights, hot_slot_map=slot_map,
                                  num_total_experts=config.experts, hot_slots=len(ids), runtime=runtime,
                                  stage_weights=staged, stage_weights_1=staged_1)

    def _fp4_experts(self, prefix: str, ids: tuple[int, ...], first: int, last: int):
        config = self.config
        return self.load_fp4_experts(
            tuple(f"{prefix}.{i}" for i in ids),
            hidden_size=config.hidden, intermediate_size=config.moe_intermediate,
            intermediate_range=(first, last), format="nvfp4", activation_mode="a4",
            scale_vectors=self._hybrid_scale_vectors(prefix, ids))

    def _hybrid_scale_vectors(self, prefix: str, ids: tuple[int, ...]):
        def stack(suffix: str, projections):
            rows = [self._sources[f"{prefix}.{i}.{p}.{suffix}"] for i in ids for p in projections]
            return torch.stack(rows).reshape((len(ids), len(projections)) + tuple(rows[0].shape)).float()

        gate_up_gain = stack("weight_scale_2", ("up_proj", "gate_proj"))
        down_gain = stack("weight_scale_2", ("down_proj",)).squeeze(1)
        gate_up_act = stack("input_scale", ("gate_proj", "up_proj"))
        down_act = stack("input_scale", ("down_proj",)).squeeze(1)
        a1 = torch.maximum(gate_up_act[:, 0], gate_up_act[:, 1])
        return (gate_up_gain.contiguous(), down_gain.contiguous(),
                a1.reciprocal().contiguous(), down_act.reciprocal().contiguous())

    # -- shared DSA indexer ----------------------------------------------------
    def load_indexer(self, layer: int) -> IndexerWeights | None:
        config = self.config
        if layer == NEXTN_LAYER:
            owner = NEXTN_LAYER
        elif layer >= config.layers:
            return None
        else:
            owner = config.indexer_layer(layer)
        cached = self._indexer_cache.get(owner)
        if cached is not None:
            return cached
        attn = f"{PREFIX}.layers.{owner}.self_attn.indexer"
        weights = IndexerWeights(
            wq_b=self.load_linear(attn + ".wq_b"),
            wk=self.load_linear(attn + ".wk"),
            k_norm_weight=self.load_tensor(attn + ".k_norm.weight"),
            k_norm_bias=self.load_tensor(attn + ".k_norm.bias"),
            weights_proj=self.load_linear(attn + ".weights_proj"),
            owner=owner,
        )
        self._indexer_cache[owner] = weights
        return weights

    # -- NextN / MTP -----------------------------------------------------------
    def load_mtp(self, layer: int = NEXTN_LAYER) -> MtpWeights:
        prefix = f"{PREFIX}.layers.{layer}"
        use_fp8 = os.environ.get("GLM_BLOCK_FP8", "1") != "0"
        enorm = self.load_tensor(prefix + ".enorm.weight")
        hnorm = self.load_tensor(prefix + ".hnorm.weight")
        eh_proj = self.load_linear(prefix + ".eh_proj", temporary=use_fp8)
        if use_fp8:
            eh_proj = _quantize_block_fp8(eh_proj)
        shared_head_norm = self.load_tensor(prefix + ".shared_head.norm.weight")
        layer_w = self.load_layer(layer)
        return MtpWeights(enorm=enorm, hnorm=hnorm, eh_proj=eh_proj,
                          shared_head_norm=shared_head_norm, layer=layer_w)
