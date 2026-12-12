# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic Hybrid CPU/GPU MoE attachment for Ignition SM120 static CUDA Graph export.

Design:
- Keeps only `hot_slots` native `b12x` MXFP4 experts per layer resident in VRAM (0 staging memcpy
  on hot hits) and maps global expert IDs [0..E-1] through a persistent GPU `hot_slot_map[E]`.
- Allocates a Node-0 Mapped-Host mailbox (`xflare_mailbox`) via `core_storage.host_allocate(...)`
  so Helios maps the mailbox at the recorded CPU=GPU UVA on startup and binds `xflare-cpu`.
- Hooks `PreparedRoutedExperts.__new__` cleanly (without modifying upstream `hyperflare_recipes`)
  to dispatch `HybridLayerExperts` into `PreparedHybridRoutedExperts`.
- Supports `host_mode="stub"` (T0.6a / T0.7 SM120 TP1 export + VRAM accounting) and
  `host_mode="mailbox"` (Phase 1+ full GPU-hot + CPU-miss concurrent execution).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, ClassVar

import torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .common import (
    EXPERT_FMT_B12X_MXFP4,
    EXPERT_FMT_ROW_MXFP8,
    EXPERT_FMT_ROW_NVFP4,
)
from .ops import ensure_custom_ops_registered

# Register `torch.ops.xflare.*` schemas + FakeTensor metas at import time so
# Ignition's `compile_workers` subprocesses always see the custom ops cleanly
# (without loading the CUDA `.so` prematurely before `with ModuleImages():`).
ensure_custom_ops_registered()


# Default Node-0 Mapped-Host mailbox size: 8 MiB (4 THP pages on Node 0; ABI v3 supports up to
# 256 tokens x 5120 BF16 input/output + 1536 CpuRoutes -> 4x fewer cold prefill reads!).
DEFAULT_MAILBOX_BYTES = 8 * 1024 * 1024
MAX_SINGLE_SHOT_TOKENS = 256
STAGE_TILE_EXPERTS = 32
STAGE_PREFILL_MIN_TOKENS = 2048
DECODE_TIMEOUT_NS = 50_000_000      # 50 ms hardware %globaltimer guard
PREFILL_TIMEOUT_NS = 4_000_000_000  # 4 s per prefill chunk/tile guard


def compute_stage_slab_bytes(hidden_size: int, intermediate_size: int, tile_experts: int = STAGE_TILE_EXPERTS) -> int:
    """Exact byte size of one `b12x` W4A8 staging slab matching `crates/xflare-cpu/src/stage.rs`."""
    b_w1 = tile_experts * (2 * intermediate_size) * (hidden_size // 2)
    b_s1 = tile_experts * (2 * intermediate_size) * (hidden_size // 32)
    b_w2 = tile_experts * hidden_size * (intermediate_size // 2)
    b_s2 = tile_experts * hidden_size * (intermediate_size // 32)
    off = (b_w1 + 63) & ~63
    off = (off + b_s1 + 63) & ~63
    off = (off + b_w2 + 63) & ~63
    return (off + b_s2 + 4095) & ~4095


@dataclass(frozen=True)
class HybridMoeConfig:
    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    hot_slots: int
    host_mode: str = "stub"  # "stub" (T0.6a/T0.7) | "mailbox" (Phase 1+)
    mailbox_bytes: int = DEFAULT_MAILBOX_BYTES
    stage_prefill: bool = False  # Phase 3 double-buffered GPU PCIe 5.0 H2D cold-expert streaming
    stage_dma: bool = True  # Phase 3.6 ABI v6/v9 direct Hardware Copy Engine DMA (Socket-0 MPOL_INTERLEAVE)
    stage_tile_experts: int = STAGE_TILE_EXPERTS
    stage_min_tokens: int = STAGE_PREFILL_MIN_TOKENS
    stage_layer_end: int | None = 20  # Layer upper bound for Stage-DMA prefill (`None` = all `num_layers`; `20` = DS4.1 encoder)
    max_moe_chunk_tokens: int = 16384  # Max tokens per sub-call inside Stage-DMA prefill (`16384` b12x / compacted SiTU)
    layer_formats: tuple[int, ...] = ()  # Per-layer format code (`0`=b12x_mxfp4, `1`=row_nvfp4, `2`=row_mxfp8)
    activation: str = "silu"  # Activation of row-format (`MiniExperts`) experts: `silu` (GLM) / `situ` (Inkling-2)
    dynamic_hot_swap: bool = False  # Phase 3.5 zero-cost inter-step async DMA dynamic GPU hot-slot swap
    cpushare_prefill: bool = False  # v2.3 zero-VRAM cooperative Prefill CPU-Share (offload last 2 cold tiles)
    elastic_hot_slots: int = 0  # Read-only DDR5-backed elastic GPU hot slots sharing the prefill/stage arena

    def resolved_stage_layer_end(self) -> int:
        return self.num_layers if self.stage_layer_end is None else int(self.stage_layer_end)

    def format_for_layer(self, layer: int) -> int:
        if 0 <= layer < len(self.layer_formats):
            return int(self.layer_formats[layer])
        return EXPERT_FMT_B12X_MXFP4


class HybridMoeRuntime:
    """Owns the Node-0 Mapped-Host mailbox, optional Phase 3 staging slab, and per-layer lookup tables."""

    def __init__(self, config: HybridMoeConfig, *, device: torch.device, core_storage: Any) -> None:
        self.config = config
        self.device = device
        self.mailbox = core_storage.host_allocate("xflare_mailbox", (config.mailbox_bytes,), torch.uint8)
        try:
            self.mailbox.name = "xflare_mailbox"
        except AttributeError:
            pass
        # Persistent GPU-side monotonic sequence state: [0]=monotonic seq, [1]=active seq (0=skip)
        seq_init = torch.zeros((2,), dtype=torch.int64, device=device)
        self.dev_seq_state = persistent_copy(seq_init)
        record_numeric_tensor(self.dev_seq_state)
        self.layer_maps: dict[int, torch.Tensor] = {}
        self.layer_hot_tensors: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.layer_hot_tensors_v9: dict[
            int,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.layer_tile_eids: dict[int, list[torch.Tensor]] = {}
        self.layer_tile_maps: dict[int, list[torch.Tensor]] = {}
        self.layer_tile_2d: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.stage_slab: Any = None
        self.stage_experts: Any = None
        self.stage_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.stage_experts_pair: tuple[Any, Any] | None = None
        self.stage_tensors_pair: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.stage_experts_by_fmt: dict[int, tuple[Any, Any]] = {}
        self.stage_tensors_v9_by_fmt: dict[
            int,
            tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]],
        ] = {}
        self.stage_ring_experts_by_fmt: dict[int, tuple[Any, ...]] = {}
        self.stage_ring_layout_by_fmt: dict[int, tuple[torch.Tensor, int, int, int, int, int, int, int]] = {}
        self.layer_elastic_weights: dict[int, Any] = {}
        self.layer_elastic_tensors_v9: dict[
            int,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.elastic_layer_end_bytes: dict[int, int] = {}
        self.shared_arena_u8: torch.Tensor | None = None
        self.stage_arena_u8: torch.Tensor | None = None
        self.lm_arena_u8: torch.Tensor | None = None
        self.lm_workspace_u8: torch.Tensor | None = None
        self.stage_ring_bytes: int = 0
        self.suppress_stage: bool = False
        self.skip_prepare: bool = False
        self._sentinel_u8: torch.Tensor | None = None
        self._sentinel_f32: torch.Tensor | None = None
        self._sentinel_i32_1d: torch.Tensor | None = None
        # Materialise the ABI v9 optional-plane sentinels up front: creating them lazily inside a
        # traced region records an `is None` Dynamo guard that then fails on the next warm run.
        if self.config.host_mode == "mailbox":
            self.get_v9_sentinels()
        # Shared preparation-only example buffers keyed by shape to avoid 40x VRAM duplication!
        self._example_routes: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._example_mxfp8: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        # Share stateless `stage_moe_pair` (m0, m1) across ALL encoder layers & ALL capacities sharing
        # the same `moe_chunk_tokens` (`stage_experts_pair[0/1]` are identical GPU weight tensors across layers!)
        # -> cuts 360 duplicate PreparedRoutedExperts down to ~8, saving >1 GiB VRAM & 2x compile time!
        self._shared_stage_moe_pairs: dict[tuple[Any, ...], tuple[Any, Any]] = {}
        self._shared_situ_stage_pairs: dict[tuple[Any, ...], tuple[Any, Any]] = {}
        # ABI v6 Hardware-Copy-Engine DMA uses Socket-0 MPOL_INTERLEAVE(Node 0..3) pinned RAM in Rust,
        # eliminating the 573.75 MiB Node-0 Mapped-Host slab and SM copy kernel completely!
        if config.stage_prefill and config.host_mode == "mailbox" and not getattr(config, "stage_dma", True):
            slab_bytes = compute_stage_slab_bytes(
                config.hidden_size, config.intermediate_size, config.stage_tile_experts
            )
            self.stage_slab = core_storage.host_allocate("xflare_stage_slab", (2 * slab_bytes,), torch.uint8)
        if config.host_mode == "mailbox":
            # Load SM120 CUDA custom ops INSIDE `with ModuleImages():` so CUPTI records their cubins!
            from xflare_recipes.ops import load_hybrid_ops

            load_hybrid_ops()

    def get_example_routes(self, tokens: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (tokens, top_k)
        pair = self._example_routes.get(key)
        if pair is None:
            ids = torch.zeros((tokens, top_k), dtype=torch.int32, device=self.device)
            w = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=self.device)
            pair = (ids, w)
            self._example_routes[key] = pair
        return pair

    def get_example_mxfp8(self, tokens: int, hidden: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (tokens, hidden)
        pair = self._example_mxfp8.get(key)
        if pair is None:
            a_fp8 = torch.zeros((tokens, hidden), dtype=torch.float8_e4m3fn, device=self.device)
            a_sc = torch.full((tokens, hidden // 32), 127, dtype=torch.uint8, device=self.device)
            pair = (a_fp8, a_sc)
            self._example_mxfp8[key] = pair
        return pair

    def release_examples(self) -> None:
        self._example_routes.clear()
        self._shared_situ_stage_pairs.clear()
        for a_fp8, a_sc in self._example_mxfp8.values():
            if a_fp8.is_cuda and a_fp8.untyped_storage().nbytes() > 0:
                a_fp8.untyped_storage().resize_(0)
            if a_sc.is_cuda and a_sc.untyped_storage().nbytes() > 0:
                a_sc.untyped_storage().resize_(0)
        self._example_mxfp8.clear()

    def register_stage_experts(self, stage_experts: Any, stage_experts_1: Any = None) -> None:
        """Bind shared `S_stage=16` GPU `b12x` staging weight container(s) (double-buffered for ABI v6 DMA)."""
        self.stage_experts = stage_experts
        t0 = (
            stage_experts.w1_fp4,
            stage_experts.w1_blockscale,
            stage_experts.w2_fp4,
            stage_experts.w2_blockscale,
        )
        self.stage_tensors = t0
        if stage_experts_1 is not None:
            t1 = (
                stage_experts_1.w1_fp4,
                stage_experts_1.w1_blockscale,
                stage_experts_1.w2_fp4,
                stage_experts_1.w2_blockscale,
            )
            self.stage_experts_pair = (stage_experts, stage_experts_1)
            self.stage_tensors_pair = (t0, t1)

    def get_v9_sentinels(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lazily allocate non-empty recorded persistent 1-element sentinels for ABI v9 optional planes."""
        if self._sentinel_u8 is None:
            self._sentinel_u8 = persistent_copy(torch.zeros((1,), dtype=torch.uint8, device=self.device))
            record_numeric_tensor(self._sentinel_u8)
        if self._sentinel_f32 is None:
            self._sentinel_f32 = persistent_copy(torch.zeros((1,), dtype=torch.float32, device=self.device))
            record_numeric_tensor(self._sentinel_f32)
        if self._sentinel_i32_1d is None:
            self._sentinel_i32_1d = persistent_copy(torch.zeros((1,), dtype=torch.int32, device=self.device))
            record_numeric_tensor(self._sentinel_i32_1d)
        return self._sentinel_u8, self._sentinel_f32, self._sentinel_i32_1d

    def register_stage_experts_for_format(
        self,
        expert_format: int,
        stage_experts_0: Any,
        stage_experts_1: Any,
    ) -> None:
        """Bind double-buffered 6-plane staging weight containers (`MiniExperts` NVFP4 or MXFP8) for ABI v9 DMA."""
        _, sf32, _ = self.get_v9_sentinels()
        has_gain = int(expert_format) == EXPERT_FMT_ROW_NVFP4
        t0 = (
            stage_experts_0.w13,
            stage_experts_0.s13,
            stage_experts_0.g13 if has_gain else sf32,
            stage_experts_0.w2,
            stage_experts_0.s2,
            stage_experts_0.g2 if has_gain else sf32,
        )
        t1 = (
            stage_experts_1.w13,
            stage_experts_1.s13,
            stage_experts_1.g13 if has_gain else sf32,
            stage_experts_1.w2,
            stage_experts_1.s2,
            stage_experts_1.g2 if has_gain else sf32,
        )
        self.stage_experts_by_fmt[int(expert_format)] = (stage_experts_0, stage_experts_1)
        self.stage_tensors_v9_by_fmt[int(expert_format)] = (t0, t1)

    def register_layer_weights(self, layer: int, hot_weights: Any) -> None:
        """Retain canonical GPU tensor views for Phase 3.5 dynamic hot-slot DMA swapping (v8 4-plane or v9 6-plane)."""
        if hot_weights is None:
            return
        if self.config.dynamic_hot_swap and self.config.host_mode == "mailbox":
            if hasattr(hot_weights, "w1_fp4"):
                self.layer_hot_tensors[layer] = (
                    hot_weights.w1_fp4,
                    hot_weights.w1_blockscale,
                    hot_weights.w2_fp4,
                    hot_weights.w2_blockscale,
                )
                _, sf32, _ = self.get_v9_sentinels()
                self.layer_hot_tensors_v9[layer] = (
                    hot_weights.w1_fp4,
                    hot_weights.w1_blockscale,
                    sf32,
                    hot_weights.w2_fp4,
                    hot_weights.w2_blockscale,
                    sf32,
                )
            elif hasattr(hot_weights, "w13"):
                _, sf32, _ = self.get_v9_sentinels()
                fmt = self.config.format_for_layer(layer)
                has_gain = fmt == EXPERT_FMT_ROW_NVFP4
                self.layer_hot_tensors_v9[layer] = (
                    hot_weights.w13,
                    hot_weights.s13,
                    hot_weights.g13 if has_gain else sf32,
                    hot_weights.w2,
                    hot_weights.s2,
                    hot_weights.g2 if has_gain else sf32,
                )

    def register_layer_map(
        self,
        layer: int,
        hot_expert_ids: list[int],
        *,
        cold_rank_order: list[int] | None = None,
    ) -> torch.Tensor:
        slot_map = torch.full((self.config.num_experts,), -1, dtype=torch.int32, device=self.device)
        hot_set: set[int] = set()
        for slot, eid in enumerate(hot_expert_ids):
            if 0 <= eid < self.config.num_experts:
                slot_map[eid] = slot
                hot_set.add(eid)
        persisted = persistent_copy(slot_map)
        record_numeric_tensor(persisted)
        self.layer_maps[layer] = persisted

        if self.config.stage_prefill and self.config.host_mode == "mailbox":
            if cold_rank_order is not None:
                seen: set[int] = set(hot_set)
                cold_ids: list[int] = []
                for e in cold_rank_order:
                    if 0 <= e < self.config.num_experts and e not in seen:
                        cold_ids.append(e)
                        seen.add(e)
                for e in range(self.config.num_experts):
                    if e not in seen:
                        cold_ids.append(e)
            else:
                cold_ids = [e for e in range(self.config.num_experts) if e not in hot_set]
            tile_sz = self.config.stage_tile_experts
            # Ensure at least 1 spare `-1` slot exists in the last tile when `dynamic_hot_swap=True`
            # so lock-free 3-stage swapping maintains a strict 384-expert bijection at every nanosecond!
            need_spare = 1 if self.config.dynamic_hot_swap else 0
            num_tiles = (len(cold_ids) + need_spare + tile_sz - 1) // tile_sz
            eids_2d_cpu = torch.full((num_tiles, tile_sz), -1, dtype=torch.int32)
            maps_2d_cpu = torch.full((num_tiles, self.config.num_experts), -1, dtype=torch.int32)
            # Round 4 Snake-Balanced GPU Tiles + Zipf Cold-Tail:
            # Round 3 CUPTI proved monotonic Zipf-descending tiles cause +290 ms Jensen's-inequality
            # compute/DMA imbalance (`sum(max(c_t, D))`). Instead:
            # - Keep the coldest tail experts in the final tile(s) (last 2 tiles = 34..36 coldest experts
            #   for Compact Zipf CPU-Share when `cpushare_prefill=True`, or final remainder tile otherwise).
            # - Snake-distribute (`0..G-1, G-1..0`) all GPU-streamed experts across GPU tiles `0..G-1`
            #   so every GPU tile has identical expected compute load -> minimal `hybrid_stage_wait`!
            gpu_tiles = (num_tiles - 2) if (self.config.cpushare_prefill and num_tiles >= 4) else (len(cold_ids) // tile_sz)
            gpu_count = min(len(cold_ids), gpu_tiles * tile_sz)
            gpu_cold = cold_ids[:gpu_count]
            tail_cold = cold_ids[gpu_count:]
            if gpu_tiles > 0:
                tile_pos = [0] * gpu_tiles
                for idx, ce in enumerate(gpu_cold):
                    row = idx // gpu_tiles
                    col = idx % gpu_tiles
                    t = col if (row % 2 == 0) else (gpu_tiles - 1 - col)
                    pos = tile_pos[t]
                    tile_pos[t] = pos + 1
                    eids_2d_cpu[t, pos] = ce
                    maps_2d_cpu[t, ce] = pos
            for idx, ce in enumerate(tail_cold):
                t = gpu_tiles + (idx // tile_sz)
                pos = idx % tile_sz
                eids_2d_cpu[t, pos] = ce
                maps_2d_cpu[t, ce] = pos
            eids_2d_p = persistent_copy(eids_2d_cpu.to(self.device))
            record_numeric_tensor(eids_2d_p)
            maps_2d_p = persistent_copy(maps_2d_cpu.to(self.device))
            record_numeric_tensor(maps_2d_p)
            self.layer_tile_2d[layer] = (eids_2d_p, maps_2d_p)
            self.layer_tile_eids[layer] = [eids_2d_p[t] for t in range(num_tiles)]
            self.layer_tile_maps[layer] = [maps_2d_p[t] for t in range(num_tiles)]
        return persisted

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        buffers["xflare_mailbox"] = self.mailbox.device_view
        if self.stage_slab is not None:
            buffers["xflare_stage_slab"] = self.stage_slab.device_view
        if self.shared_arena_u8 is not None:
            buffers["xflare_shared_arena"] = self.shared_arena_u8
        if self.stage_arena_u8 is not None:
            buffers["xflare_stage_arena"] = self.stage_arena_u8
        if self.lm_arena_u8 is not None:
            buffers["xflare_lm_arena"] = self.lm_arena_u8

    @staticmethod
    def b12x_experts_plane_layout(
        num_slots: int,
        hidden: int,
        inter: int,
        align: int = 256,
    ) -> tuple[int, int, int, int]:
        """Exact byte offsets `(s1_off, w2_off, s2_off, stride)` for `num_slots` b12x W4A8 MXFP4 experts."""
        w1_b = num_slots * (2 * inter) * (hidden // 2)
        s1_b = num_slots * (2 * inter) * (hidden // 32)
        w2_b = num_slots * hidden * (inter // 2)
        s2_b = num_slots * hidden * (inter // 32)
        s1_off = (w1_b + align - 1) & ~(align - 1)
        w2_off = (s1_off + s1_b + align - 1) & ~(align - 1)
        s2_off = (w2_off + w2_b + align - 1) & ~(align - 1)
        stride = (s2_off + s2_b + 4095) & ~4095
        return s1_off, w2_off, s2_off, stride

    @classmethod
    def view_b12x_experts_from_u8(
        cls,
        arena_u8: torch.Tensor,
        base_off: int,
        num_slots: int,
        hidden: int,
        inter: int,
        *,
        swiglu_limit: float | None = 7.0,
    ) -> Any:
        """Construct zero-copy `b12x` W4A8 `PreparedExperts` directly inside `arena_u8[base_off : base_off + stride]`."""
        from b12x.moe import fused_moe as moe
        from ignition.preparation.persistent import persistent_empty

        s1_off, w2_off, s2_off, _ = cls.b12x_experts_plane_layout(num_slots, hidden, inter)
        w1_b = num_slots * (2 * inter) * (hidden // 2)
        s1_b = num_slots * (2 * inter) * (hidden // 32)
        w2_b = num_slots * hidden * (inter // 2)
        s2_b = num_slots * hidden * (inter // 32)
        w13 = arena_u8[base_off : base_off + w1_b].view(num_slots, 2 * inter, hidden // 2)
        s13 = arena_u8[base_off + s1_off : base_off + s1_off + s1_b].view(num_slots, 2 * inter, hidden // 32)
        w2 = arena_u8[base_off + w2_off : base_off + w2_off + w2_b].view(num_slots, hidden, inter // 2)
        s2 = arena_u8[base_off + s2_off : base_off + s2_off + s2_b].view(num_slots, hidden, inter // 32)
        ones_1 = persistent_copy(torch.ones((num_slots,), dtype=torch.float32, device=arena_u8.device))
        ones_2 = persistent_copy(torch.ones((num_slots,), dtype=torch.float32, device=arena_u8.device))
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            geometry=moe.MoEGeometry(num_experts=num_slots, hidden_size=hidden, intermediate_size=inter),
            activation=moe.ActivationSpec(
                mode="a8",
                nonlinearity="silu",
                swiglu_limit=swiglu_limit,
                io_dtype=torch.bfloat16,
            ),
        )
        packed = moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=ones_1,
            w2_global_scales=ones_2,
        )
        prep = moe.prepare_weights(plan=plan, weights=packed, allocate=persistent_empty)
        if (
            prep.w1_fp4.data_ptr() != w13.data_ptr()
            or prep.w1_blockscale.data_ptr() != s13.data_ptr()
            or prep.w2_fp4.data_ptr() != w2.data_ptr()
            or prep.w2_blockscale.data_ptr() != s2.data_ptr()
        ):
            raise RuntimeError("b12x W4A8 preparation did not stay zero-copy inside shared_arena_u8")
        return prep

    def allocate_and_bind_b12x_shared_arena(
        self,
        *,
        lm_workspace_bytes: int = 0,
        swiglu_limit: float | None = 7.0,
        lm_pool: Any = None,
    ) -> int:
        """Allocate runtime GPU byte arena(s) for `b12x` W4A8 hybrid MoE shared across disjoint modes:
        - Region 0 (`stage_arena_u8`, kept mapped during `session.tune()`): double-buffered `b12x`
          Stage-DMA buffers (`2 x S_tile`) + elastic hot layers `0..n_in_stage-1` (always includes Layer 0).
        - Region 1 (`lm_arena_u8`, allocated inside `lm_pool` when provided so its `~4.5 GiB` physical
          backing can be released during `session.tune()` and rematerialized before graph capture!):
          Layer-Major 64K workspace + elastic hot layers `n_in_stage..L-1`.
        Falls back to one unified `shared_arena_u8` when `lm_pool is None`.
        """
        cfg = self.config
        if cfg.host_mode != "mailbox":
            return 0
        h, inter, tile_n = cfg.hidden_size, cfg.intermediate_size, cfg.stage_tile_experts
        stage_ring_bytes = 0
        stage_stride = 0
        if cfg.stage_prefill and cfg.stage_dma:
            _, _, _, stage_stride = self.b12x_experts_plane_layout(tile_n, h, inter)
            stage_ring_bytes = (2 * stage_stride + 4095) & ~4095

        lm_ws_aligned = (int(lm_workspace_bytes) + 4095) & ~4095
        elas_slots = int(cfg.elastic_hot_slots) if (cfg.hot_slots > 0 and cfg.dynamic_hot_swap) else 0
        if 0 < elas_slots < cfg.top_k:
            raise ValueError(
                f"b12x elastic_hot_slots ({elas_slots}) must be 0 or >= top_k ({cfg.top_k})"
            )

        if lm_pool is not None and stage_ring_bytes > 0:
            e_stride = 0
            n_in_stage = 0
            if elas_slots > 0:
                _, _, _, e_stride = self.b12x_experts_plane_layout(elas_slots, h, inter)
                n_in_stage = min(cfg.num_layers, max(1, stage_ring_bytes // e_stride))
            stage_bytes = max(stage_ring_bytes, n_in_stage * e_stride)
            rem_layers = max(0, cfg.num_layers - n_in_stage) if elas_slots > 0 else 0
            lm_bytes = max(lm_ws_aligned, rem_layers * e_stride)

            stage_arena = torch.zeros((stage_bytes,), dtype=torch.uint8, device=self.device)
            self.stage_arena_u8 = stage_arena
            self.shared_arena_u8 = None
            self.stage_ring_bytes = stage_ring_bytes
            s0 = self.view_b12x_experts_from_u8(stage_arena, 0, tile_n, h, inter, swiglu_limit=swiglu_limit)
            s1 = self.view_b12x_experts_from_u8(stage_arena, stage_stride, tile_n, h, inter, swiglu_limit=swiglu_limit)
            self.register_stage_experts(s0, s1)

            lm_arena = None
            if lm_bytes > 0:
                with lm_pool:
                    lm_arena = torch.zeros((lm_bytes,), dtype=torch.uint8, device=self.device)
                self.lm_arena_u8 = lm_arena
                if lm_workspace_bytes > 0:
                    self.lm_workspace_u8 = lm_arena

            if elas_slots > 0:
                _, sf32, _ = self.get_v9_sentinels()
                # Pin representative boundary layers (L0 + decoder_start L20 + L1/L2/L15/L21) in the
                # always-mapped `stage_arena` so every coalesced `b12x` tuning group benchmarks mapped VRAM
                # while `lm_arena` (32 layers = 4.48 GiB) unmaps cleanly during `session.tune()`!
                pin_candidates = (0, cfg.num_layers // 2, 1, 2, 15, cfg.num_layers // 2 + 1)
                stage_layer_list: list[int] = []
                for cand in pin_candidates:
                    if 0 <= cand < cfg.num_layers and cand not in stage_layer_list and len(stage_layer_list) < n_in_stage:
                        stage_layer_list.append(cand)
                for l in range(cfg.num_layers):
                    if len(stage_layer_list) >= n_in_stage:
                        break
                    if l not in stage_layer_list:
                        stage_layer_list.append(l)
                stage_slot_of = {l: idx for idx, l in enumerate(stage_layer_list)}
                lm_idx = 0
                for l in range(cfg.num_layers):
                    if l in stage_slot_of:
                        idx = stage_slot_of[l]
                        ew = self.view_b12x_experts_from_u8(
                            stage_arena, idx * e_stride, elas_slots, h, inter, swiglu_limit=swiglu_limit
                        )
                        self.elastic_layer_end_bytes[l] = (idx + 1) * e_stride
                    else:
                        assert lm_arena is not None
                        off = lm_idx * e_stride
                        lm_idx += 1
                        ew = self.view_b12x_experts_from_u8(
                            lm_arena, off, elas_slots, h, inter, swiglu_limit=swiglu_limit
                        )
                        self.elastic_layer_end_bytes[l] = stage_bytes + off + e_stride
                    self.layer_elastic_weights[l] = ew
                    self.layer_elastic_tensors_v9[l] = (
                        ew.w1_fp4,
                        ew.w1_blockscale,
                        sf32,
                        ew.w2_fp4,
                        ew.w2_blockscale,
                        sf32,
                    )
            return stage_bytes + lm_bytes

        prefill_total = stage_ring_bytes + lm_ws_aligned
        total_elastic_bytes = 0
        layer_elas_offs: list[tuple[int, int, int]] = []
        if elas_slots > 0:
            _, _, _, e_stride = self.b12x_experts_plane_layout(elas_slots, h, inter)
            for l in range(cfg.num_layers):
                layer_elas_offs.append((l, total_elastic_bytes, elas_slots))
                total_elastic_bytes += e_stride
                self.elastic_layer_end_bytes[l] = total_elastic_bytes

        arena_bytes = max(prefill_total, total_elastic_bytes)
        if arena_bytes <= 0:
            return 0

        arena = torch.zeros((arena_bytes,), dtype=torch.uint8, device=self.device)
        self.shared_arena_u8 = arena
        self.stage_ring_bytes = stage_ring_bytes
        if stage_ring_bytes > 0:
            s0 = self.view_b12x_experts_from_u8(arena, 0, tile_n, h, inter, swiglu_limit=swiglu_limit)
            s1 = self.view_b12x_experts_from_u8(arena, stage_stride, tile_n, h, inter, swiglu_limit=swiglu_limit)
            self.register_stage_experts(s0, s1)
        if lm_workspace_bytes > 0 and arena_bytes > stage_ring_bytes:
            self.lm_workspace_u8 = arena[stage_ring_bytes:]
        if elas_slots > 0 and layer_elas_offs:
            _, sf32, _ = self.get_v9_sentinels()
            for l, base_off, l_slots in layer_elas_offs:
                ew = self.view_b12x_experts_from_u8(arena, base_off, l_slots, h, inter, swiglu_limit=swiglu_limit)
                self.layer_elastic_weights[l] = ew
                self.layer_elastic_tensors_v9[l] = (
                    ew.w1_fp4,
                    ew.w1_blockscale,
                    sf32,
                    ew.w2_fp4,
                    ew.w2_blockscale,
                    sf32,
                )
        return arena_bytes

    @staticmethod
    def mini_experts_plane_layout(
        num_slots: int,
        hidden: int,
        inter: int,
        is_nvfp4: bool,
        align: int = 256,
    ) -> tuple[int, int, int, int, int, int]:
        pack, blk = (2, 16) if is_nvfp4 else (1, 32)
        w1_b = num_slots * (2 * inter) * (hidden // pack)
        s1_b = num_slots * (2 * inter) * (hidden // blk)
        g_el = (2 * num_slots) if is_nvfp4 else num_slots
        g1_b = g_el * 4
        w2_b = num_slots * hidden * (inter // pack)
        s2_b = num_slots * hidden * (inter // blk)
        g2_b = g_el * 4
        s1_off = (w1_b + align - 1) & ~(align - 1)
        g1_off = (s1_off + s1_b + align - 1) & ~(align - 1)
        w2_off = (g1_off + g1_b + align - 1) & ~(align - 1)
        s2_off = (w2_off + w2_b + align - 1) & ~(align - 1)
        g2_off = (s2_off + s2_b + align - 1) & ~(align - 1)
        stride = (g2_off + g2_b + 4095) & ~4095
        return s1_off, g1_off, w2_off, s2_off, g2_off, stride

    @classmethod
    def view_mini_experts_from_u8(
        cls,
        arena_u8: torch.Tensor,
        base_off: int,
        num_slots: int,
        hidden: int,
        inter: int,
        is_nvfp4: bool,
        mini_cls: Any,
    ) -> Any:
        pack, blk = (2, 16) if is_nvfp4 else (1, 32)
        w_dt = torch.uint8 if is_nvfp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if is_nvfp4 else torch.uint8
        s1_off, g1_off, w2_off, s2_off, g2_off, _ = cls.mini_experts_plane_layout(
            num_slots, hidden, inter, is_nvfp4
        )
        w1_b = num_slots * (2 * inter) * (hidden // pack)
        s1_b = num_slots * (2 * inter) * (hidden // blk)
        g_el = (2 * num_slots) if is_nvfp4 else num_slots
        g_b = g_el * 4
        w2_b = num_slots * hidden * (inter // pack)
        s2_b = num_slots * hidden * (inter // blk)

        w13 = arena_u8[base_off : base_off + w1_b].view(w_dt).view(num_slots, 2 * inter, hidden // pack)
        s13 = arena_u8[base_off + s1_off : base_off + s1_off + s1_b].view(s_dt).view(num_slots, 2 * inter, hidden // blk)
        g_shape = (2, num_slots) if is_nvfp4 else (num_slots,)
        g13 = arena_u8[base_off + g1_off : base_off + g1_off + g_b].view(torch.float32).view(g_shape)
        w2 = arena_u8[base_off + w2_off : base_off + w2_off + w2_b].view(w_dt).view(num_slots, hidden, inter // pack)
        s2 = arena_u8[base_off + s2_off : base_off + s2_off + s2_b].view(s_dt).view(num_slots, hidden, inter // blk)
        g2 = arena_u8[base_off + g2_off : base_off + g2_off + g_b].view(torch.float32).view(g_shape)
        return mini_cls(w13, s13, g13, w2, s2, g2, nvfp4=is_nvfp4)

    def allocate_and_bind_shared_arena(
        self,
        *,
        mini_cls: Any,
        lm_workspace_bytes: int = 0,
    ) -> torch.Tensor | None:
        """Allocate one unified runtime GPU byte arena shared safely across disjoint execution modes:
        - Prefill Region A `[0 .. stage_ring_bytes)`: `5`-way NVFP4 / `3`-way MXFP8 Stage-DMA ring
        - Prefill Region B `[stage_ring_bytes .. stage_ring_bytes + lm_workspace_bytes)`: Layer-Major 67K workspace
        - Decode Region `[0 .. total_elastic_bytes)`: `+S_elas` read-only DDR5-backed elastic GPU hot experts/layer
        """
        cfg = self.config
        if cfg.host_mode != "mailbox":
            return None
        h, inter, tile_n = cfg.hidden_size, cfg.intermediate_size, cfg.stage_tile_experts
        fmts_present = set(cfg.layer_formats)
        stage_ring_bytes = 0
        ring_specs: dict[int, tuple[int, tuple[int, int, int, int, int, int]]] = {}
        if cfg.stage_prefill and cfg.stage_dma:
            for fmt_code, is_nv, n_bufs in (
                (EXPERT_FMT_ROW_NVFP4, True, 5),
                (EXPERT_FMT_ROW_MXFP8, False, 3),
            ):
                if fmt_code in fmts_present:
                    lay = self.mini_experts_plane_layout(tile_n, h, inter, is_nv)
                    stride = lay[5]
                    stage_ring_bytes = max(stage_ring_bytes, n_bufs * stride)
                    ring_specs[fmt_code] = (n_bufs, lay)
        stage_ring_bytes = (stage_ring_bytes + 4095) & ~4095

        prefill_total = stage_ring_bytes + ((int(lm_workspace_bytes) + 4095) & ~4095)
        elas_slots = int(cfg.elastic_hot_slots) if (cfg.hot_slots > 0 and cfg.dynamic_hot_swap) else 0
        total_elastic_bytes = 0
        layer_elas_offs: list[tuple[int, int, bool, int]] = []
        if elas_slots > 0:
            nv_layers = sum(1 for l in range(cfg.num_layers) if cfg.format_for_layer(l) == EXPERT_FMT_ROW_NVFP4)
            mx_layers = sum(1 for l in range(cfg.num_layers) if cfg.format_for_layer(l) == EXPERT_FMT_ROW_MXFP8)
            nv_slots = elas_slots
            mx_slots = elas_slots
            if nv_layers > 0 and mx_layers > 0 and prefill_total > 0:
                # Asymmetric format-weighted elastic pool (0 extra VRAM beyond `prefill_total`!):
                # MXFP8 experts carry ~1.89x more DDR5 bytes than NVFP4, so boosting MXFP8 elastic slots
                # cuts tail p95/p99 CPU layer latency while fitting strictly inside `prefill_total`.
                _, _, _, _, _, nv_one = self.mini_experts_plane_layout(1, h, inter, True)
                _, _, _, _, _, mx_one = self.mini_experts_plane_layout(1, h, inter, False)
                cand_mx = min(max(elas_slots, int(round(elas_slots * 1.77))), 32)
                mx_bytes = mx_layers * self.mini_experts_plane_layout(cand_mx, h, inter, False)[5]
                if mx_bytes + nv_layers * nv_one <= prefill_total:
                    rem = prefill_total - mx_bytes
                    cand_nv = max(1, int(rem // max(1, nv_layers * nv_one)))
                    while (
                        cand_nv > 1
                        and mx_bytes + nv_layers * self.mini_experts_plane_layout(cand_nv, h, inter, True)[5]
                        > prefill_total
                    ):
                        cand_nv -= 1
                    # Also pack any leftover bytes into extra MXFP8 slots if room remains
                    nv_bytes = nv_layers * self.mini_experts_plane_layout(cand_nv, h, inter, True)[5]
                    while (
                        cand_mx < 32
                        and nv_bytes + mx_layers * self.mini_experts_plane_layout(cand_mx + 1, h, inter, False)[5]
                        <= prefill_total
                    ):
                        cand_mx += 1
                    nv_slots, mx_slots = cand_nv, cand_mx
            for l in range(cfg.num_layers):
                f_code = cfg.format_for_layer(l)
                if f_code not in (EXPERT_FMT_ROW_NVFP4, EXPERT_FMT_ROW_MXFP8):
                    continue
                is_nv = f_code == EXPERT_FMT_ROW_NVFP4
                l_slots = nv_slots if is_nv else mx_slots
                _, _, _, _, _, e_stride = self.mini_experts_plane_layout(l_slots, h, inter, is_nv)
                layer_elas_offs.append((l, total_elastic_bytes, is_nv, l_slots))
                total_elastic_bytes += e_stride

        arena_bytes = max(prefill_total, total_elastic_bytes)
        if arena_bytes <= 0:
            return None

        arena = torch.zeros((arena_bytes,), dtype=torch.uint8, device=self.device)
        self.shared_arena_u8 = arena
        self.stage_ring_bytes = stage_ring_bytes
        if stage_ring_bytes > 0:
            stage_slice = arena[:stage_ring_bytes]
            for fmt_code, (n_bufs, lay) in ring_specs.items():
                is_nv = fmt_code == EXPERT_FMT_ROW_NVFP4
                s1_off, g1_off, w2_off, s2_off, g2_off, stride = lay
                exps = tuple(
                    self.view_mini_experts_from_u8(stage_slice, b * stride, tile_n, h, inter, is_nv, mini_cls)
                    for b in range(n_bufs)
                )
                self.stage_ring_experts_by_fmt[fmt_code] = exps
                self.stage_ring_layout_by_fmt[fmt_code] = (
                    stage_slice,
                    stride,
                    s1_off,
                    g1_off,
                    w2_off,
                    s2_off,
                    g2_off,
                    n_bufs,
                )
        if lm_workspace_bytes > 0 and arena_bytes > stage_ring_bytes:
            self.lm_workspace_u8 = arena[stage_ring_bytes:]
        if elas_slots > 0 and layer_elas_offs:
            _, sf32, _ = self.get_v9_sentinels()
            for l, base_off, is_nv, l_slots in layer_elas_offs:
                ew = self.view_mini_experts_from_u8(arena, base_off, l_slots, h, inter, is_nv, mini_cls)
                self.layer_elastic_weights[l] = ew
                self.layer_elastic_tensors_v9[l] = (
                    ew.w13,
                    ew.s13,
                    ew.g13 if is_nv else sf32,
                    ew.w2,
                    ew.s2,
                    ew.g2 if is_nv else sf32,
                )
        return arena

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        from ignition.preparation.disposable import storage_ranges

        out: list[tuple[int, int]] = []
        for t in (self.shared_arena_u8, self.stage_arena_u8, self.lm_arena_u8):
            if t is not None:
                out.extend(storage_ranges(t))
        return tuple(out)

    def reset_for_export(self) -> None:
        for t in (self.shared_arena_u8, self.stage_arena_u8, self.lm_arena_u8):
            if t is not None:
                t.zero_()

    def close(self) -> None:
        pass


@weight_container(("hot_weights", "hot_slot_map", "stage_weights", "stage_weights_1"))
@dataclass(frozen=True)
class HybridLayerExperts:
    """Drop-in replacement for full `PackedExperts` carrying only `S` GPU-hot slots per layer."""

    layer: int
    hot_weights: Any
    hot_slot_map: torch.Tensor
    num_total_experts: int
    hot_slots: int
    runtime: HybridMoeRuntime
    stage_weights: Any = None
    stage_weights_1: Any = None

    _is_xflare_hybrid_experts: ClassVar[bool] = True

    @property
    def plan(self):
        return getattr(self.hot_weights, "plan", None)

    @property
    def num_experts(self) -> int:
        return self.num_total_experts

    @property
    def has_csf_blocks(self) -> bool:
        return False


class PreparedHybridRoutedExperts:
    """Prepared hybrid CPU/GPU routed experts executing GPU-hot slots in-place via b12x."""

    @classmethod
    def from_hybrid_layer(
        cls,
        source: torch.Tensor,
        experts: HybridLayerExperts,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
    ) -> PreparedHybridRoutedExperts:
        return cls(
            source,
            experts,
            ids,
            weights,
            output,
            session=session,
            name=name,
            workspace=workspace,
            router_plan=None,  # ids/weights are remapped to hot slots before b12x executes
            a4_prefill=a4_prefill,
            routing=routing,
            router=router,
            route_output=route_output,
            activation_mode=activation_mode,
            a_scales=a_scales,
            reserve_sms=reserve_sms,
        )

    def __init__(
        self,
        source: torch.Tensor,
        layer_experts: HybridLayerExperts,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
    ) -> None:
        self.layer = layer_experts.layer
        self.hot_slot_map = layer_experts.hot_slot_map
        self.hot_slots = layer_experts.hot_slots
        self.num_total_experts = layer_experts.num_total_experts
        self.runtime = layer_experts.runtime
        self.mailbox_view = layer_experts.runtime.mailbox.device_view
        self.dev_seq_state = layer_experts.runtime.dev_seq_state
        self.host_mode = layer_experts.runtime.config.host_mode
        self.expert_format = layer_experts.runtime.config.format_for_layer(self.layer)
        self.hot_tensors = layer_experts.runtime.layer_hot_tensors.get(self.layer)
        self.hot_tensors_v9 = layer_experts.runtime.layer_hot_tensors_v9.get(self.layer)
        self.elastic_weights = layer_experts.runtime.layer_elastic_weights.get(self.layer)
        self.elastic_tensors_v9 = layer_experts.runtime.layer_elastic_tensors_v9.get(self.layer)
        self.elastic_slots = (
            int(self.elastic_weights.w1_fp4.shape[0])
            if (self.elastic_weights is not None and hasattr(self.elastic_weights, "w1_fp4"))
            else 0
        )
        self.tile_2d = layer_experts.runtime.layer_tile_2d.get(self.layer)
        self.tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        self.reduces_into_shared = False
        self.scale_plan = None
        self._is_noop = False
        if getattr(layer_experts.runtime, "skip_prepare", False):
            self._is_noop = True
            self.hot = None
            self.elastic_hot = None
            self.stage_moe = None
            self.stage_moe_pair = None
            self.plan = None
            return

        max_chunk = int(self.runtime.config.max_moe_chunk_tokens)
        stage_end = self.runtime.config.resolved_stage_layer_end()
        if (
            self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and not self.runtime.suppress_stage
            and self.tokens > max_chunk
        ):
            # Keep every b12x MoE workspace <= 0.72 GiB (<= max_moe_chunk_tokens/sub-call) while still
            # streaming each PCIe DMA tile ONLY ONCE across all T tokens!
            split = 1
            for cand in (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32):
                if self.tokens % cand == 0 and (self.tokens // cand) <= max_chunk:
                    split = cand
                    break
            self.moe_split = split
        else:
            self.moe_split = 1
        self.moe_chunk_tokens = self.tokens // self.moe_split
        ex_src = source[: self.moe_chunk_tokens]
        ex_out = output[: self.moe_chunk_tokens]
        ex_ids, ex_weights = self.runtime.get_example_routes(self.moe_chunk_tokens, self.top_k)

        # P6.3 Single-Pass Pre-Quantized MXFP8 (`22x -> 1x`): for Stage-DMA prefill (`T >= stage_min_tokens`),
        # prepare `hot` and `stage_moe_pair` with `input_format="mxfp8"` so BF16 activations are quantized
        # ONCE per layer (0.75 ms overlapped behind Tile 0 DMA) instead of 22x across hot + 21 cold tiles!
        self.use_prequant_stage = (
            not self.runtime.suppress_stage
            and self.layer < stage_end
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.stage_experts_pair is not None
            and self.runtime.stage_tensors_pair is not None
            and self.tokens >= self.runtime.config.stage_min_tokens
            and a_scales is None
            and source.dtype == torch.bfloat16
            and int(source.shape[1]) % 32 == 0
        )
        if self.use_prequant_stage:
            ex_moe_src, ex_moe_scales = self.runtime.get_example_mxfp8(
                self.moe_chunk_tokens, int(source.shape[1])
            )
        else:
            ex_moe_src, ex_moe_scales = ex_src, a_scales

        # Wrap ONE unmodified b12x PreparedRoutedExperts bound directly to this layer's S hot slots!
        self.hot = PreparedRoutedExperts(
            ex_moe_src,
            layer_experts.hot_weights,
            ex_ids,
            ex_weights,
            ex_out,
            session=session,
            name=name,
            workspace=workspace,
            router_plan=None,
            a4_prefill=a4_prefill,
            activation_mode=activation_mode,
            a_scales=ex_moe_scales,
            reserve_sms=reserve_sms,
        )
        self.plan = self.hot.plan
        self.elastic_hot: PreparedRoutedExperts | None = None
        if (
            self.host_mode == "mailbox"
            and self.tokens <= MAX_SINGLE_SHOT_TOKENS
            and self.elastic_weights is not None
            and self.elastic_slots > 0
        ):
            self.elastic_hot = PreparedRoutedExperts(
                ex_moe_src,
                self.elastic_weights,
                ex_ids,
                ex_weights,
                torch.empty_like(ex_out),
                session=session,
                name=f"{name}.elastic",
                workspace=workspace,
                router_plan=None,
                a4_prefill=a4_prefill,
                activation_mode=activation_mode,
                a_scales=ex_moe_scales,
                reserve_sms=reserve_sms,
            )

        # Phase 3 / 3.6: For large prefill (T >= stage_min_tokens), bind shared S_stage=16 b12x runner(s)!
        self.stage_moe: PreparedRoutedExperts | None = None
        self.stage_moe_pair: tuple[PreparedRoutedExperts, PreparedRoutedExperts] | None = None
        self.stage_slab_view: torch.Tensor | None = None
        self.stage_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.stage_tensors_pair: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.tile_eids: list[torch.Tensor] = []
        self.tile_maps: list[torch.Tensor] = []
        self.next_layer_tile0: torch.Tensor | None = None
        self.next_layer_flag: int = 0
        if (
            not self.runtime.suppress_stage
            and self.layer < stage_end
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.stage_experts_pair is not None
            and self.runtime.stage_tensors_pair is not None
            and self.tokens >= self.runtime.config.stage_min_tokens
        ):
            stage_key = (
                id(session),
                self.moe_chunk_tokens,
                self.top_k,
                self.use_prequant_stage,
                bool(a4_prefill),
                activation_mode,
                int(reserve_sms),
            )
            cached_pair = self.runtime._shared_stage_moe_pairs.get(stage_key)
            if cached_pair is None:
                m0 = PreparedRoutedExperts(
                    ex_moe_src, self.runtime.stage_experts_pair[0], ex_ids, ex_weights, ex_out,
                    session=session, name=f"xflare.stage0.t{self.moe_chunk_tokens}", workspace=workspace, router_plan=None,
                    a4_prefill=a4_prefill, activation_mode=activation_mode, a_scales=ex_moe_scales, reserve_sms=reserve_sms,
                )
                m1 = PreparedRoutedExperts(
                    ex_moe_src, self.runtime.stage_experts_pair[1], ex_ids, ex_weights, ex_out,
                    session=session, name=f"xflare.stage1.t{self.moe_chunk_tokens}", workspace=workspace, router_plan=None,
                    a4_prefill=a4_prefill, activation_mode=activation_mode, a_scales=ex_moe_scales, reserve_sms=reserve_sms,
                )
                cached_pair = (m0, m1)
                self.runtime._shared_stage_moe_pairs[stage_key] = cached_pair
            self.stage_moe_pair = cached_pair
            self.stage_tensors_pair = self.runtime.stage_tensors_pair
            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]
            # Cross-layer L+1 Tile 0 (and final stage layer -> first routed layer wrap-around) lookahead -> 99.9%+ hit rate!
            first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
            if (self.layer + 1) < stage_end and (self.layer + 1) in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[self.layer + 1]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 2
            elif (self.layer + 1) == stage_end and first_routed in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[first_routed]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 3
        elif (
            not self.runtime.suppress_stage
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.stage_experts is not None
            and self.runtime.stage_slab is not None
            and self.tokens >= self.runtime.config.stage_min_tokens
        ):
            # Reuse `output` and shared `(ex_ids, ex_weights)` — `functional()` only reads layout metadata!
            self.stage_moe = PreparedRoutedExperts(
                source,
                self.runtime.stage_experts,
                ex_ids,
                ex_weights,
                output,
                session=session,
                name=f"{name}.stage",
                workspace=workspace,
                router_plan=None,
                a4_prefill=a4_prefill,
                activation_mode=activation_mode,
                a_scales=a_scales,
                reserve_sms=reserve_sms,
            )
            self.stage_slab_view = self.runtime.stage_slab.device_view
            self.stage_tensors = self.runtime.stage_tensors
            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]

    @property
    def binding(self):
        return None if self.hot is None else getattr(self.hot, "binding", None)

    @property
    def accepts_prequant_mxfp8(self) -> bool:
        if self.hot is None:
            return False
        ok = bool(getattr(self.hot, "accepts_prequant_mxfp8", False))
        if self.stage_moe_pair is not None:
            ok = ok and bool(getattr(self.stage_moe_pair[0], "accepts_prequant_mxfp8", False))
            ok = ok and bool(getattr(self.stage_moe_pair[1], "accepts_prequant_mxfp8", False))
        if self.stage_moe is not None:
            ok = ok and bool(getattr(self.stage_moe, "accepts_prequant_mxfp8", False))
        return ok

    def functional(self, *, session: PreparationSession):
        if self._is_noop:
            return self
        self.hot.functional(session=session)
        if self.elastic_hot is not None:
            self.elastic_hot.functional(session=session)
        if self.stage_moe_pair is not None:
            m0, m1 = self.stage_moe_pair
            if not getattr(m0, "_xflare_functionalized", False):
                m0.functional(session=session)
                m0._xflare_functionalized = True
            if not getattr(m1, "_xflare_functionalized", False):
                m1.functional(session=session)
                m1._xflare_functionalized = True
        if self.stage_moe is not None:
            self.stage_moe.functional(session=session)
        self.runtime.release_examples()
        return self

    supports_shared_overlap: ClassVar[bool] = True

    def __call__(
        self,
        source: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        out_buf: torch.Tensor | None = None,
        out_chunks: list[torch.Tensor] | None = None,
        accumulate_into_chunks: bool = False,
        shared_scratch_buf: torch.Tensor | None = None,
        stage_tmp_buf: torch.Tensor | None = None,
        shared_fn: Any = None,
        elastic_invalidated: bool = False,
    ) -> torch.Tensor:
        del router_logits, selected_logits, image_mask, num_valid_tokens
        if shared_fn is not None and out_chunks is not None and len(out_chunks) == self.moe_split:
            # Chunked accumulation has no shared-expert fusion point; the shared
            # output would be dropped silently, so refuse the combination.
            raise ValueError("shared experts cannot be fused with chunked outputs yet")
        if self.host_mode == "mailbox" and self.tokens <= MAX_SINGLE_SHOT_TOKENS:
            # Concurrent GPU-hot (+ optional read-only Elastic hot) + CPU-miss execution (T <= 256):
            # 1. Dispatch partitions hot vs miss, sends misses + BF16 activations to Node-0 mailbox, rings doorbell.
            local_ids = torch.empty_like(ids, dtype=torch.int32)
            local_weights = torch.empty_like(weights, dtype=torch.float32)
            if (
                self.elastic_hot is not None
                and self.elastic_tensors_v9 is not None
                and self.hot_tensors_v9 is not None
            ):
                hw1, hs1, hg1, hw2, hs2, hg2 = self.hot_tensors_v9
                ew1, es1, eg1, ew2, es2, eg2 = self.elastic_tensors_v9
                if self.tile_2d is not None:
                    te2d, tm2d = self.tile_2d
                else:
                    _, _, si32 = self.runtime.get_v9_sentinels()
                    te2d = tm2d = si32
                base_ids = local_ids
                base_w = local_weights
                elas_ids = torch.empty_like(ids, dtype=torch.int32)
                elas_w = torch.empty_like(weights, dtype=torch.float32)
                torch.ops.xflare.hybrid_moe_dispatch_v9_elastic_split(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    ew1,
                    es1,
                    eg1,
                    ew2,
                    es2,
                    eg2,
                    te2d,
                    tm2d,
                    base_ids,
                    base_w,
                    elas_ids,
                    elas_w,
                    self.layer,
                    self.hot_slots,
                    self.elastic_slots,
                    self.expert_format,
                )
                # 2. Execute base GPU-hot (main stream) + elastic GPU-hot (concurrent aux stream)
                #    + 8-NUMA CPU misses IN PARALLEL (zero PyTorch mask/where/add overhead)!
                concurrent_elas = (
                    os.environ.get("XFLARE_CONCURRENT_ELASTIC", "1") != "0"
                    and getattr(self.elastic_hot, "output", None) is None
                    and not getattr(self.elastic_hot, "prequantized_input", False)
                    and not getattr(self.elastic_hot, "integrated_routing", False)
                    and a_scales is None
                )
                if concurrent_elas:
                    e_shape, e_stride, e_dtype = self.elastic_hot.output_layout
                    out_e = torch.empty_strided(e_shape, e_stride, dtype=e_dtype, device=source.device)
                    scratch_e = torch.empty(self.elastic_hot.workspace_nbytes, dtype=torch.uint8, device=source.device)
                    storage_e = [
                        torch.empty_strided(s_sh, s_st, dtype=s_dt, device=source.device)
                        for s_sh, s_st, s_dt in self.elastic_hot.scale_layouts
                    ]
                    scale_in_e = list(self.elastic_hot.scale_inputs)
                    a4_flag = bool(self.elastic_hot.precision.get("a4_prefill", False))
                    torch.ops.xflare.start_elastic_moe(
                        source,
                        elas_w,
                        elas_ids,
                        out_e,
                        scratch_e,
                        scale_in_e,
                        storage_e,
                        int(self.elastic_hot.plan.handle),
                        a4_flag,
                        prequant_a_values,
                        prequant_a_scales,
                    )
                    out = self.hot(
                        source,
                        base_ids,
                        base_w,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                        a_scales=a_scales,
                    )
                    torch.ops.xflare.join_elastic_moe(
                        source,
                        elas_w,
                        elas_ids,
                        out_e,
                        scratch_e,
                        scale_in_e,
                        storage_e,
                        prequant_a_values,
                        prequant_a_scales,
                    )
                else:
                    out = self.hot(
                        source,
                        base_ids,
                        base_w,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                        a_scales=a_scales,
                    )
                    out_e = self.elastic_hot(
                        source,
                        elas_ids,
                        elas_w,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                        a_scales=a_scales,
                    )
                shared_out = shared_fn() if shared_fn is not None else None
                # 3. Wait for CPU completion + fuse `out += out_e + cpu_out` in ONE single kernel!
                timeout_ns = DECODE_TIMEOUT_NS if self.tokens <= 32 else PREFILL_TIMEOUT_NS
                torch.ops.xflare.hybrid_moe_combine_elastic(
                    self.mailbox_view,
                    self.dev_seq_state,
                    out,
                    out_e,
                    timeout_ns,
                )
                return out + shared_out if shared_out is not None else out
            route_count = self.tokens * self.top_k
            if self.hot_tensors_v9 is not None and route_count > 1536:
                hw1, hs1, hg1, hw2, hs2, hg2 = self.hot_tensors_v9
                if self.tile_2d is not None:
                    te2d, tm2d = self.tile_2d
                else:
                    _, _, si32 = self.runtime.get_v9_sentinels()
                    te2d = tm2d = si32
                torch.ops.xflare.hybrid_moe_dispatch_v9(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    te2d,
                    tm2d,
                    local_ids,
                    local_weights,
                    self.layer,
                    self.hot_slots,
                    self.expert_format,
                )
            elif self.hot_tensors is not None:
                hw1, hs1, hw2, hs2 = self.hot_tensors
                if self.tile_2d is not None:
                    te2d, tm2d = self.tile_2d
                    torch.ops.xflare.hybrid_moe_dispatch_v5(
                        self.mailbox_view,
                        self.dev_seq_state,
                        source,
                        ids.to(torch.int32),
                        weights.to(torch.float32),
                        self.hot_slot_map,
                        hw1,
                        hs1,
                        hw2,
                        hs2,
                        te2d,
                        tm2d,
                        local_ids,
                        local_weights,
                        self.layer,
                        self.hot_slots,
                    )
                else:
                    torch.ops.xflare.hybrid_moe_dispatch_v4(
                        self.mailbox_view,
                        self.dev_seq_state,
                        source,
                        ids.to(torch.int32),
                        weights.to(torch.float32),
                        self.hot_slot_map,
                        hw1,
                        hs1,
                        hw2,
                        hs2,
                        local_ids,
                        local_weights,
                        self.layer,
                        self.hot_slots,
                    )
            else:
                torch.ops.xflare.hybrid_moe_dispatch(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    local_ids,
                    local_weights,
                    self.layer,
                )
            # 2. Execute GPU-hot experts in-place via b12x WHILE 8-NUMA CPU computes misses in parallel!
            out = self.hot(
                source,
                local_ids,
                local_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
                a_scales=a_scales,
            )
            shared_out = shared_fn() if shared_fn is not None else None
            # 3. Wait for CPU completion (with hardware %globaltimer timeout guard) & fuse out += cpu_out!
            timeout_ns = DECODE_TIMEOUT_NS if self.tokens <= 32 else PREFILL_TIMEOUT_NS
            torch.ops.xflare.hybrid_moe_combine(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                timeout_ns,
            )
            return out + shared_out if shared_out is not None else out

        # Phase 3.6 ABI v6 + v2.3 ABI v7: Direct Hardware Copy Engine double-buffered DMA overlapped
        # 100% with b12x stage_moe + bit-exact `hybrid_sparse_add` + optional Cooperative Prefill CPU-Share!
        if self.stage_moe_pair is not None and self.stage_tensors_pair is not None:
            first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
            if (
                self.layer == first_routed
                and not elastic_invalidated
                and self.elastic_slots > 0
                and self.host_mode == "mailbox"
            ):
                torch.ops.xflare.hybrid_elastic_invalidate_sync(
                    self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
                )
            s0_w1, s0_s1, s0_w2, s0_s2 = self.stage_tensors_pair[0]
            s1_w1, s1_s1, s1_w2, s1_s2 = self.stage_tensors_pair[1]
            ids_i32 = ids.to(torch.int32)
            w_f32 = weights.to(torch.float32)
            num_tiles = len(self.tile_eids)
            direct_ok = (
                getattr(self.hot, "output", True) is None
                and not getattr(self.hot, "integrated_routing", False)
                and not getattr(self.hot, "grouped_output", False)
                and a_scales is None
                and getattr(self.stage_moe_pair[0], "output", True) is None
                and getattr(self.stage_moe_pair[1], "output", True) is None
            )
            out_dtype = (
                out_chunks[0].dtype
                if (out_chunks is not None and len(out_chunks) > 0)
                else (out_buf.dtype if out_buf is not None else torch.bfloat16)
            )
            max_ws = (
                max(
                    self.hot.workspace_nbytes,
                    self.stage_moe_pair[0].workspace_nbytes,
                    self.stage_moe_pair[1].workspace_nbytes,
                )
                if direct_ok
                else 0
            )
            owned_scratch = False
            if direct_ok:
                if shared_scratch_buf is not None and shared_scratch_buf.nbytes >= max_ws:
                    shared_scratch = shared_scratch_buf
                else:
                    shared_scratch = torch.empty(max_ws, dtype=torch.uint8, device=source.device)
                    owned_scratch = True
            else:
                shared_scratch = None
            owned_tmp = False
            if direct_ok and shared_scratch is not None:
                if stage_tmp_buf is not None and stage_tmp_buf.shape == (self.moe_chunk_tokens, source.shape[1]):
                    stage_out_tmp = stage_tmp_buf
                else:
                    stage_out_tmp = torch.empty(
                        (self.moe_chunk_tokens, source.shape[1]), dtype=out_dtype, device=source.device
                    )
                    owned_tmp = True
            else:
                stage_out_tmp = None

            use_chunks = self.moe_split > 1 and out_chunks is not None and len(out_chunks) == self.moe_split
            use_cpushare_mxfp8 = (
                bool(getattr(self.runtime.config, "cpushare_prefill", False))
                and self.moe_split >= 2
                and self.moe_split <= 4
                and use_chunks
                and stage_out_tmp is not None
                and num_tiles >= 4
                and self.tokens == self.moe_split * self.moe_chunk_tokens
                and self.tokens <= 65536
                and prequant_a_values is not None
                and prequant_a_scales is not None
            )
            use_cpushare_bf16 = (
                not use_cpushare_mxfp8
                and bool(getattr(self.runtime.config, "cpushare_prefill", False))
                and self.moe_split >= 2
                and self.moe_split <= 4
                and use_chunks
                and stage_out_tmp is not None
                and num_tiles >= 4
                and self.tokens == self.moe_split * self.moe_chunk_tokens
                and self.tokens <= 65536
                and source.dtype == torch.bfloat16
            )
            use_cpushare = use_cpushare_mxfp8 or use_cpushare_bf16
            num_gpu_tiles = (num_tiles - 2) if use_cpushare else num_tiles

            if use_cpushare_mxfp8:
                # Round 4 Zero-VRAM Compact Zipf MXFP8 CPU-Share:
                # Packs ONLY touched rows (~0.49% = ~1,850 rows -> ~9.8 MB = 0.17 ms D2H!) into `stage_out_tmp`,
                # drains tiny D2H before GPU Hot MoE touches `stage_out_tmp`, and computes all ~1,935 routes on
                # 64 EPYC cores inside the 28 ms zero-DMA Hot-MoE window (0 PCIe H2D interference, -990 ms on 256K!).
                torch.ops.xflare.hybrid_cpushare_start_mxfp8(
                    self.mailbox_view,
                    self.dev_seq_state,
                    prequant_a_values.contiguous(),
                    prequant_a_scales.contiguous(),
                    ids_i32.contiguous(),
                    w_f32.contiguous(),
                    stage_out_tmp,
                    self.tile_eids[num_gpu_tiles],
                    self.tile_eids[num_gpu_tiles + 1],
                    self.layer,
                    PREFILL_TIMEOUT_NS,
                )
            elif use_cpushare_bf16:
                torch.ops.xflare.hybrid_cpushare_start(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source.contiguous(),
                    ids_i32.contiguous(),
                    w_f32.contiguous(),
                    stage_out_tmp,
                    self.tile_eids[num_gpu_tiles],
                    self.tile_eids[num_gpu_tiles + 1],
                    self.layer,
                    PREFILL_TIMEOUT_NS,
                )

            if num_gpu_tiles > 0:
                if num_gpu_tiles > 1:
                    nxt0, hn0 = self.tile_eids[1], 1
                elif self.next_layer_tile0 is not None:
                    nxt0, hn0 = self.next_layer_tile0, self.next_layer_flag
                else:
                    nxt0, hn0 = self.tile_eids[0], 0
                torch.ops.xflare.hybrid_stage_dma_request(
                    self.mailbox_view, self.dev_seq_state,
                    self.tile_eids[0], nxt0,
                    s0_w1, s0_s1, s0_w2, s0_s2, s1_w1, s1_s1, s1_w2, s1_s2,
                    hn0, self.layer, 0,
                )
            use_mxfp8 = (
                bool(getattr(self.hot, "prequantized_input", False))
                and bool(getattr(self.stage_moe_pair[0], "prequantized_input", False))
                and bool(getattr(self.stage_moe_pair[1], "prequantized_input", False))
            )
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
            external_mxfp8 = (
                use_mxfp8 and prequant_a_values is not None and prequant_a_scales is not None
            )
            if use_mxfp8:
                if external_mxfp8:
                    a_fp8, a_sc = prequant_a_values, prequant_a_scales
                else:
                    need_fp8 = int(source.shape[0]) * int(source.shape[1])
                    need_sc = int(source.shape[0]) * (int(source.shape[1]) // 32)
                    ws_off = (max_ws + 255) & ~255
                    sc_off = (ws_off + need_fp8 + 255) & ~255
                    if shared_scratch is not None and shared_scratch.nbytes >= sc_off + need_sc:
                        # Zero-extra-VRAM aliasing in idle tail of `moe_shared_scratch` (saves 645 MiB at 128K!)
                        a_fp8 = shared_scratch[ws_off : ws_off + need_fp8].view(torch.float8_e4m3fn).view(source.shape)
                        a_sc = shared_scratch[sc_off : sc_off + need_sc].view((source.shape[0], source.shape[1] // 32))
                    else:
                        a_fp8 = torch.empty(source.shape, dtype=torch.float8_e4m3fn, device=source.device)
                        a_sc = torch.empty(
                            (source.shape[0], source.shape[1] // 32), dtype=torch.uint8, device=source.device
                        )
                    torch.ops.xflare.hybrid_quantize_bf16_to_mxfp8(source, a_fp8, a_sc)
            else:
                a_fp8 = a_sc = None

            if self.moe_split == 1:
                target_out = out_chunks[0] if (out_chunks is not None and len(out_chunks) == 1) else out_buf
                if direct_ok and shared_scratch is not None:
                    from b12x.moe.fused_moe import prepared_moe_mxfp8_out, prepared_moe_out

                    out = target_out if target_out is not None else torch.empty(source.shape, dtype=out_dtype, device=source.device)
                    hot_dst = stage_out_tmp if (accumulate_into_chunks and target_out is not None and stage_out_tmp is not None) else out
                    hot_storage = [
                        torch.empty_strided(s, st, dtype=dt, device=source.device)
                        for s, st, dt in self.hot.scale_layouts
                    ]
                    if use_mxfp8:
                        prepared_moe_mxfp8_out(
                            a_fp8, a_sc, local_weights, local_ids, hot_dst,
                            shared_scratch[: self.hot.workspace_nbytes],
                            self.hot.scale_inputs, hot_storage, self.hot.plan.handle,
                            True, None, None, None, None, None, False, self.hot.precision.get("a4_prefill"),
                        )
                    else:
                        prepared_moe_out(
                            source, local_weights, local_ids, hot_dst,
                            shared_scratch[: self.hot.workspace_nbytes],
                            self.hot.scale_inputs, hot_storage, self.hot.plan.handle,
                            True, None, None, None, None, None, False, self.hot.precision.get("a4_prefill"),
                        )
                    if hot_dst is not out:
                        torch.ops.xflare.hybrid_sparse_add(out, hot_dst, local_ids)
                    del hot_storage
                else:
                    out = self.hot(
                        a_fp8 if use_mxfp8 else source, local_ids, local_weights,
                        prequant_a_values=None if use_mxfp8 else prequant_a_values,
                        prequant_a_scales=None if use_mxfp8 else prequant_a_scales,
                        a_scales=a_sc if use_mxfp8 else a_scales,
                    )
                    if target_out is not None:
                        if accumulate_into_chunks:
                            target_out.add_(out)
                        else:
                            target_out.copy_(out)
                        out = target_out
            else:
                H = self.moe_chunk_tokens
                use_chunks = out_chunks is not None and len(out_chunks) == self.moe_split
                out = None if use_chunks else (out_buf if out_buf is not None else torch.empty(source.shape, dtype=out_dtype, device=source.device))
                if direct_ok and shared_scratch is not None:
                    from b12x.moe.fused_moe import prepared_moe_mxfp8_out, prepared_moe_out

                    hot_storage = [
                        torch.empty_strided(s, st, dtype=dt, device=source.device)
                        for s, st, dt in self.hot.scale_layouts
                    ]
                    hot_a4 = self.hot.precision.get("a4_prefill")
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        dst_p = out_chunks[p] if use_chunks else out[p0:p1]
                        hot_dst_p = stage_out_tmp if (accumulate_into_chunks and stage_out_tmp is not None) else dst_p
                        if use_mxfp8:
                            prepared_moe_mxfp8_out(
                                a_fp8[p0:p1], a_sc[p0:p1], local_weights[p0:p1], local_ids[p0:p1], hot_dst_p,
                                shared_scratch[: self.hot.workspace_nbytes],
                                self.hot.scale_inputs, hot_storage, self.hot.plan.handle,
                                True, None, None, None, None, None, False, hot_a4,
                            )
                        else:
                            prepared_moe_out(
                                source[p0:p1], local_weights[p0:p1], local_ids[p0:p1], hot_dst_p,
                                shared_scratch[: self.hot.workspace_nbytes],
                                self.hot.scale_inputs, hot_storage, self.hot.plan.handle,
                                True, None, None, None, None, None, False, hot_a4,
                            )
                        if hot_dst_p is not dst_p:
                            torch.ops.xflare.hybrid_sparse_add(dst_p, hot_dst_p, local_ids[p0:p1])
                    del hot_storage
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        ho = self.hot(
                            a_fp8[p0:p1] if use_mxfp8 else source[p0:p1],
                            local_ids[p0:p1],
                            local_weights[p0:p1],
                            a_scales=a_sc[p0:p1] if use_mxfp8 else None,
                        )
                        dst_p = out_chunks[p] if use_chunks else out[p0:p1]
                        if accumulate_into_chunks:
                            dst_p.add_(ho)
                        else:
                            dst_p.copy_(ho)
                        del ho
            del local_ids, local_weights
            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_gpu_tiles):
                buf_id = t & 1
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                if t + 1 < num_gpu_tiles:
                    if t + 2 < num_gpu_tiles:
                        nxt, hn = self.tile_eids[t + 2], 1
                    elif self.next_layer_tile0 is not None:
                        nxt, hn = self.next_layer_tile0, self.next_layer_flag
                    else:
                        nxt, hn = self.tile_eids[t + 1], 0
                    torch.ops.xflare.hybrid_stage_dma_request(
                        self.mailbox_view, self.dev_seq_state,
                        self.tile_eids[t + 1], nxt,
                        s0_w1, s0_s1, s0_w2, s0_s2, s1_w1, s1_s1, s1_w2, s1_s2,
                        hn, self.layer, (t + 1) & 1,
                    )
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                if direct_ok and shared_scratch is not None and stage_out_tmp is not None:
                    from b12x.moe.fused_moe import prepared_moe_mxfp8_out, prepared_moe_out

                    H = self.moe_chunk_tokens
                    sm = self.stage_moe_pair[buf_id]
                    st_storage = [
                        torch.empty_strided(s, st, dtype=dt, device=source.device)
                        for s, st, dt in sm.scale_layouts
                    ]
                    sm_a4 = sm.precision.get("a4_prefill")
                    sm_ws = shared_scratch[: sm.workspace_nbytes]
                    if self.moe_split == 1:
                        if use_mxfp8:
                            prepared_moe_mxfp8_out(
                                a_fp8, a_sc, stage_weights, stage_ids, stage_out_tmp,
                                sm_ws, sm.scale_inputs, st_storage, sm.plan.handle,
                                True, None, None, None, None, None, False, sm_a4,
                            )
                        else:
                            prepared_moe_out(
                                source, stage_weights, stage_ids, stage_out_tmp,
                                sm_ws, sm.scale_inputs, st_storage, sm.plan.handle,
                                True, None, None, None, None, None, False, sm_a4,
                            )
                        torch.ops.xflare.hybrid_sparse_add(out, stage_out_tmp, stage_ids)
                    else:
                        for p in range(self.moe_split):
                            p0, p1 = p * H, (p + 1) * H
                            if use_mxfp8:
                                prepared_moe_mxfp8_out(
                                    a_fp8[p0:p1], a_sc[p0:p1], stage_weights[p0:p1], stage_ids[p0:p1], stage_out_tmp,
                                    sm_ws, sm.scale_inputs, st_storage, sm.plan.handle,
                                    True, None, None, None, None, None, False, sm_a4,
                                )
                            else:
                                prepared_moe_out(
                                    source[p0:p1], stage_weights[p0:p1], stage_ids[p0:p1], stage_out_tmp,
                                    sm_ws, sm.scale_inputs, st_storage, sm.plan.handle,
                                    True, None, None, None, None, None, False, sm_a4,
                                )
                            if use_chunks:
                                torch.ops.xflare.hybrid_sparse_add(out_chunks[p], stage_out_tmp, stage_ids[p0:p1])
                            else:
                                torch.ops.xflare.hybrid_sparse_add(out[p0:p1], stage_out_tmp, stage_ids[p0:p1])
                    del st_storage
                elif self.moe_split == 1:
                    stage_out = self.stage_moe_pair[buf_id](
                        a_fp8 if use_mxfp8 else source, stage_ids, stage_weights,
                        prequant_a_values=prequant_a_values, prequant_a_scales=prequant_a_scales,
                        a_scales=a_sc if use_mxfp8 else a_scales,
                    )
                    torch.ops.xflare.hybrid_sparse_add(out, stage_out, stage_ids)
                    del stage_out
                else:
                    H = self.moe_chunk_tokens
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        so = self.stage_moe_pair[buf_id](
                            a_fp8[p0:p1] if use_mxfp8 else source[p0:p1],
                            stage_ids[p0:p1],
                            stage_weights[p0:p1],
                            a_scales=a_sc[p0:p1] if use_mxfp8 else None,
                        )
                        if use_chunks:
                            torch.ops.xflare.hybrid_sparse_add(out_chunks[p], so, stage_ids[p0:p1])
                        else:
                            torch.ops.xflare.hybrid_sparse_add(out[p0:p1], so, stage_ids[p0:p1])
                        del so
            if use_cpushare:
                o0 = out_chunks[0]
                o1 = out_chunks[1] if len(out_chunks) > 1 else o0
                o2 = out_chunks[2] if len(out_chunks) > 2 else o0
                o3 = out_chunks[3] if len(out_chunks) > 3 else o0
                for bi in range(self.moe_split):
                    torch.ops.xflare.hybrid_cpushare_collect_batch(
                        self.mailbox_view,
                        self.dev_seq_state,
                        o0,
                        o1,
                        o2,
                        o3,
                        stage_out_tmp,
                        bi,
                        self.moe_chunk_tokens,
                        self.layer,
                        PREFILL_TIMEOUT_NS,
                    )
            if use_mxfp8 and not external_mxfp8:
                del a_fp8, a_sc
            if owned_scratch:
                del shared_scratch
            if owned_tmp:
                del stage_out_tmp
            if not use_chunks and shared_fn is not None:
                out = out + shared_fn()
            return out_chunks[0] if use_chunks else out

        # Phase 3 legacy fallback: SM copy kernel from Mapped-Host staging slab
        if self.stage_moe is not None and self.stage_tensors is not None and self.stage_slab_view is not None:
            ids_i32 = ids.to(torch.int32)
            w_f32 = weights.to(torch.float32)
            num_tiles = len(self.tile_eids)
            if num_tiles > 0:
                # Start CPU repacking tile 0 into slab 0 WHILE GPU computes the S hot experts!
                torch.ops.xflare.hybrid_stage_request(
                    self.mailbox_view,
                    self.dev_seq_state,
                    self.tile_eids[0],
                    self.layer,
                    0,
                )
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
            out = self.hot(
                source,
                local_ids,
                local_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
                a_scales=a_scales,
            )
            sw1, ss1, sw2, ss2 = self.stage_tensors
            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_tiles):
                slab_id = t & 1
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                if t + 1 < num_tiles:
                    # Double-buffer overlap: CPU packs tile (t+1) into the OTHER slab while GPU copies & computes tile t!
                    torch.ops.xflare.hybrid_stage_request(
                        self.mailbox_view,
                        self.dev_seq_state,
                        self.tile_eids[t + 1],
                        self.layer,
                        (t + 1) & 1,
                    )
                torch.ops.xflare.hybrid_stage_copy_to_gpu(self.stage_slab_view, slab_id, sw1, ss1, sw2, ss2)
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                stage_out = self.stage_moe(
                    source,
                    stage_ids,
                    stage_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                    a_scales=a_scales,
                )
                out.add_(stage_out)
            if shared_fn is not None:
                out = out + shared_fn()
            return out

        # Remap global expert IDs [0..E-1] (or -1 for padded rows) to GPU-hot slot [0..S-1].
        # Misses map to slot -1 with weight 0.0 so b12x skips them cleanly.
        first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
        if (
            self.layer == first_routed
            and not elastic_invalidated
            and self.elastic_slots > 0
            and self.host_mode == "mailbox"
        ):
            torch.ops.xflare.hybrid_elastic_invalidate_sync(
                self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
            )
        if self.host_mode == "mailbox" and self.hot_tensors is not None:
            # L2-coherent `__ldcg` remap so dynamic hot-slot swaps stay 100% consistent during chunked prefill too
            ids_i32 = ids.to(torch.int32)
            w_f32 = weights.to(torch.float32)
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
        else:
            valid = ids >= 0
            safe_ids = torch.where(valid, ids, 0).to(torch.int64)
            slot = self.hot_slot_map.index_select(0, safe_ids.reshape(-1)).view_as(ids)
            hit = valid & (slot >= 0)
            local_ids = torch.where(hit, slot, -1).to(torch.int32)
            local_weights = torch.where(hit, weights, 0.0)

        out = self.hot(
            source,
            local_ids,
            local_weights,
            prequant_a_values=prequant_a_values,
            prequant_a_scales=prequant_a_scales,
            a_scales=a_scales,
        )
        if self.host_mode == "mailbox":
            # Large prefill (T > 64): single static CUDA Graph kernel loops 64-token chunks over CPU misses.
            torch.ops.xflare.hybrid_moe_chunked_cpu(
                self.mailbox_view,
                self.dev_seq_state,
                source,
                ids.to(torch.int32),
                weights.to(torch.float32),
                self.hot_slot_map,
                out,
                self.layer,
                PREFILL_TIMEOUT_NS,
            )
        if shared_fn is not None:
            out = out + shared_fn()
        return out


_HOOK_INSTALLED = False
_SITU_HOOK_INSTALLED = False

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as _tl_libdevice
from hyperflare_recipes.components.four_six_quantization import _quantize_block as _4o6_quantize_block
from hyperflare_recipes.components.situ_experts import _expand


@triton.jit
def _compact_clear_kernel(Counts, HitCount, E: tl.constexpr, BE: tl.constexpr):
    e = tl.arange(0, BE)
    tl.store(Counts + e, 0, e < E)
    tl.store(HitCount, 0)


@triton.jit
def _compact_count_kernel(Ids, Counts, R: tl.constexpr, E: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    m = offs < R
    eid = tl.load(Ids + offs, m, -1)
    hit = m & (eid >= 0) & (eid < E)
    tl.atomic_add(Counts + tl.where(hit, eid, 0), tl.where(hit, 1, 0))


@triton.jit
def _compact_prefix_tasks_kernel(
    Counts,
    Offsets,
    WriteCur,
    TaskExpert,
    TaskBegin,
    Meta,
    E: tl.constexpr,
    BM: tl.constexpr,
    BE: tl.constexpr,
    MaxCap: tl.constexpr,
    MaxTasks: tl.constexpr,
):
    e_idx = tl.arange(0, BE)
    c = tl.load(Counts + e_idx, e_idx < E, 0)
    excl = tl.cumsum(c, 0) - c
    c_safe = tl.maximum(tl.minimum(c, MaxCap - excl), 0)
    tl.store(Counts + e_idx, c_safe, e_idx < E)
    tl.store(Offsets + e_idx, excl, e_idx < E)
    tl.store(WriteCur + e_idx, 0, e_idx < E)
    tl.store(Meta + 0, tl.sum(c_safe, 0))

    t_cnt = (c_safe + BM - 1) // BM
    t_excl = tl.cumsum(t_cnt, 0) - t_cnt
    tl.store(Meta + 1, tl.sum(t_cnt, 0))

    for e in range(E):
        cnt_e = tl.load(Counts + e)
        nt_e = (cnt_e + BM - 1) // BM
        tb_base = tl.sum(tl.where(e_idx == e, t_excl, 0), 0)
        for blk in range(0, nt_e, BE):
            ti = blk + e_idx
            tm = (ti < nt_e) & ((tb_base + ti) < MaxTasks)
            tl.store(TaskExpert + tb_base + ti, e, tm)
            tl.store(TaskBegin + tb_base + ti, ti * BM, tm)


@triton.jit
def _compact_scatter_routes_kernel(
    Ids,
    Counts,
    Offsets,
    WriteCur,
    SortedRoutes,
    DenseSlot,
    R: tl.constexpr,
    E: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    m = offs < R
    eid = tl.load(Ids + offs, m, -1)
    hit = m & (eid >= 0) & (eid < E)
    pos = tl.atomic_add(WriteCur + tl.where(hit, eid, 0), tl.where(hit, 1, 0))
    cnt = tl.load(Counts + tl.where(hit, eid, 0), hit, 0)
    ok = hit & (pos < cnt)
    base = tl.load(Offsets + tl.where(ok, eid, 0), ok, 0)
    drow = base + pos
    tl.store(SortedRoutes + drow, offs, ok)
    tl.store(DenseSlot + offs, tl.where(ok, drow, -1), m)


@triton.jit
def _compact_hit_tokens_kernel(
    DenseSlot,
    HitToks,
    HitCount,
    T: tl.constexpr,
    TopK: tl.constexpr,
    B_TOK: tl.constexpr,
):
    pid = tl.program_id(0)
    toks = pid * B_TOK + tl.arange(0, B_TOK)
    m = toks < T
    any_hit = tl.zeros((B_TOK,), dtype=tl.int32)
    for k in tl.static_range(0, TopK):
        d = tl.load(DenseSlot + toks * TopK + k, m, -1)
        any_hit = any_hit | tl.where(d >= 0, 1, 0)
    hit = m & (any_hit != 0)
    n_local = tl.sum(tl.where(hit, 1, 0), 0)
    if n_local > 0:
        one = tl.where(hit, 1, 0)
        excl = tl.cumsum(one, 0) - one
        base = tl.atomic_add(HitCount, n_local)
        tl.store(HitToks + base + excl, toks, hit)


@triton.jit
def _gather_q1_compact(
    SortedRoutes,
    Meta,
    Q1,
    S1,
    O1,
    Q1_perm,
    S1_perm,
    O1_perm,
    TopK: tl.constexpr,
    FP4: tl.constexpr,
    K_q: tl.constexpr,
    K_s: tl.constexpr,
    B_q: tl.constexpr,
    B_s: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    n_hit = tl.load(Meta + 0)
    row = tl.program_id(0).to(tl.int64)
    cq = tl.arange(0, B_q)
    cs = tl.arange(0, B_s)
    mq = cq < K_q
    ms = cs < K_s
    while row < n_hit:
        tok = (tl.load(SortedRoutes + row) // TopK).to(tl.int64)
        if FP4:
            tl.store(Q1_perm + row * K_q + cq, tl.load(Q1 + tok * K_q + cq, mq, 0), mq)
            tl.store(S1_perm + row * K_s + cs, tl.load(S1 + tok * K_s + cs, ms, 0.0), ms)
        else:
            tl.store(Q1_perm + row * K_q + cq, tl.load(Q1 + tok * K_q + cq, mq, 0.0), mq)
            tl.store(S1_perm + row * K_s + cs, tl.load(S1 + tok * K_s + cs, ms, 0), ms)
        tl.store(O1_perm + row, tl.load(O1 + tok))
        row += NUM_PROGS


@triton.jit
def _gemm_contig_1d_persistent(
    A_perm,
    AS_perm,
    AO_perm,
    W,
    WS,
    WG,
    Counts,
    Offsets,
    TaskExpert,
    TaskBegin,
    Meta,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    FP4: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    total_tasks = tl.load(Meta + 1)
    n_tiles = tl.cdiv(N, BN)
    total_tiles = total_tasks * n_tiles
    tile_id = tl.program_id(0)
    while tile_id < total_tiles:
        grp_sz = GROUP_M * n_tiles
        grp_id = tile_id // grp_sz
        first_m = grp_id * GROUP_M
        gm = tl.minimum(total_tasks - first_m, GROUP_M)
        in_grp = tile_id % (gm * n_tiles)
        task = first_m + (in_grp % gm)
        n_pid = in_grp // gm

        expert = tl.load(TaskExpert + task).to(tl.int64)
        r = tl.load(TaskBegin + task) + tl.arange(0, BM)
        cnt = tl.load(Counts + expert)
        live = r < cnt
        ar = (tl.load(Offsets + expert) + r).to(tl.int64)
        n = n_pid * BN + tl.arange(0, BN)
        n_mask = n < N
        acc = tl.zeros((BM, BN), tl.float32)
        if FP4:
            for base in range(tl.cdiv(K, BK)):
                k = base * (BK // 2) + tl.arange(0, BK // 2)
                g = base * (BK // 16) + tl.arange(0, BK // 16)
                a = tl.load(A_perm + ar[:, None] * (K // 2) + k[None, :], live[:, None] & (k[None, :] < K // 2), 0)
                sa = tl.load(AS_perm + ar[:, None] * (K // 16) + g[None, :], live[:, None] & (g[None, :] < K // 16), 0.0)
                w = tl.load(W + (expert * N + n[None, :]) * (K // 2) + k[:, None], n_mask[None, :] & (k[:, None] < K // 2), 0)
                sw = tl.load(WS + (expert * N + n[:, None]) * (K // 16) + g[None, :], n_mask[:, None] & (g[None, :] < K // 16), 0.0)
                acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
            gain = (tl.load(AO_perm + ar, live, 0) * tl.load(WG + expert)) * _tl_libdevice.rcp_rn(
                1536.0 * tl.load(WG + E + expert)
            )
            acc *= gain[:, None]
        else:
            for base in range(tl.cdiv(K, BK)):
                k = base * BK + tl.arange(0, BK)
                g = base * (BK // 32) + tl.arange(0, BK // 32)
                a = tl.load(A_perm + ar[:, None] * K + k[None, :], live[:, None] & (k[None, :] < K), 0.0)
                sa = tl.load(AS_perm + ar[:, None] * (K // 32) + g[None, :], live[:, None] & (g[None, :] < K // 32), 0)
                w_nk = tl.load(W + (expert * N + n[:, None]) * K + k[None, :], n_mask[:, None] & (k[None, :] < K), 0.0)
                sw = tl.load(WS + (expert * N + n[:, None]) * (K // 32) + g[None, :], n_mask[:, None] & (g[None, :] < K // 32), 0)
                acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(w_nk), sw, "e4m3", acc)
        tl.store(Y + ar[:, None] * N + n[None, :], acc, live[:, None] & n_mask[None, :])
        tile_id += NUM_SMS


@triton.jit
def _act_quant_fast_tiled(
    Pair,
    Weights,
    SortedRoutes,
    Meta,
    Q,
    S,
    Outer,
    I: tl.constexpr,
    FP4: tl.constexpr,
    SILU: tl.constexpr,
    B_BLK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    n_hit = tl.load(Meta + 0)
    row = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, B_BLK)
    half_ar = tl.arange(0, B_BLK // 2)
    s16_ar = tl.arange(0, B_BLK // 16)
    s32_ar = tl.arange(0, B_BLK // 32)
    while row < n_hit:
        route = tl.load(SortedRoutes + row).to(tl.int64)
        w_r = tl.load(Weights + route)
        if FP4:
            amax = tl.full((), 0.0, tl.float32)
            for c0 in tl.static_range(0, I, B_BLK):
                c = c0 + cols0
                cm = c < I
                gate = tl.load(Pair + row * (2 * I) + 2 * c, cm, 0.0).to(tl.float32)
                up = tl.load(Pair + row * (2 * I) + 2 * c + 1, cm, 0.0).to(tl.float32)
                sig = tl.inline_asm_elementwise(
                    "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
                    "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
                    "=f,f",
                    [gate],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                if SILU:
                    v_bf = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                else:
                    gate = 4.0 * tl.inline_asm_elementwise(
                        "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(gate, 4.0)], dtype=tl.float32, is_pure=True, pack=1
                    )
                    up = 25.0 * tl.inline_asm_elementwise(
                        "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(up, 25.0)], dtype=tl.float32, is_pure=True, pack=1
                    )
                    v_bf = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                amax = tl.maximum(amax, tl.max(tl.abs(v_bf), 0))
            encode = tl.minimum(tl.div_rn(1536.0, amax), 3.4028234663852886e38)
            inv_enc = tl.div_rn(1.0, encode)
            outer = amax * (1.0 / 1536.0)
            tl.store(Outer + row, amax)
            for c0 in tl.static_range(0, I, B_BLK):
                c = c0 + cols0
                cm = c < I
                gate = tl.load(Pair + row * (2 * I) + 2 * c, cm, 0.0).to(tl.float32)
                up = tl.load(Pair + row * (2 * I) + 2 * c + 1, cm, 0.0).to(tl.float32)
                sig = tl.inline_asm_elementwise(
                    "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
                    "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
                    "=f,f",
                    [gate],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                if SILU:
                    x = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                else:
                    gate = 4.0 * tl.inline_asm_elementwise(
                        "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(gate, 4.0)], dtype=tl.float32, is_pure=True, pack=1
                    )
                    up = 25.0 * tl.inline_asm_elementwise(
                        "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(up, 25.0)], dtype=tl.float32, is_pure=True, pack=1
                    )
                    x = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                q, s = _4o6_quantize_block(x, encode, inv_enc, outer, B_BLK)
                tl.store(Q + row * (I // 2) + (c0 // 2) + half_ar, q, (c0 // 2) + half_ar < I // 2)
                tl.store(S + row * (I // 16) + (c0 // 16) + s16_ar, s, (c0 // 16) + s16_ar < I // 16)
        else:
            tl.store(Outer + row, 1.0)
            for c0 in tl.static_range(0, I, B_BLK):
                c = c0 + cols0
                cm = c < I
                gate = tl.load(Pair + row * (2 * I) + 2 * c, cm, 0.0).to(tl.float32)
                up = tl.load(Pair + row * (2 * I) + 2 * c + 1, cm, 0.0).to(tl.float32)
                sig = tl.inline_asm_elementwise(
                    "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
                    "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
                    "=f,f",
                    [gate],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                if SILU:
                    x = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                else:
                    gate = 4.0 * tl.inline_asm_elementwise(
                        "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(gate, 4.0)], dtype=tl.float32, is_pure=True, pack=1
                    )
                    up = 25.0 * tl.inline_asm_elementwise(
                        "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(up, 25.0)], dtype=tl.float32, is_pure=True, pack=1
                    )
                    x = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                xr = tl.reshape(x, (B_BLK // 32, 32))
                raw = tl.max(tl.abs(xr), 1) * (1.0 / 448.0)
                minimum = tl.full((), 2.0**-127, tl.float32)
                exponent = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
                exponent = tl.where(raw <= minimum, 0, tl.minimum(exponent, 254))
                scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), minimum)
                inverse = tl.where(exponent == 0, 2.0**127, _tl_libdevice.rcp_rn(scale))
                q = tl.minimum(tl.maximum(xr * inverse[:, None], -448.0), 448.0).to(tl.float8e4nv)
                tl.store(Q + row * I + c, tl.reshape(q, (B_BLK,)), cm)
                tl.store(S + row * (I // 32) + (c0 // 32) + s32_ar, exponent, (c0 // 32) + s32_ar < I // 32)
        row += NUM_PROGS


@triton.jit
def _reduce_hit_tokens_persistent(
    Out_bf16,
    DenseSlot,
    HitToks,
    HitCount,
    Acc_f32,
    TopK: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    n_tok = tl.load(HitCount)
    col_blk = tl.program_id(1)
    cols = col_blk * BH + tl.arange(0, BH)
    mask_c = cols < H
    idx = tl.program_id(0)
    while idx < n_tok:
        tok = tl.load(HitToks + idx).to(tl.int64)
        base_r = tok * TopK
        acc = tl.zeros((BH,), dtype=tl.float32)
        for k in tl.static_range(0, TopK):
            drow = tl.load(DenseSlot + base_r + k)
            if drow >= 0:
                acc += tl.load(Out_bf16 + drow.to(tl.int64) * H + cols, mask_c, 0.0).to(tl.float32)
        prev = tl.load(Acc_f32 + tok * H + cols, mask_c, 0.0)
        tl.store(Acc_f32 + tok * H + cols, prev + acc, mask_c)
        idx += NUM_PROGS


@triton.jit
def _gemm_dual_pool(
    A,
    AS,
    AO,
    W0,
    WS0,
    WG0,
    W1,
    WS1,
    WG1,
    Rows,
    Counts,
    TaskExpert,
    TaskBegin,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    TopK: tl.constexpr,
    Capacity: tl.constexpr,
    FIRST: tl.constexpr,
    FP4: tl.constexpr,
    E0: tl.constexpr,
    E1: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    task = tl.program_id(0)
    expert = tl.load(TaskExpert + task).to(tl.int64)
    if expert >= 0:
        r = tl.load(TaskBegin + task) + tl.arange(0, BM)
        live = r < tl.load(Counts + expert)
        route = tl.load(Rows + expert * Capacity + r, live, 0).to(tl.int64)
        ar = route // TopK if FIRST else route
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        is_elas = expert >= E0
        eloc = tl.where(is_elas, expert - E0, expert)
        W = tl.where(is_elas, W1, W0)
        WS = tl.where(is_elas, WS1, WS0)
        WG = tl.where(is_elas, WG1, WG0)
        E_g = tl.where(is_elas, E1, E0)
        if FP4:
            for base in range(tl.cdiv(K, BK)):
                k = base * (BK // 2) + tl.arange(0, BK // 2)
                g = base * (BK // 16) + tl.arange(0, BK // 16)
                a = tl.load(A + ar[:, None] * (K // 2) + k[None, :], live[:, None] & (k[None, :] < K // 2), 0)
                sa = tl.load(AS + ar[:, None] * (K // 16) + g[None, :], live[:, None] & (g[None, :] < K // 16), 0.0)
                w = tl.load(W + (eloc * N + n[None, :]) * (K // 2) + k[:, None], (n[None, :] < N) & (k[:, None] < K // 2), 0)
                sw = tl.load(WS + (eloc * N + n[:, None]) * (K // 16) + g[None, :], (n[:, None] < N) & (g[None, :] < K // 16), 0.0)
                acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
            gain = (tl.load(AO + ar, live, 0) * tl.load(WG + eloc)) * _tl_libdevice.rcp_rn(
                1536.0 * tl.load(WG + E_g + eloc)
            )
            acc *= gain[:, None]
        else:
            for base in range(tl.cdiv(K, BK)):
                k = base * BK + tl.arange(0, BK)
                g = base * (BK // 32) + tl.arange(0, BK // 32)
                a = tl.load(A + ar[:, None] * K + k[None, :], live[:, None] & (k[None, :] < K), 0.0)
                sa = tl.load(AS + ar[:, None] * (K // 32) + g[None, :], live[:, None] & (g[None, :] < K // 32), 0)
                w = tl.load(W + (eloc * N + n[:, None]) * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0.0)
                sw = tl.load(WS + (eloc * N + n[:, None]) * (K // 32) + g[None, :], (n[:, None] < N) & (g[None, :] < K // 32), 0)
                a_bf = (a.to(tl.float32) * _expand(sa)).to(tl.bfloat16)
                w_bf = (w.to(tl.float32) * _expand(sw)).to(tl.bfloat16)
                acc = tl.dot(a_bf, tl.trans(w_bf), acc)
        tl.store(Y + route[:, None] * N + n[None, :], acc, live[:, None] & (n[None, :] < N))


class PreparedElasticSiTUExperts:
    """Bit-exact dual-pool (`base_weights` + `elastic_weights`) SiTU runner for `T <= 2048` Decode & Medium Prefill."""

    def __init__(self, base_weights: Any, elastic_weights: Any, *, tokens: int, top_k: int) -> None:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        from triton.runtime.jit import MockTensor
        from hyperflare_recipes.components.situ_experts import (
            _activate,
            _clear,
            _gemm_tile,
            _pack,
            _quantize,
            _tasks,
        )
        from ignition.preparation.triton import launch_triton, prepare_triton

        self.base_weights = base_weights
        self.elastic_weights = elastic_weights
        self.tokens = int(tokens)
        self.top_k = int(top_k)
        self.hidden = int(base_weights.w2.shape[1])
        self.intermediate = int(base_weights.w13.shape[1] // 2)
        self.e0 = int(base_weights.w2.shape[0])
        self.e1 = int(elastic_weights.w2.shape[0])
        self.experts = self.e0 + self.e1
        self.rows = self.tokens * self.top_k
        self.bm, self.bn, self.bk, self.num_warps = _gemm_tile(self.tokens, base_weights.nvfp4)
        self.tasks = triton.cdiv(self.rows, self.bm) + self.experts
        self._clear = _clear
        self._pack = _pack
        self._tasks = _tasks
        self._quantize = _quantize
        self._activate = _activate
        self._get_proxy_mode = get_proxy_mode
        self._prepare_triton = prepare_triton
        self._launch_triton = launch_triton
        self.programs: dict[str, Any] = {}
        mock = lambda dtype: MockTensor(dtype, (1,))
        self._execute(mock(torch.bfloat16), mock(torch.int32), mock(torch.float32), mock=mock)

    def _call(self, name: str, kernel: Any, args: tuple[Any, ...], grid: tuple[int, ...], **options: Any) -> None:
        grid3 = (*grid, *((1,) * (3 - len(grid))))
        if torch.compiler.is_compiling() or self._get_proxy_mode() is not None:
            self._launch_triton(kernel, None, args, grid3, **options)
        elif name not in self.programs:
            self.programs[name] = self._prepare_triton(kernel, args, grid3, **options).compiled
        else:
            self._launch_triton(kernel, self.programs[name], args, grid3, **options)

    def _execute(self, source: Any, ids: Any, weights: Any, mock: Any = None) -> torch.Tensor | None:
        w0, w1 = self.base_weights, self.elastic_weights
        h, i, r, E = self.hidden, self.intermediate, self.rows, self.experts
        fp4 = bool(w0.nvfp4)

        def empty(shape: tuple[int, ...], dtype: torch.dtype) -> Any:
            return mock(dtype) if mock is not None else torch.empty(shape, dtype=dtype, device=source.device)

        counts = empty((E,), torch.int32)
        rows = empty((E, r), torch.int32)
        valid = empty((r,), torch.uint8)
        te = empty((self.tasks,), torch.int32)
        tb = empty((self.tasks,), torch.int32)
        self._call("clear", self._clear, (counts, te), (triton.cdiv(max(E, self.tasks), 256),), E=E, Tasks=self.tasks, B=256)
        self._call("pack", self._pack, (ids, counts, rows, valid, r), (triton.cdiv(r, 256),), E=E, Capacity=r, B=256)
        self._call(
            "tasks",
            self._tasks,
            (counts, te, tb),
            (E,),
            E=E,
            BM=self.bm,
            BE=triton.next_power_of_2(E),
            BT=triton.next_power_of_2(triton.cdiv(r, self.bm)),
        )
        value = source
        output = None
        for label, first, m, k, n, m0, s0, g0, m1, s1, g1 in (
            ("first", True, self.tokens, h, 2 * i, w0.w13, w0.s13, w0.g13, w1.w13, w1.s13, w1.g13),
            ("second", False, r, i, h, w0.w2, w0.s2, w0.g2, w1.w2, w1.s2, w1.g2),
        ):
            q = empty((m, k // 2 if fp4 else k), torch.uint8 if fp4 else torch.float8_e4m3fn)
            s = empty((m, k // (16 if fp4 else 32)), torch.float8_e4m3fn if fp4 else torch.uint8)
            outer = empty((m,), torch.float32)
            self._call(
                label + "_quant",
                self._quantize,
                (value, q, s, outer),
                (m,),
                K=k,
                FP4=fp4,
                B=triton.next_power_of_2(k),
                enable_fp_fusion=False,
            )
            output = empty((r, n), torch.bfloat16)
            self._call(
                label + "_gemm",
                _gemm_dual_pool,
                (q, s, outer, m0, s0, g0, m1, s1, g1, rows, counts, te, tb, output),
                (self.tasks, triton.cdiv(n, self.bn)),
                K=k,
                N=n,
                TopK=self.top_k,
                Capacity=r,
                FIRST=first,
                FP4=fp4,
                E0=self.e0,
                E1=self.e1,
                BM=self.bm,
                BN=self.bn,
                BK=self.bk,
                num_warps=self.num_warps,
                enable_fp_fusion=False,
            )
            if first:
                value = empty((r, i), torch.bfloat16)
                self._call("activate", self._activate, (output, weights, ids, value), (r,), I=i, B=triton.next_power_of_2(i), enable_fp_fusion=False)
        if mock is not None:
            return None
        assert output is not None
        out_f32 = output.view(self.tokens, self.top_k, h).float()
        return torch.where((ids >= 0)[:, :, None], out_f32, 0).sum(1).to(torch.bfloat16)

    def __call__(self, source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        res = self._execute(source, ids, weights)
        assert res is not None
        return res


class FastFirstQuantSiTU:
    """Quantizes `source` `[T, H]` once per layer across `hot` and all `11` Stage-DMA tiles (saves 11/12 quantizations)."""

    def __init__(self, *, tokens: int, hidden: int, nvfp4: bool, device: torch.device | None = None) -> None:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        import triton
        from triton.runtime.jit import MockTensor
        from hyperflare_recipes.components.situ_experts import _quantize as _situ_quantize
        from ignition.preparation.triton import launch_triton, prepare_triton

        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.nvfp4 = bool(nvfp4)
        self._triton = triton
        self._quantize = _situ_quantize
        self._get_proxy_mode = get_proxy_mode
        self._prepare_triton = prepare_triton
        self._launch_triton = launch_triton
        self.programs: dict[str, Any] = {}
        # Persistent quantisation planes: per-call `torch.empty` leaves the first graph's
        # tensors pinned in the transient pool once a launcher keeps referencing them.
        self._planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if device is not None:
            from ignition.preparation.persistent import persistent_zeros

            q_dt = torch.uint8 if self.nvfp4 else torch.float8_e4m3fn
            s_dt = torch.float8_e4m3fn if self.nvfp4 else torch.uint8
            self._planes = (
                persistent_zeros(
                    (self.tokens, self.hidden // 2 if self.nvfp4 else self.hidden), dtype=q_dt, device=device
                ),
                persistent_zeros(
                    (self.tokens, self.hidden // (16 if self.nvfp4 else 32)), dtype=s_dt, device=device
                ),
                persistent_zeros((self.tokens,), dtype=torch.float32, device=device),
            )
        mock = lambda dtype: MockTensor(dtype, (1,))
        self._run(mock(torch.bfloat16), mock=mock)

    def _call(self, name: str, kernel: Any, args: tuple[Any, ...], grid: tuple[int, ...], **options: Any) -> None:
        grid3 = (*grid, *((1,) * (3 - len(grid))))
        if torch.compiler.is_compiling() or self._get_proxy_mode() is not None:
            self._launch_triton(kernel, None, args, grid3, **options)
        elif name not in self.programs:
            self.programs[name] = self._prepare_triton(kernel, args, grid3, **options).compiled
        else:
            self._launch_triton(kernel, self.programs[name], args, grid3, **options)

    def _run(self, source: Any, mock: Any = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        m, k, fp4 = self.tokens, self.hidden, self.nvfp4
        q_dt = torch.uint8 if fp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if fp4 else torch.uint8
        if mock is not None:
            q, s, outer = mock(q_dt), mock(s_dt), mock(torch.float32)
        elif self._planes is not None:
            q, s, outer = self._planes
        else:
            dev = source.device
            q = torch.empty((m, k // 2 if fp4 else k), dtype=q_dt, device=dev)
            s = torch.empty((m, k // (16 if fp4 else 32)), dtype=s_dt, device=dev)
            outer = torch.empty((m,), dtype=torch.float32, device=dev)
        self._call(
            "first_quant_full",
            self._quantize,
            (source, q, s, outer),
            (m,),
            K=k,
            FP4=fp4,
            B=self._triton.next_power_of_2(k),
            enable_fp_fusion=False,
        )
        return None if mock is not None else (q, s, outer)

    def __call__(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = self._run(source)
        assert res is not None
        return res


class FastTileSiTUExperts:
    """SM120 Compacted-Persistent Stage-DMA tile runner for `MiniExperts` (`SiTU` NVFP4 & Hardware `dot_scaled` MXFP8):
    - Compacts active routes `[0 .. N_hit)` per tile (`~8.3%` density) and pre-gathers `(q1, s1, outer1)` once per hit,
      eliminating `36x` random uncoalesced GDDR7 activation gathers and `>90%` empty CTA launches.
    - Uses SM120 native hardware `tl.dot_scaled` for BOTH `"e2m1"` (NVFP4, `0` bit diffs) and `"e4m3"` (MXFP8, `3.3x` faster)
      with 1D SM-persistent L2-swizzled (`GROUP_M=8`, `BM=128`) scheduling.
    - Accumulates deterministically into `[T, H]` FP32 over compacted hit-tokens only.
    """

    def __init__(self, weights: Any, *, tokens: int, top_k: int, act: str = "situ") -> None:
        if act not in ("situ", "silu"):
            raise ValueError("fast-tile activation must be situ or silu")
        self.act = act
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        import triton
        from triton.runtime.jit import MockTensor
        from ignition.preparation.triton import launch_triton, prepare_triton

        self.weights = weights
        self.tokens = int(tokens)
        self.top_k = int(top_k)
        self.hidden = int(weights.w2.shape[1])
        self.intermediate = int(weights.w13.shape[1] // 2)
        self.experts = int(weights.w2.shape[0])
        self.rows = self.tokens * self.top_k
        fp4 = bool(weights.nvfp4)
        self.bm = 128
        self.bn = 256 if fp4 else 128
        self.bk = 256 if fp4 else 128
        self.num_stages = 2 if fp4 else 3
        self.num_warps = 8
        self.tasks = triton.cdiv(self.rows, self.bm) + self.experts
        self.num_sms = int(torch.cuda.get_device_properties(weights.w13.device).multi_processor_count)
        self._triton = triton
        self._get_proxy_mode = get_proxy_mode
        self._prepare_triton = prepare_triton
        self._launch_triton = launch_triton
        self.programs: dict[str, Any] = {}
        mock = lambda dtype: MockTensor(dtype, (1,))
        q_dt = torch.uint8 if fp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if fp4 else torch.uint8
        self._execute(
            mock(q_dt),
            mock(s_dt),
            mock(torch.float32),
            mock(torch.int32),
            mock(torch.float32),
            mock(torch.float32),
            mock=mock,
        )

    def _call(self, name: str, kernel: Any, args: tuple[Any, ...], grid: tuple[int, ...], **options: Any) -> None:
        grid3 = (*grid, *((1,) * (3 - len(grid))))
        if torch.compiler.is_compiling() or self._get_proxy_mode() is not None:
            self._launch_triton(kernel, None, args, grid3, **options)
        elif name not in self.programs:
            self.programs[name] = self._prepare_triton(kernel, args, grid3, **options).compiled
        else:
            self._launch_triton(kernel, self.programs[name], args, grid3, **options)

    def _execute(
        self,
        q1: Any,
        s1: Any,
        outer1: Any,
        ids: Any,
        weights: Any,
        acc_f32: Any,
        mock: Any = None,
    ) -> None:
        triton = self._triton
        w, h, i, r, E = self.weights, self.hidden, self.intermediate, self.rows, self.experts
        fp4 = bool(w.nvfp4)
        pack, blk = (2, 16) if fp4 else (1, 32)
        q_dt = torch.uint8 if fp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if fp4 else torch.uint8

        def empty(shape: tuple[int, ...], dtype: torch.dtype) -> Any:
            return mock(dtype) if mock is not None else torch.empty(shape, dtype=dtype, device=q1.device)

        be = max(16, triton.next_power_of_2(E))
        counts = empty((E,), torch.int32)
        offsets = empty((E,), torch.int32)
        wcur = empty((E,), torch.int32)
        te = empty((self.tasks,), torch.int32)
        tb = empty((self.tasks,), torch.int32)
        meta = empty((2,), torch.int32)
        hit_count = empty((1,), torch.int32)
        sroutes = empty((r,), torch.int32)
        dslot = empty((r,), torch.int32)
        hit_toks = empty((self.tokens,), torch.int32)

        self._call("clear", _compact_clear_kernel, (counts, hit_count), (1,), E=E, BE=be)
        self._call("count", _compact_count_kernel, (ids, counts), (triton.cdiv(r, 256),), R=r, E=E, B=256)
        self._call(
            "prefix_tasks",
            _compact_prefix_tasks_kernel,
            (counts, offsets, wcur, te, tb, meta),
            (1,),
            E=E,
            BM=self.bm,
            BE=be,
            MaxCap=r,
            MaxTasks=self.tasks,
        )
        self._call(
            "scatter",
            _compact_scatter_routes_kernel,
            (ids, counts, offsets, wcur, sroutes, dslot),
            (triton.cdiv(r, 256),),
            R=r,
            E=E,
            B=256,
        )
        self._call(
            "hit_toks",
            _compact_hit_tokens_kernel,
            (dslot, hit_toks, hit_count),
            (triton.cdiv(self.tokens, 128),),
            T=self.tokens,
            TopK=self.top_k,
            B_TOK=128,
        )

        k_q, k_s = h // pack, h // blk
        b_q, b_s = triton.next_power_of_2(k_q), triton.next_power_of_2(k_s)
        n_gather = min(8 * self.num_sms, max(1, r))
        q1_p = empty((r, k_q), q_dt)
        s1_p = empty((r, k_s), s_dt)
        o1_p = empty((r,), torch.float32)
        self._call(
            "gather_q1",
            _gather_q1_compact,
            (sroutes, meta, q1, s1, outer1, q1_p, s1_p, o1_p),
            (n_gather,),
            TopK=self.top_k,
            FP4=fp4,
            K_q=k_q,
            K_s=k_s,
            B_q=b_q,
            B_s=b_s,
            NUM_PROGS=n_gather,
        )

        pair_out = empty((r, 2 * i), torch.bfloat16)
        self._call(
            "first_gemm",
            _gemm_contig_1d_persistent,
            (q1_p, s1_p, o1_p, w.w13, w.s13, w.g13, counts, offsets, te, tb, meta, pair_out),
            (self.num_sms,),
            K=h,
            N=2 * i,
            FP4=fp4,
            E=E,
            BM=self.bm,
            BN=self.bn,
            BK=self.bk,
            GROUP_M=8,
            NUM_SMS=self.num_sms,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            enable_fp_fusion=False,
        )
        del q1_p, s1_p, o1_p

        q2 = empty((r, i // pack), q_dt)
        s2 = empty((r, i // blk), s_dt)
        outer2 = empty((r,), torch.float32)
        self._call(
            "act_quant_tiled",
            _act_quant_fast_tiled,
            (pair_out, weights, sroutes, meta, q2, s2, outer2),
            (n_gather,),
            I=i,
            FP4=fp4,
            SILU=(self.act == "silu"),
            B_BLK=256,
            NUM_PROGS=n_gather,
            num_warps=4,
            enable_fp_fusion=False,
        )
        del pair_out, sroutes

        out_bf16 = empty((r, h), torch.bfloat16)
        self._call(
            "second_gemm",
            _gemm_contig_1d_persistent,
            (q2, s2, outer2, w.w2, w.s2, w.g2, counts, offsets, te, tb, meta, out_bf16),
            (self.num_sms,),
            K=i,
            N=h,
            FP4=fp4,
            E=E,
            BM=self.bm,
            BN=self.bn,
            BK=self.bk,
            GROUP_M=8,
            NUM_SMS=self.num_sms,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            enable_fp_fusion=False,
        )
        del q2, s2, outer2, counts, offsets, wcur, te, tb, meta

        n_red = min(128, max(1, self.tokens))
        self._call(
            "reduce_hit_toks",
            _reduce_hit_tokens_persistent,
            (out_bf16, dslot, hit_toks, hit_count, acc_f32),
            (n_red, triton.cdiv(h, 512)),
            TopK=self.top_k,
            H=h,
            BH=512,
            NUM_PROGS=n_red,
            num_warps=8,
        )
        del out_bf16, dslot, hit_toks, hit_count

    def accumulate(
        self,
        q1: torch.Tensor,
        s1: torch.Tensor,
        outer1: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        acc_f32: torch.Tensor,
    ) -> None:
        self._execute(q1, s1, outer1, ids, weights, acc_f32)


class _FastTileRoutedHot:
    """Adapt `FastTileSiTUExperts` to the `hot(source, ids, weights) -> out` contract.

    The b12x path hands `PreparedSiTUExperts` raw activations and lets that kernel do the
    block quantisation itself; the fast-tile runner instead consumes pre-quantised
    ``(q, s, outer)`` planes, so this adapter runs the shared first-quant projection and
    accumulates FP32 routes back into the caller's dtype.  It exists so a row-layout
    (`MiniExperts`) hot slot set can serve decode and prefill without any b12x dependency.
    """

    def __init__(
        self,
        weights: Any,
        *,
        tokens: int,
        top_k: int,
        first_quant: Any,
        act: str,
        acc: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> None:
        from ignition.preparation.persistent import persistent_zeros

        self.first_quant = first_quant
        self.tile = FastTileSiTUExperts(weights, tokens=tokens, top_k=top_k, act=act)
        # The FP32 route accumulator is a per-graph buffer, not a constant: allocate it through
        # CoreStorage persistent storage and clear it per call.  A `torch.zeros(...)` in the
        # graph body is constant-folded into a device constant, which Ignition rejects when it
        # outlives `CoreStorage.transient()`.  Layers execute sequentially, so the runtime
        # shares one buffer per `(tokens, hidden)` shape instead of one per layer.
        if acc is None:
            acc = persistent_zeros(
                (int(tokens), int(weights.w2.shape[1])), dtype=torch.float32, device=weights.w2.device
            )
        self.acc = acc
        if out is None:
            out = persistent_zeros(
                (int(tokens), int(weights.w2.shape[1])), dtype=torch.bfloat16, device=weights.w2.device
            )
        self.out = out

    def __call__(self, source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        q1, s1, outer1 = self.first_quant(source)
        self.acc.zero_()
        self.tile.accumulate(q1, s1, outer1, ids, weights, self.acc)
        # Cast into a persistent output: `.to()` would allocate the graph output inside the
        # transient pool, where it outlives `CoreStorage.transient()`.
        self.out.copy_(self.acc)
        return self.out

    def accumulate(
        self,
        q1: torch.Tensor,
        s1: torch.Tensor,
        outer1: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        acc_f32: torch.Tensor,
    ) -> None:
        self.tile.accumulate(q1, s1, outer1, ids, weights, acc_f32)


class PreparedHybridSiTUExperts:
    """Prepared hybrid CPU/GPU SiTU routed experts (`MiniExperts` NVFP4 & MXFP8 via ABI v9 / v9.1).

    Supports:
    - `hot_slots == 0`: 100% CPU (+ 4x9100 PRO `io_uring` cold tail) execution for zero-GPU-expert verification.
    - `hot_slots > 0`, `tokens <= 256`: concurrent GPU (`PreparedSiTUExperts` or `PreparedElasticSiTUExperts`)
      + 8-NUMA CPU (`hybrid_moe_dispatch_v9` / `hybrid_moe_dispatch_v9_elastic`) with base + read-only elastic hot slots.
    - `tokens >= stage_min_tokens`: 60+ GB/s Hardware Copy Engine multi-buffer Stage-DMA Ring (or double-buffered v9)
      with Phase-A attention-overlapped batch prefetch + SM120 `FastTileSiTUExperts`.
    """

    def __init__(self, layer_experts: HybridLayerExperts, *, tokens: int, top_k: int, act: str = "situ") -> None:
        if act not in ("situ", "silu"):
            raise ValueError("hybrid routed activation must be situ or silu")
        from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

        self.act = act
        self.layer = layer_experts.layer
        self.hot_slot_map = layer_experts.hot_slot_map
        self.hot_slots = int(layer_experts.hot_slots)
        self.num_total_experts = int(layer_experts.num_total_experts)
        self.runtime = layer_experts.runtime
        self.mailbox_view = self.runtime.mailbox.device_view
        self.dev_seq_state = self.runtime.dev_seq_state
        self.host_mode = self.runtime.config.host_mode
        self.expert_format = self.runtime.config.format_for_layer(self.layer)
        self.hot_tensors_v9 = self.runtime.layer_hot_tensors_v9.get(self.layer)
        self.elastic_weights = self.runtime.layer_elastic_weights.get(self.layer)
        self.elastic_tensors_v9 = self.runtime.layer_elastic_tensors_v9.get(self.layer)
        self.elastic_slots = int(self.elastic_weights.w2.shape[0]) if self.elastic_weights is not None else 0
        self.total_hot_slots = self.hot_slots + self.elastic_slots
        self.tile_2d = self.runtime.layer_tile_2d.get(self.layer)
        self.tokens = int(tokens)
        self.top_k = int(top_k)
        self._is_noop = bool(getattr(self.runtime, "skip_prepare", False))
        if self._is_noop:
            self.hot = None
            self.hot_fast = None
            self.first_quant = None
            self.stage_moe_pair = None
            self.stage_tensors_pair = None
            self.stage_ring_runners = ()
            self.stage_ring_layout = None
            return

        max_chunk = int(self.runtime.config.max_moe_chunk_tokens)
        stage_end = self.runtime.config.resolved_stage_layer_end()
        if self.tokens > max_chunk:
            split = 1
            for cand in range(2, 129):
                if self.tokens % cand == 0 and (self.tokens // cand) <= max_chunk:
                    split = cand
                    break
            self.moe_split = split
        else:
            self.moe_split = 1
        self.moe_chunk_tokens = self.tokens // self.moe_split

        has_ring = (
            self.expert_format in self.runtime.stage_ring_experts_by_fmt
            and self.expert_format in self.runtime.stage_ring_layout_by_fmt
        )
        has_pair = (
            self.expert_format in self.runtime.stage_experts_by_fmt
            and self.expert_format in self.runtime.stage_tensors_v9_by_fmt
        )
        use_stage = (
            not self.runtime.suppress_stage
            and self.layer < stage_end
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and (has_ring or has_pair)
            and self.tokens >= self.runtime.config.stage_min_tokens
        )

        self.hot: Any = None
        self.hot_fast: FastTileSiTUExperts | None = None
        self.first_quant: FastFirstQuantSiTU | None = None
        if self.hot_slots > 0 and layer_experts.hot_weights is not None:
            if self.act == "silu":
                # SwiGLU hot slots: the upstream `PreparedSiTUExperts` kernel hard-codes the
                # SiTU tanh clamps, so the hot slots run on the fast-tile runner (which
                # carries a `SILU` constexpr) for decode *and* prefill -- one row-layout
                # representation only, no b12x twin.
                is_nvfp4 = bool(getattr(layer_experts.hot_weights, "nvfp4", False))
                self.first_quant = self._shared_first_quant(self.tokens, is_nvfp4)
                self.hot = _FastTileRoutedHot(
                    layer_experts.hot_weights,
                    tokens=self.moe_chunk_tokens,
                    top_k=self.top_k,
                    first_quant=self.first_quant,
                    act=self.act,
                    acc=self._shared_hot_acc(self.moe_chunk_tokens, layer_experts.hot_weights),
                    out=self._shared_hot_out(self.moe_chunk_tokens, layer_experts.hot_weights),
                )
                self.hot_fast = self.hot.tile
            elif use_stage:
                self.hot_fast = FastTileSiTUExperts(
                    layer_experts.hot_weights,
                    tokens=self.moe_chunk_tokens,
                    top_k=self.top_k,
                )
            elif self.elastic_weights is not None and self.elastic_slots > 0:
                self.hot = PreparedElasticSiTUExperts(
                    layer_experts.hot_weights,
                    self.elastic_weights,
                    tokens=self.moe_chunk_tokens,
                    top_k=self.top_k,
                )
            else:
                self.hot = PreparedSiTUExperts(
                    layer_experts.hot_weights,
                    tokens=self.moe_chunk_tokens,
                    top_k=self.top_k,
                )

        self.stage_moe_pair: tuple[FastTileSiTUExperts, FastTileSiTUExperts] | None = None
        self.stage_tensors_pair: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.stage_ring_runners: tuple[FastTileSiTUExperts, ...] = ()
        self.stage_ring_layout: tuple[torch.Tensor, int, int, int, int, int, int, int] | None = None
        self.tile_eids: list[torch.Tensor] = []
        self.tile_maps: list[torch.Tensor] = []
        self.next_layer_tile0: torch.Tensor | None = None
        self.next_layer_flag: int = 0
        if use_stage:
            sample_w = (
                self.runtime.stage_ring_experts_by_fmt[self.expert_format][0]
                if has_ring
                else self.runtime.stage_experts_by_fmt[self.expert_format][0]
            )
            is_nvfp4 = bool(sample_w.nvfp4)
            if self.first_quant is None:
                self.first_quant = self._shared_first_quant(self.tokens, is_nvfp4)

            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]
            first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
            if (self.layer + 1) < stage_end and (self.layer + 1) in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[self.layer + 1]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 2
            elif (self.layer + 1) == stage_end and first_routed in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[first_routed]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 3

            if has_ring:
                ring_weights = self.runtime.stage_ring_experts_by_fmt[self.expert_format]
                ring_key = ("fast_ring", self.expert_format, self.moe_chunk_tokens, self.top_k, len(ring_weights))
                cached_ring = self.runtime._shared_situ_stage_pairs.get(ring_key)
                if cached_ring is None:
                    cached_ring = tuple(
                        FastTileSiTUExperts(rw, tokens=self.moe_chunk_tokens, top_k=self.top_k, act=self.act)
                        for rw in ring_weights
                    )
                    self.runtime._shared_situ_stage_pairs[ring_key] = cached_ring  # type: ignore[assignment]
                self.stage_ring_runners = cached_ring  # type: ignore[assignment]
                self.stage_ring_layout = self.runtime.stage_ring_layout_by_fmt[self.expert_format]
            else:
                stage_pair_weights = self.runtime.stage_experts_by_fmt[self.expert_format]
                stage_key = ("fast_tile", self.expert_format, self.moe_chunk_tokens, self.top_k)
                cached_pair = self.runtime._shared_situ_stage_pairs.get(stage_key)
                if cached_pair is None:
                    m0 = FastTileSiTUExperts(
                        stage_pair_weights[0],
                        tokens=self.moe_chunk_tokens,
                        top_k=self.top_k,
                        act=self.act,
                    )
                    m1 = FastTileSiTUExperts(
                        stage_pair_weights[1],
                        tokens=self.moe_chunk_tokens,
                        top_k=self.top_k,
                        act=self.act,
                    )
                    cached_pair = (m0, m1)
                    self.runtime._shared_situ_stage_pairs[stage_key] = cached_pair
                self.stage_moe_pair = cached_pair
                self.stage_tensors_pair = self.runtime.stage_tensors_v9_by_fmt[self.expert_format]

    def _shared_first_quant(self, tokens: int, is_nvfp4: bool) -> FastFirstQuantSiTU:
        """One shared block-quantisation projection per `(tokens, hidden, format)` shape."""
        key = ("first_quant", tokens, self.runtime.config.hidden_size, is_nvfp4)
        fq = self.runtime._shared_situ_stage_pairs.get(key)
        if fq is None:
            fq = FastFirstQuantSiTU(
                tokens=tokens,
                hidden=self.runtime.config.hidden_size,
                nvfp4=is_nvfp4,
                device=self.runtime.device,
            )
            self.runtime._shared_situ_stage_pairs[key] = fq  # type: ignore[assignment]
        return fq  # type: ignore[return-value]

    def _shared_hot_out(self, tokens: int, weights: Any) -> torch.Tensor:
        """One BF16 routed output buffer per `(tokens, hidden)` shape shared by every layer."""
        from ignition.preparation.persistent import persistent_zeros

        hidden = int(weights.w2.shape[1])
        key = ("row_hot_out", tokens, hidden)
        out = self.runtime._shared_situ_stage_pairs.get(key)
        if out is None:
            out = persistent_zeros((tokens, hidden), dtype=torch.bfloat16, device=weights.w2.device)
            self.runtime._shared_situ_stage_pairs[key] = out  # type: ignore[assignment]
        return out  # type: ignore[return-value]

    def _shared_hot_acc(self, tokens: int, weights: Any) -> torch.Tensor:
        """One FP32 route accumulator per `(tokens, hidden)` shape shared by every layer."""
        from ignition.preparation.persistent import persistent_zeros

        hidden = int(weights.w2.shape[1])
        key = ("row_hot_acc", tokens, hidden)
        acc = self.runtime._shared_situ_stage_pairs.get(key)
        if acc is None:
            acc = persistent_zeros((tokens, hidden), dtype=torch.float32, device=weights.w2.device)
            self.runtime._shared_situ_stage_pairs[key] = acc  # type: ignore[assignment]
        return acc  # type: ignore[return-value]

    def functional(self, *, session: PreparationSession):
        """`PreparedRoutedExperts(...).functional()` compatibility for the routed-expert hook."""
        return self

    def can_prefetch_stage_ring(self) -> bool:
        return (
            len(self.stage_ring_runners) > 0
            and self.stage_ring_layout is not None
            and self.tile_2d is not None
            and len(self.tile_eids) > 0
        )

    def launch_stage_ring_prefetch(self, max_tiles: int | None = None, *, stream_all: bool = True) -> int:
        """Fire async Phase-A multi-tile Stage-DMA prefetch (`Tiles 0..K_pref-1`) + autonomous full-layer streaming!"""
        if not self.can_prefetch_stage_ring():
            return 0
        assert self.stage_ring_layout is not None and self.tile_2d is not None
        arena_u8, stride, s1_off, g1_off, w2_off, s2_off, g2_off, n_bufs = self.stage_ring_layout
        k_ring = len(self.stage_ring_runners)
        num_tiles = len(self.tile_eids)
        lim = k_ring if max_tiles is None else min(int(max_tiles), k_ring)
        n_pref = min(lim, num_tiles)
        if n_pref <= 0:
            return 0
        te2d, _ = self.tile_2d
        start_op = (
            torch.ops.xflare.hybrid_stage_ring_stream_start_v9
            if stream_all
            else torch.ops.xflare.hybrid_stage_ring_prefetch_v9
        )
        start_op(
            self.mailbox_view,
            self.dev_seq_state,
            te2d,
            arena_u8,
            stride,
            s1_off,
            g1_off,
            w2_off,
            s2_off,
            g2_off,
            n_bufs,
            n_pref,
            self.expert_format,
            self.layer,
        )
        return n_pref

    def _run_hot_split(
        self,
        source: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        *,
        out_chunks: list[torch.Tensor] | None = None,
        accumulate_into_chunks: bool = False,
    ) -> torch.Tensor:
        use_chunks = self.moe_split > 1 and out_chunks is not None and len(out_chunks) == self.moe_split
        if self.hot is None:
            if use_chunks:
                if not accumulate_into_chunks:
                    for c in out_chunks:
                        c.zero_()
                return out_chunks[0]
            if out_chunks is not None and len(out_chunks) == 1:
                if not accumulate_into_chunks:
                    out_chunks[0].zero_()
                return out_chunks[0]
            return torch.zeros_like(source)

        if self.moe_split == 1:
            ho = self.hot(source, local_ids, local_weights)
            if out_chunks is not None and len(out_chunks) == 1:
                if accumulate_into_chunks:
                    out_chunks[0].add_(ho)
                else:
                    out_chunks[0].copy_(ho)
                return out_chunks[0]
            return ho

        H = self.moe_chunk_tokens
        out = None if use_chunks else torch.empty_like(source)
        for p in range(self.moe_split):
            p0, p1 = p * H, (p + 1) * H
            ho = self.hot(source[p0:p1], local_ids[p0:p1], local_weights[p0:p1])
            dst_p = out_chunks[p] if use_chunks else out[p0:p1]
            if accumulate_into_chunks:
                dst_p.add_(ho)
            else:
                dst_p.copy_(ho)
            del ho
        return out_chunks[0] if use_chunks else out

    def __call__(
        self,
        source: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        out_chunks: list[torch.Tensor] | None = None,
        accumulate_into_chunks: bool = False,
        prefetched_tiles: int = 0,
        acc_f32_buf: torch.Tensor | None = None,
        router_logits: torch.Tensor | None = None,
        shared_fn: Any = None,
    ) -> torch.Tensor:
        # `router_logits` is accepted for `PreparedRoutedExperts` call compatibility: the hybrid
        # path receives the already-selected `ids`/`weights` and never re-runs the router.
        del router_logits
        if shared_fn is not None and out_chunks is None:
            # Shared-expert overlap: run the caller's shared projection around the routed math.
            shared = shared_fn()
            return self(
                source, ids, weights,
                prefetched_tiles=prefetched_tiles, acc_f32_buf=acc_f32_buf,
            ) + shared
        ids_i32 = ids.to(torch.int32)
        w_f32 = weights.to(torch.float32)

        # 1. Decode & Speculative Verification (`T <= 256`): concurrent GPU (base + elastic) hot + 8-NUMA CPU
        if self.host_mode == "mailbox" and self.tokens <= MAX_SINGLE_SHOT_TOKENS:
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            if self.hot_tensors_v9 is not None:
                hw1, hs1, hg1, hw2, hs2, hg2 = self.hot_tensors_v9
            else:
                su8, sf32, _ = self.runtime.get_v9_sentinels()
                hw1 = hs1 = hw2 = hs2 = su8
                hg1 = hg2 = sf32
            if self.tile_2d is not None:
                te2d, tm2d = self.tile_2d
            else:
                _, _, si32 = self.runtime.get_v9_sentinels()
                te2d = tm2d = si32
            if self.elastic_tensors_v9 is not None and self.elastic_slots > 0:
                ew1, es1, eg1, ew2, es2, eg2 = self.elastic_tensors_v9
                torch.ops.xflare.hybrid_moe_dispatch_v9_elastic(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids_i32,
                    w_f32,
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    ew1,
                    es1,
                    eg1,
                    ew2,
                    es2,
                    eg2,
                    te2d,
                    tm2d,
                    local_ids,
                    local_weights,
                    self.layer,
                    self.hot_slots,
                    self.elastic_slots,
                    self.expert_format,
                )
            else:
                torch.ops.xflare.hybrid_moe_dispatch_v9(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids_i32,
                    w_f32,
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    te2d,
                    tm2d,
                    local_ids,
                    local_weights,
                    self.layer,
                    self.hot_slots,
                    self.expert_format,
                )
            out = (
                self.hot(source, local_ids, local_weights)
                if self.hot is not None
                else torch.zeros_like(source)
            )
            timeout_ns = DECODE_TIMEOUT_NS if self.tokens <= 64 else PREFILL_TIMEOUT_NS
            torch.ops.xflare.hybrid_moe_combine(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                timeout_ns,
            )
            return out

        # 2a. Large Prefill (`T >= stage_min_tokens`) via Autonomous Multi-Buffer Streaming Stage-DMA Ring!
        if len(self.stage_ring_runners) > 0 and self.stage_ring_layout is not None and self.first_quant is not None:
            k_ring = len(self.stage_ring_runners)
            num_tiles = len(self.tile_eids)
            if prefetched_tiles <= 0:
                if self.layer == 0 and self.elastic_slots > 0:
                    sh_arena = getattr(self.runtime, "shared_arena_u8", None)
                    ring_b = int(getattr(self.runtime, "stage_ring_bytes", 0))
                    if sh_arena is not None and ring_b > 0:
                        torch.ops.xflare.hybrid_elastic_invalidate_range_sync(
                            self.mailbox_view,
                            self.dev_seq_state,
                            sh_arena,
                            ring_b,
                            PREFILL_TIMEOUT_NS,
                        )
                    else:
                        torch.ops.xflare.hybrid_elastic_invalidate_sync(
                            self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
                        )
                init_pref = self.launch_stage_ring_prefetch(max_tiles=k_ring, stream_all=True)
            else:
                init_pref = min(int(prefetched_tiles), k_ring, num_tiles)

            q1_all, s1_all, outer1_all = self.first_quant(source)
            if (
                acc_f32_buf is not None
                and acc_f32_buf.shape == source.shape
                and acc_f32_buf.dtype == torch.float32
            ):
                acc_f32 = acc_f32_buf
                acc_f32.zero_()
            else:
                acc_f32 = torch.zeros(source.shape, dtype=torch.float32, device=source.device)
            H = self.moe_chunk_tokens
            use_chunks = self.moe_split > 1 and out_chunks is not None and len(out_chunks) == self.moe_split

            if self.hot_fast is not None:
                local_ids = torch.empty_like(ids_i32)
                local_weights = torch.empty_like(w_f32)
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
                if self.moe_split == 1:
                    self.hot_fast.accumulate(q1_all, s1_all, outer1_all, local_ids, local_weights, acc_f32)
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        self.hot_fast.accumulate(
                            q1_all[p0:p1],
                            s1_all[p0:p1],
                            outer1_all[p0:p1],
                            local_ids[p0:p1],
                            local_weights[p0:p1],
                            acc_f32[p0:p1],
                        )
                del local_ids, local_weights

            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_tiles):
                buf_id = t % k_ring
                if init_pref > 0:
                    torch.ops.xflare.hybrid_stage_ring_wait_tile_v9(
                        self.mailbox_view, t + 1, PREFILL_TIMEOUT_NS
                    )
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                sm = self.stage_ring_runners[buf_id]
                if self.moe_split == 1:
                    sm.accumulate(q1_all, s1_all, outer1_all, stage_ids, stage_weights, acc_f32)
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        sm.accumulate(
                            q1_all[p0:p1],
                            s1_all[p0:p1],
                            outer1_all[p0:p1],
                            stage_ids[p0:p1],
                            stage_weights[p0:p1],
                            acc_f32[p0:p1],
                        )
                if init_pref > 0:
                    torch.ops.xflare.hybrid_stage_ring_mark_consumed_v9(self.mailbox_view, t + 1)

            if init_pref > 0:
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
            del q1_all, s1_all, outer1_all, stage_ids, stage_weights

            if use_chunks:
                # Walk by the caller's real row counts: the decoder may hand back chunks whose
                # split differs from our `moe_split` (it is read off `self.moe_split`, but the
                # ladder graph and the tile count need not agree on the boundary).
                off = 0
                for chunk_out in out_chunks:
                    rows = int(chunk_out.shape[0])
                    src = acc_f32[off : off + rows]
                    if accumulate_into_chunks:
                        chunk_out.add_(src.to(torch.bfloat16))
                    else:
                        chunk_out.copy_(src)
                    off += rows
                del acc_f32
                return out_chunks[0]
            if out_chunks is not None and len(out_chunks) == 1:
                if accumulate_into_chunks:
                    out_chunks[0].add_(acc_f32.to(torch.bfloat16))
                else:
                    out_chunks[0].copy_(acc_f32)
                del acc_f32
                return out_chunks[0]
            out_bf16 = acc_f32.to(torch.bfloat16)
            del acc_f32
            return out_bf16

        # 2b. Legacy double-buffered Stage-DMA v9 fallback
        if self.stage_moe_pair is not None and self.stage_tensors_pair is not None and self.first_quant is not None:
            s0_w1, s0_s1, s0_g1, s0_w2, s0_s2, s0_g2 = self.stage_tensors_pair[0]
            s1_w1, s1_s1, s1_g1, s1_w2, s1_s2, s1_g2 = self.stage_tensors_pair[1]
            num_tiles = len(self.tile_eids)
            if num_tiles > 0:
                if num_tiles > 1:
                    nxt0, hn0 = self.tile_eids[1], 1
                elif self.next_layer_tile0 is not None:
                    nxt0, hn0 = self.next_layer_tile0, self.next_layer_flag
                else:
                    nxt0, hn0 = self.tile_eids[0], 0
                torch.ops.xflare.hybrid_stage_dma_request_v9(
                    self.mailbox_view,
                    self.dev_seq_state,
                    self.tile_eids[0],
                    nxt0,
                    s0_w1, s0_s1, s0_g1, s0_w2, s0_s2, s0_g2,
                    s1_w1, s1_s1, s1_g1, s1_w2, s1_s2, s1_g2,
                    self.expert_format,
                    hn0,
                    self.layer,
                    0,
                )

            # Quantize `source` `[T, H]` ONCE for this entire layer (overlapped with Tile 0 PCIe 5.0 H2D DMA!)
            q1_all, s1_all, outer1_all = self.first_quant(source)
            if (
                acc_f32_buf is not None
                and acc_f32_buf.shape == source.shape
                and acc_f32_buf.dtype == torch.float32
            ):
                acc_f32 = acc_f32_buf
                acc_f32.zero_()
            else:
                acc_f32 = torch.zeros(source.shape, dtype=torch.float32, device=source.device)
            H = self.moe_chunk_tokens
            use_chunks = self.moe_split > 1 and out_chunks is not None and len(out_chunks) == self.moe_split

            if self.hot_fast is not None:
                local_ids = torch.empty_like(ids_i32)
                local_weights = torch.empty_like(w_f32)
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
                if self.moe_split == 1:
                    self.hot_fast.accumulate(q1_all, s1_all, outer1_all, local_ids, local_weights, acc_f32)
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        self.hot_fast.accumulate(
                            q1_all[p0:p1],
                            s1_all[p0:p1],
                            outer1_all[p0:p1],
                            local_ids[p0:p1],
                            local_weights[p0:p1],
                            acc_f32[p0:p1],
                        )
                del local_ids, local_weights

            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_tiles):
                buf_id = t & 1
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                if t + 1 < num_tiles:
                    if t + 2 < num_tiles:
                        nxt, hn = self.tile_eids[t + 2], 1
                    elif self.next_layer_tile0 is not None:
                        nxt, hn = self.next_layer_tile0, self.next_layer_flag
                    else:
                        nxt, hn = self.tile_eids[t + 1], 0
                    torch.ops.xflare.hybrid_stage_dma_request_v9(
                        self.mailbox_view,
                        self.dev_seq_state,
                        self.tile_eids[t + 1],
                        nxt,
                        s0_w1, s0_s1, s0_g1, s0_w2, s0_s2, s0_g2,
                        s1_w1, s1_s1, s1_g1, s1_w2, s1_s2, s1_g2,
                        self.expert_format,
                        hn,
                        self.layer,
                        (t + 1) & 1,
                    )
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                sm = self.stage_moe_pair[buf_id]
                if self.moe_split == 1:
                    sm.accumulate(q1_all, s1_all, outer1_all, stage_ids, stage_weights, acc_f32)
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        sm.accumulate(
                            q1_all[p0:p1],
                            s1_all[p0:p1],
                            outer1_all[p0:p1],
                            stage_ids[p0:p1],
                            stage_weights[p0:p1],
                            acc_f32[p0:p1],
                        )
            del q1_all, s1_all, outer1_all, stage_ids, stage_weights

            if use_chunks:
                # Walk by the caller's real row counts: the decoder may hand back chunks whose
                # split differs from our `moe_split` (it is read off `self.moe_split`, but the
                # ladder graph and the tile count need not agree on the boundary).
                off = 0
                for chunk_out in out_chunks:
                    rows = int(chunk_out.shape[0])
                    src = acc_f32[off : off + rows]
                    if accumulate_into_chunks:
                        chunk_out.add_(src.to(torch.bfloat16))
                    else:
                        chunk_out.copy_(src)
                    off += rows
                del acc_f32
                return out_chunks[0]
            if out_chunks is not None and len(out_chunks) == 1:
                if accumulate_into_chunks:
                    out_chunks[0].add_(acc_f32.to(torch.bfloat16))
                else:
                    out_chunks[0].copy_(acc_f32)
                del acc_f32
                return out_chunks[0]
            out_bf16 = acc_f32.to(torch.bfloat16)
            del acc_f32
            return out_bf16

        # 3. Medium Prefill (`256 < T < stage_min_tokens`) or `host_mode == "stub"`
        local_ids = torch.empty_like(ids_i32)
        local_weights = torch.empty_like(w_f32)
        if self.host_mode == "mailbox":
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
        else:
            valid = ids_i32 >= 0
            safe_ids = torch.where(valid, ids_i32, 0).to(torch.int64)
            slot = self.hot_slot_map.index_select(0, safe_ids.reshape(-1)).view_as(ids_i32)
            hit = valid & (slot >= 0)
            local_ids = torch.where(hit, slot, -1).to(torch.int32)
            local_weights = torch.where(hit, w_f32, 0.0)
        out = self._run_hot_split(source, local_ids, local_weights)
        if self.host_mode == "mailbox":
            torch.ops.xflare.hybrid_moe_chunked_cpu_v9(
                self.mailbox_view,
                self.dev_seq_state,
                source,
                ids_i32,
                w_f32,
                self.hot_slot_map,
                out,
                self.layer,
                self.total_hot_slots,
                PREFILL_TIMEOUT_NS,
            )
        return out


def install_prepared_routed_experts_hook() -> None:
    """Idempotently hook `PreparedRoutedExperts.__new__` to support `HybridLayerExperts`."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    orig_new = PreparedRoutedExperts.__new__

    def _xflare_new(cls, source=None, experts=None, *args, **kwargs):
        if getattr(experts, "_is_xflare_hybrid_experts", False):
            runtime = getattr(experts, "runtime", None)
            fmt = (
                runtime.config.format_for_layer(experts.layer)
                if runtime is not None
                else EXPERT_FMT_B12X_MXFP4
            )
            if fmt != EXPERT_FMT_B12X_MXFP4:
                # Row-layout (`MiniExperts`) experts: the activation lives in the tile kernel,
                # so dispatch to the fast-tile runner instead of the b12x prepared path.
                ids = args[0] if args else kwargs.get("ids")
                return PreparedHybridSiTUExperts(
                    experts,
                    tokens=int(source.shape[0]),
                    top_k=int(ids.shape[1]),
                    act=getattr(runtime.config, "activation", "silu"),
                )
            return PreparedHybridRoutedExperts.from_hybrid_layer(source, experts, *args, **kwargs)
        return orig_new(cls, source, experts, *args, **kwargs)

    PreparedRoutedExperts.__new__ = staticmethod(_xflare_new)  # type: ignore[method-assign]
    _HOOK_INSTALLED = True


def install_prepared_situ_experts_hook() -> None:
    """Idempotently hook `PreparedSiTUExperts.__new__` to support `HybridLayerExperts` (`MiniExperts`)."""
    global _SITU_HOOK_INSTALLED
    if _SITU_HOOK_INSTALLED:
        return
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    orig_new = PreparedSiTUExperts.__new__

    def _xflare_situ_new(cls, weights=None, *args, **kwargs):
        if getattr(weights, "_is_xflare_hybrid_experts", False):
            return PreparedHybridSiTUExperts(weights, *args, **kwargs)
        return orig_new(cls)

    PreparedSiTUExperts.__new__ = staticmethod(_xflare_situ_new)  # type: ignore[method-assign]
    _SITU_HOOK_INSTALLED = True
