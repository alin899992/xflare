# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""XFlare's single-GPU SM120 path for GLM-5.3: routed experts on the CPU engine.

``prepare_rank_tp1`` keeps the upstream recipe in charge of the graph catalog and only swaps the
routed experts for ``HybridMoeRuntime``: each layer keeps ``hot_slots`` experts in VRAM and the
remaining ~364 GiB of MXFP4 experts live in the XFW1 pool that ``xflare_pack_glm`` writes and
``xflare-serve`` maps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from .glm_moe_dsa import bootstrap as glm_bootstrap
from .glm_moe_dsa import weights as glm_weights
from .glm_moe_dsa.config import ModelConfig

from .hybrid_moe import (
    HybridMoeConfig,
    HybridMoeRuntime,
    install_prepared_routed_experts_hook,
)


@dataclass(frozen=True)
class XFlareGlmTP1Config(glm_bootstrap.PreparationConfig):
    """SM120 TP1 preparation with the routed experts on the CPU engine."""

    #: Fields the shared exporter always passes (xflare's DS4.1 config also declares them).
    minimum_pages: int = 8
    kv_pages: int | None = None
    draft_checkpoint: str | None = None
    speculation_reference_graphs: bool = False
    sm103: object = None
    hot_slots: int = 8
    hot_profile_path: str | None = None
    host_mode: str = "mailbox"
    stage_prefill: bool = False
    stage_dma: bool = True
    dynamic_hot_swap: bool = False
    cpushare_prefill: bool = False
    weighted_knapsack: bool = False
    #: Accepted for the shared exporter's sake; this recipe does not implement these paths.
    layer_major_prefill: bool = False
    context_recall: bool = False
    include_vision: bool = False
    #: Native ModelOpt NVFP4 hot/staged experts matching an XFW2 NVFP4 pool (no MXFP4 re-encode).
    native_nvfp4: bool = False


def load_glm_hot_expert_profile(profile_path, *, num_layers: int, num_experts: int,
                                hot_slots: int, weighted_knapsack: bool = False,
                                first_routed_layer: int = 3) -> list[list[int]]:
    """Per-layer hot expert ids from a profile, with optional greedy knapsack allocation.

    GLM-specific counterpart of :func:`xflare_recipes.common.load_hot_expert_profile`
    (which reads ``.safetensors`` knapsack profiles); understands the JSON shapes
    below plus the greedy per-layer knapsack redistribution.

    Supported JSON shapes:

    * ``{"layer_ids": [...], "counts": [[...], ...]}``: per-layer expert counts keyed by
      ``layer_ids``.  Layer ids may be global (``first_routed_layer`` based) or already
      0-based for the routed layers.
    * ``{"miss_counts": [[...], ...]}``: rows are global layer ids, so rows
      ``first_routed_layer : first_routed_layer + num_layers`` are used.
    * ``{"layers": [[...], ...]}``: pre-ranked expert ids per routed layer.

    Without a usable profile the default is ``[0 .. hot_slots-1]`` for every routed layer.
    """
    default = list(range(min(hot_slots, num_experts)))
    if profile_path is None or not Path(profile_path).is_file():
        return [list(default) for _ in range(num_layers)]

    import json

    data = json.loads(Path(profile_path).read_text())
    ranked: list[list[int]] | None = None
    counts: list[list[float]] | None = None

    layers = data.get("layers")
    if isinstance(layers, list) and len(layers) >= num_layers:
        ranked = [[int(e) for e in row[:hot_slots]] for row in layers[:num_layers]]

    if ranked is None:
        layer_ids = data.get("layer_ids")
        raw_counts = data.get("counts")
        if isinstance(layer_ids, list) and isinstance(raw_counts, list) and raw_counts:
            if layer_ids and max(int(x) for x in layer_ids) < num_layers:
                # Already 0-based for the routed layers.
                by_id = {int(layer_id): row for layer_id, row in zip(layer_ids, raw_counts)}
                rows = [by_id.get(i) for i in range(num_layers)]
            else:
                # Global layer ids: map first_routed_layer .. first_routed_layer + num_layers - 1.
                by_id = {int(layer_id): row for layer_id, row in zip(layer_ids, raw_counts)}
                rows = [by_id.get(first_routed_layer + i) for i in range(num_layers)]
            if rows and all(row is not None for row in rows):
                counts = [[float(v) for v in row[:num_experts]] for row in rows]

    if counts is None:
        miss_counts = data.get("miss_counts")
        if isinstance(miss_counts, list) and len(miss_counts) >= first_routed_layer + num_layers:
            rows = miss_counts[first_routed_layer:first_routed_layer + num_layers]
            counts = [[float(v) for v in row[:num_experts]] for row in rows]

    if counts is not None and weighted_knapsack:
        min_per_layer = min(12, hot_slots)
        max_per_layer = min(64, num_experts)
        alloc = [min_per_layer] * num_layers
        ranked_counts: list[list[tuple[float, int]]] = []
        probabilities: list[list[float]] = []
        for row in counts:
            total = max(sum(row), 1.0)
            pairs = sorted(((float(count), expert) for expert, count in enumerate(row)),
                           key=lambda item: (-item[0], item[1]))
            ranked_counts.append(pairs)
            probabilities.append([count / total for count, _ in pairs])

        remaining = (hot_slots - min_per_layer) * num_layers
        while remaining > 0:
            best_layer = -1
            best_gain = float("-inf")
            for layer in range(num_layers):
                if alloc[layer] >= max_per_layer:
                    continue
                gain = probabilities[layer][alloc[layer]]
                if gain > best_gain:
                    best_gain = gain
                    best_layer = layer
            if best_layer < 0:
                break
            alloc[best_layer] += 1
            remaining -= 1

        hit = 0.0
        for layer in range(num_layers):
            hit += sum(probabilities[layer][:alloc[layer]])
        hit = 100.0 * hit / max(num_layers, 1)
        print(f"[xflare-knapsack] slots min/avg/max={min(alloc)}/{sum(alloc) / max(num_layers, 1):.1f}/"
              f"{max(alloc)}, expected GPU hit={hit:.1f}%")
        return [[int(expert) for _, expert in ranked_counts[layer][:alloc[layer]]]
                for layer in range(num_layers)]

    if counts is not None:
        return [[int(expert) for _, expert in sorted(
            ((float(count), expert) for expert, count in enumerate(row)),
            key=lambda item: (-item[0], item[1]),
        )[:hot_slots]] for row in counts]

    if ranked is not None:
        return ranked

    return [list(default) for _ in range(num_layers)]


def prepare_rank_tp1(snapshot, config, *, progress=None, core_storage=None):
    """Prepare a single-GPU GLM-5.3 Core with the routed experts behind the mailbox."""
    install_prepared_routed_experts_hook()
    if core_storage is None:
        raise ValueError("XFlare TP1 preparation requires core_storage")
    if len(config.devices) != 1:
        raise ValueError(f"XFlare TP1 expects exactly 1 GPU, got {config.devices}")

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    capacity = torch.cuda.get_device_capability(device)
    if capacity == (10, 3):
        raise ValueError("XFlare SM120 TP1 path targets SM120/SM121 (b12x), not SM103")

    # One-rank process group: the collectives (vocabulary all-gather et al.) expect one even at TP1.
    import torch.distributed as dist

    started = False
    pg_dir = None
    if not dist.is_initialized():
        import tempfile

        pg_dir = tempfile.mkdtemp(prefix="xflare-pg-glm53-")
        dist.init_process_group("gloo", init_method=f"file://{pg_dir}/store",
                                rank=0, world_size=1)
        started = True

    model = ModelConfig.load(snapshot)
    routed_layers = model.layers - model.dense_layers
    use_mtp = getattr(config, "mtp", False)
    hybrid_num_layers = model.layers + (1 if use_mtp else 0)
    # Per-layer expert format: 1 = row NVFP4, 0 = b12x MXFP4. Native NVFP4 keeps the
    # checkpoint's block-16 E4M3 scales, so hot/staged experts match the XFW2 pool bytes.
    # The NextN/MTP layer stays BF16 in the checkpoint and is quantised on the fly into the
    # b12x layout, so it must keep code 0 even when every routed layer is native NVFP4.
    layer_formats = (
        (tuple(1 for _ in range(model.layers)) + ((0,) if use_mtp else ()))
        if getattr(config, "native_nvfp4", False)
        else ()
    )
    hybrid = HybridMoeConfig(
        num_layers=hybrid_num_layers,
        layer_formats=layer_formats,
        num_experts=model.experts,
        hidden_size=model.hidden,
        intermediate_size=model.moe_intermediate,
        top_k=model.top_k,
        hot_slots=config.hot_slots,
        host_mode=config.host_mode,
        stage_prefill=config.stage_prefill,
        stage_dma=config.stage_dma,
        stage_layer_end=None,
        # Row-layout (native NVFP4) experts run on the fast-tile kernel, so the b12x
        # workspace ceiling that forced 8192 for MXFP4 no longer applies.
        max_moe_chunk_tokens=16384 if layer_formats else 8192,
        dynamic_hot_swap=config.dynamic_hot_swap,
        cpushare_prefill=config.cpushare_prefill,
        activation="silu",
    )
    runtime = HybridMoeRuntime(hybrid, device=device, core_storage=core_storage)
    hot = load_glm_hot_expert_profile(
        config.hot_profile_path,
        num_layers=routed_layers,
        num_experts=model.experts,
        hot_slots=config.hot_slots,
        weighted_knapsack=config.weighted_knapsack,
        first_routed_layer=model.dense_layers,
    )
    if use_mtp:
        profile_layers = None
        if config.hot_profile_path is not None and Path(config.hot_profile_path).is_file():
            import json

            data = json.loads(Path(config.hot_profile_path).read_text())
            profile_layers = data.get("layers")
        if isinstance(profile_layers, list) and len(profile_layers) > model.layers:
            mtp_hot = [int(e) for e in profile_layers[model.layers][:config.hot_slots]]
        else:
            mtp_hot = list(range(min(config.hot_slots, model.experts)))
        hot.append(mtp_hot)
    glm_weights.install_hybrid_experts(runtime, hot_ids=hot)
    try:
        return glm_bootstrap.prepare_rank(snapshot, config, rank=0, group=None,
                                         progress=progress, core_storage=core_storage)
    finally:
        glm_weights.install_hybrid_experts(None, hot_ids=[])
        if started:
            dist.destroy_process_group()
        if pg_dir is not None:
            import shutil

            shutil.rmtree(pg_dir, ignore_errors=True)
