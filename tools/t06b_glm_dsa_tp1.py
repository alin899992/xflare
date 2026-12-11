#!/usr/bin/env python3
"""T0.6b (Project Hard Go/No-Go) & T0.7 (VRAM Accounting) for GLM-5.3-NVFP4:
Export a single-GPU SM120 TP1 GLM-5.3-NVFP4 (`glm_moe_dsa`) Core via Ignition
(Option A: standard b12x path, zero sm103_* kernels) and verify native export +
exact memory_report.

Usage:
  # Minimal fast Go/No-Go spike (S=4 hot slots, context=4096, prefill=512, no-dspark):
  python tools/t06b_glm_dsa_tp1.py --model /path/to/GLM-5.3-NVFP4 --mode spike

  # Full T0.7 VRAM accounting (S=24 hot slots, context=655360, prefill=32768, DSpark, c=2):
  python tools/t06b_glm_dsa_tp1.py --model /path/to/GLM-5.3-NVFP4 --mode full --hot-slots 24 --context 655360
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import torch
from ignition.cli.config import Configuration
from ignition.development import publisher as dev_publisher
from ignition.parameters import PromptLogprobsParameters, SpeculationParameters
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from xflare_recipes.glm_moe_dsa.recipe import GlmMoeDsaParameters as DeepSeek41Parameters, RECIPE
from xflare_recipes.common import load_hot_expert_profile, write_hot_init_manifest
from xflare_recipes.glm_dsa import XFlareGlmTP1Config as XFlareTP1Config, prepare_rank_tp1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("spike", "full"), default="spike")
    ap.add_argument("--model", required=True)
    ap.add_argument("--hot-slots", type=int, default=None)
    ap.add_argument("--hot-profile", default=None)
    ap.add_argument("--weighted-knapsack", action="store_true", help="Allocate variable per-layer hot slots via knapsack.layer_weights")
    ap.add_argument("--host-mode", choices=("stub", "mailbox"), default="stub")
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--prefill-chunk", type=int, default=None)
    ap.add_argument("--kv-pages", type=int, default=None)
    ap.add_argument("--max-active", type=int, default=None)
    ap.add_argument("--max-draft-tokens", type=int, default=3, help="Max MTP draft tokens per speculative step (default 3 -> widths 1..4)")
    ap.add_argument("--dspark", action="store_true", default=None)
    ap.add_argument("--no-dspark", dest="dspark", action="store_false")
    ap.add_argument("--export-dir", default="./exports/glm-dsa-mtp")
    ap.add_argument("--report-out", default="./exports/glm-dsa-mtp-report.json")
    ap.add_argument("--autotune-effort", choices=("off", "default"), default="off")
    ap.add_argument("--headroom-mib", type=int, default=512, help="Tuning VRAM headroom in MiB (512 MiB for TP1; _TUNING_GROWTH_BYTES=1 GiB is added on top)")
    ap.add_argument("--draft-head-quant", choices=("none", "nvfp4", "mxfp8"), default="none")
    ap.add_argument("--markov-head-quant", choices=("none", "nvfp4", "fp8"), default="none")
    ap.add_argument("--native-dense", action="store_true", help="Enable SM120 native FP8/MXFP8 dense activations")
    ap.add_argument("--mla-compute-mode", choices=("bf16", "auto"), default="bf16")
    ap.add_argument("--stage-prefill", action="store_true", help="Enable Phase 3 double-buffered GPU PCIe 5.0 H2D cold-expert streaming for T>=1024 prefill")
    ap.add_argument("--no-stage-dma", action="store_true", help="Disable ABI v6 direct Hardware Copy Engine DMA (fallback to legacy Mapped-Host slab)")
    ap.add_argument("--layer-major-prefill", action="store_true", help="Enable Phase 3.6 Option C Layer-Major superblock prefill for T>16384 (24K..64K)")
    ap.add_argument("--mtp-only", action="store_true", help="Skip duplicate -no-mtp graphs (saves ~1.5 GiB CUDA Graph driver VRAM + 2x faster capture)")
    ap.add_argument("--dynamic-hot-swap", action="store_true", help="Enable Phase 3.5 zero-cost inter-step async DMA dynamic GPU hot-slot swapping")
    ap.add_argument("--cpushare-prefill", action="store_true", help="Enable v2.3 zero-VRAM cooperative Prefill CPU-Share (offload last 2 cold tiles to 64 EPYC cores)")
    ap.add_argument("--native-nvfp4", action="store_true", help="Keep ModelOpt NVFP4 experts native (hot/staged) to match an XFW2 NVFP4 pool; no MXFP4 re-encode")
    ap.add_argument("--context-recall", action="store_true", help="Enable v2.3 100%% lossless GPU Context Recall (1M ring + 5/3-gram exact proposal override)")
    ap.add_argument("--vision", action="store_true", help="Enable native DeepSeek-V4.1 multimodal Vision encoder (ViT + aligner + image placeholder tokens)")
    ap.add_argument("--image-concurrency", type=int, default=None, help="Max concurrent in-flight image requests (default None -> min(4, max_active))")
    ap.add_argument("--prompt-logprobs", action="store_true", help="Capture scored_prefill graphs for exact prompt token NLL/PPL & top-k logprobs evaluation")
    ap.add_argument("--snapshot-budget-mib", type=int, default=4096, help="Continuation snapshot pool budget in MiB (default 4096; v2.2 Core-A uses 256)")
    ap.add_argument("--reserve-mib", type=int, default=1024, help="Exported server reserve_bytes in MiB (default 1024; v2.2 Core-A uses 512)")
    default_env_root = os.environ.get("XFLARE_ENV_ROOT", "/data/fast/nvme1/xflare-env")
    ap.add_argument("--staging-dir", default=str(Path(default_env_root) / "export-staging"), help="Temporary export staging directory (may reside on fast NVMe / Optane)")
    ap.add_argument("--skip-export", action="store_true", help="Only run prepare_rank_tp1 + memory_report")
    args = ap.parse_args()

    is_spike = args.mode == "spike"
    hot_slots = args.hot_slots if args.hot_slots is not None else (8 if is_spike else 60)
    context = args.context if args.context is not None else (4096 if is_spike else 524288)
    prefill_chunk = args.prefill_chunk if args.prefill_chunk is not None else (512 if is_spike else 4096)
    max_active = args.max_active if args.max_active is not None else (1 if is_spike else 4)
    use_dspark = args.dspark if args.dspark is not None else (not is_spike)

    env_root = Path(default_env_root)
    kernel_cache = env_root / "kernel-cache"
    core_cache = env_root / "core-cache"
    staging_dir = Path(args.staging_dir)
    for d in (kernel_cache, core_cache, staging_dir):
        d.mkdir(parents=True, exist_ok=True)

    spec = (
        SpeculationParameters(
            draft_tokens=args.max_draft_tokens,
            max_draft_tokens=args.max_draft_tokens,
            token_capacity=max(16, max_active * (args.max_draft_tokens + 1)),
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=32,
            mtp_only=bool(args.mtp_only or args.layer_major_prefill),
        )
        if use_dspark
        else None
    )
    draft_q = replace(
        RECIPE.parameters.draft_quantization,
        draft_head_quantization=None if args.draft_head_quant == "none" else args.draft_head_quant,
        markov_head_quantization=None if args.markov_head_quant == "none" else args.markov_head_quant,
    )
    params = replace(
        RECIPE.parameters,
        max_concurrency=max_active,
        prefill_chunk=prefill_chunk,
        speculation=spec,
        vision=(
            replace(RECIPE.parameters.vision, image_concurrency=args.image_concurrency)
            if args.vision
            else None
        ),
        prompt_logprobs=PromptLogprobsParameters(enabled=True) if args.prompt_logprobs else None,
        compile_workers=16,
        autotune_effort=args.autotune_effort,
        draft_quantization=draft_q,
        native_dense_activations=replace(RECIPE.parameters.native_dense_activations, enabled=args.native_dense),
    )
    cfg = XFlareTP1Config(
        parameters=params,
        devices=(0,),
        context=context,
        minimum_pages=8,
        kv_pages=args.kv_pages,
        kernel_cache=kernel_cache,
        retain_graphs=not args.skip_export,
        hot_slots=hot_slots,
        hot_profile_path=args.hot_profile if (args.hot_profile and Path(args.hot_profile).is_file()) else None,
        weighted_knapsack=args.weighted_knapsack,
        host_mode=args.host_mode,
        stage_prefill=args.stage_prefill,
        stage_dma=not args.no_stage_dma,
        layer_major_prefill=args.layer_major_prefill,
        dynamic_hot_swap=args.dynamic_hot_swap,
        cpushare_prefill=args.cpushare_prefill,
        context_recall=args.context_recall,
        snapshot_budget_bytes=args.snapshot_budget_mib << 20,
        headroom_bytes=args.headroom_mib << 20,
        include_vision=bool(args.vision),
        native_nvfp4=bool(args.native_nvfp4),
    )

    t0 = time.monotonic()
    print(
        f"[T0.6a] Starting SM120 TP1 prepare: mode={args.mode}, hot_slots={hot_slots}, "
        f"context={context}, prefill_chunk={prefill_chunk}, max_active={max_active}, dspark={use_dspark}",
        flush=True,
    )

    def progress(msg):
        print(f"  [{time.monotonic() - t0:6.1f}s] {msg}", flush=True)

    recorder = ModuleImages()
    torch.cuda.set_device(0)
    storage = CoreStorage(world=1, local_ranks=1)
    with recorder:
        with storage:
            prepared = prepare_rank_tp1(args.model, cfg, progress=progress, core_storage=storage)

    prep_s = round(time.monotonic() - t0, 2)
    report = dict(prepared.memory_report)
    report["prepare_elapsed_s"] = prep_s
    print(f"\n[T0.6a] PREPARE_OK in {prep_s}s!", flush=True)
    for k in (
        "weights_bytes", "kv_bytes", "continuation_bytes", "operator_scratch_bytes",
        "completion_output_bytes", "mapped_host_bytes", "allocated_bytes", "reserved_bytes",
        "free_device_bytes", "total_device_bytes", "graphs", "pages", "page_bytes",
    ):
        v = report.get(k)
        if isinstance(v, int) and k.endswith("_bytes"):
            print(f"  {k:26s} = {v / (1 << 30):7.3f} GiB ({v:,} B)", flush=True)
        else:
            print(f"  {k:26s} = {v}", flush=True)

    export_info = None
    if not args.skip_export:
        t_exp = time.monotonic()
        export_path = Path(args.export_dir)
        if export_path.exists():
            import shutil
            shutil.rmtree(export_path)
        configuration = Configuration.load(None)
        pub = dev_publisher(configuration)
        options = {
            "model_id": Path(args.model).name,
            "served_names": ["GLM-5.3"],
            "reserve_bytes": args.reserve_mib << 20,
            "queue_capacity": 4 * max_active,
            "frontend_workers": max_active,
            "max_body_bytes": 64 << 20,
            "context_hint": "XFlare SM120 TP1",
            "capacity_hint": "XFlare SM120 TP1",
        }
        with export_options(core_cache, kernel_cache=kernel_cache):
            with prepared:
                res = export_core(
                    prepared,
                    recorder,
                    storage,
                    export_path,
                    options=options,
                    publisher=pub,
                    progress=progress,
                    staging=staging_dir,
                    form="directory",
                )
        hot_ids_export = load_hot_expert_profile(
            cfg.hot_profile_path,
            num_layers=79,
            num_experts=256,
            hot_slots=hot_slots,
            weighted_knapsack=cfg.weighted_knapsack,
        )
        hot_manifest_p = write_hot_init_manifest(
            export_path,
            hot_ids_export,
            model_name=Path(args.model).name,
            layer_formats=["mxfp4"] * len(hot_ids_export),
        )
        exp_s = round(time.monotonic() - t_exp, 2)
        export_info = {
            "path": str(export_path),
            "entry_path": str(getattr(res, "entry_path", export_path)),
            "hot_init_manifest": str(hot_manifest_p),
            "elapsed_s": exp_s,
            "result": str(res),
        }
        print(f"[T0.6a] EXPORT_OK in {exp_s}s -> {export_path} ({export_info['entry_path']})", flush=True)
    else:
        prepared.close()
        for region in storage.host_regions:
            region.close()

    out_payload = {"mode": args.mode, "memory_report": report, "export": export_info, "status": "PASS"}
    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"[T0.6a] Saved report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
