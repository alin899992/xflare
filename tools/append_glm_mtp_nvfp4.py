#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""Append the GLM-5.3 Layer-78 NextN experts to an XFW2 NVFP4 pool.

``xflare_pack_glm --format nvfp4`` writes the 75 routed layers.  The MTP layer
stays BF16 in the checkpoint, so this tool quantizes its experts to MXFP4 and
appends one mixed-format layer (XFW2 supports per-layer formats and strides).
The 4.78 GiB layer is the only part of the pool that is re-encoded.

Usage::

    python tools/append_glm_mtp_nvfp4.py --model-dir <ckpt> --pool-dir <pool>
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

LAYER = 78
EXPECTED_FORMAT = "XFW2"
# XFW header layout (repr(C), 8-byte aligned u64 tail).
HDR_NUM_LAYERS = 12
HDR_TOTAL_PAYLOAD = 80
EXT = 128  # XfwHeaderV2Ext offset
EXT_LAYER_FORMATS = EXT + 24
EXT_LAYER_STRIDE = EXT + 152
EXT_LAYER_GU = EXT + 664
EXT_LAYER_DN = EXT + 1176
EXT_LAYER_FILE_OFF = EXT + 1688


def _bf16(u16: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def _quantize(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """BF16 [rows, cols] -> MXFP4 packed uint8 + one UE8M0 scale per 32 columns."""
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    amax = np.abs(blocks).max(-1)
    nonzero = amax > 0
    exponent = np.ceil(np.log2(np.maximum(amax, 1e-38) / 6.0)).astype(np.int32)
    scale_byte = np.where(nonzero, np.clip(exponent + 127, 0, 254), 0).astype(np.uint8)
    scale = np.where(nonzero, np.exp2((scale_byte.astype(np.int32) - 127).astype(np.float32)), 0.0)
    x = np.where(nonzero[..., None], blocks / np.maximum(scale, 1e-38)[..., None], 0.0)
    mag = np.abs(x)
    code = sum((mag >= t).astype(np.uint8) for t in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0))
    nibble = np.where((x < 0) & (code != 0), code | 0x8, code).astype(np.uint8)
    packed = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).astype(np.uint8).reshape(rows, cols // 2)
    return packed, scale_byte.reshape(rows, cols // 32)


class _Shards:
    def __init__(self, model_dir: Path) -> None:
        index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.model_dir, self.index, self._cache = model_dir, index, {}

    def raw(self, name: str) -> np.ndarray:
        shard = self.index[name]
        if shard not in self._cache:
            with (self.model_dir / shard).open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(header_len))
            self._cache[shard] = (header, 8 + header_len)
        header, base = self._cache[shard]
        entry = header[name]
        begin, end = entry["data_offsets"]
        with (self.model_dir / shard).open("rb") as handle:
            handle.seek(base + begin)
            return np.frombuffer(handle.read(end - begin), dtype=np.uint16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--pool-dir", required=True, type=Path)
    parser.add_argument("--layer", type=int, default=LAYER)
    args = parser.parse_args()

    pool, shards = args.pool_dir, _Shards(args.model_dir)
    manifest = json.loads((pool / "manifest.json").read_text())
    if manifest["format"] != EXPECTED_FORMAT:
        raise SystemExit(f"{pool} is {manifest['format']}, expected {EXPECTED_FORMAT}")
    if manifest["num_layers"] != 78:
        raise SystemExit(f"{pool} already has {manifest['num_layers']} layers")
    experts, hidden, inter = manifest["num_experts"], manifest["hidden"], manifest["inter"]
    nodes, nv_stride = manifest["num_nodes"], manifest["expert_stride"]

    gate_up_row = (hidden // 32) * 2 + hidden
    down_row = inter // 32 + inter // 2
    inter_per_node, hidden_per_node = inter // nodes, hidden // nodes
    gu_bytes, dn_bytes = inter_per_node * gate_up_row, hidden_per_node * down_row
    stride = (gu_bytes + dn_bytes + 4095) & ~4095
    base = 4096 + args.layer * experts * nv_stride

    for node in range(nodes):
        with (pool / f"node{node}.xfw").open("r+b") as handle:
            for expert in range(experts):
                prefix = f"model.layers.{args.layer}.mlp.experts.{expert}"
                gate = _bf16(shards.raw(prefix + ".gate_proj.weight"), (inter, hidden))
                up = _bf16(shards.raw(prefix + ".up_proj.weight"), (inter, hidden))
                down = _bf16(shards.raw(prefix + ".down_proj.weight"), (hidden, inter))
                rows = np.arange(node * inter_per_node, (node + 1) * inter_per_node)
                drow = np.arange(node * hidden_per_node, (node + 1) * hidden_per_node)
                gp, gs = _quantize(gate[rows])
                upq, us = _quantize(up[rows])
                dp, ds = _quantize(down[drow])
                blocks = np.empty((inter_per_node, hidden // 32, 32), dtype=np.uint8)
                blocks[:, :, :16] = gp.reshape(inter_per_node, hidden // 32, 16)
                blocks[:, :, 16:] = upq.reshape(inter_per_node, hidden // 32, 16)
                gu = np.concatenate([gs, us, blocks.reshape(inter_per_node, hidden)], axis=1)
                record = np.concatenate([gu.reshape(-1), ds.reshape(-1), dp.reshape(-1)])
                handle.seek(base + expert * stride)
                handle.write(record.tobytes())
            handle.seek(0)
            page = bytearray(handle.read(4096))
            struct.pack_into("<I", page, HDR_NUM_LAYERS, args.layer + 1)
            struct.pack_into("<Q", page, HDR_TOTAL_PAYLOAD, args.layer * experts * nv_stride + experts * stride)
            struct.pack_into("<B", page, EXT_LAYER_FORMATS + args.layer, 0)  # MXFP4
            struct.pack_into("<I", page, EXT_LAYER_STRIDE + args.layer * 4, stride)
            struct.pack_into("<I", page, EXT_LAYER_GU + args.layer * 4, gu_bytes)
            struct.pack_into("<I", page, EXT_LAYER_DN + args.layer * 4, dn_bytes)
            struct.pack_into("<Q", page, EXT_LAYER_FILE_OFF + args.layer * 8, base)
            handle.seek(0)
            handle.write(page)
        print(f"[append_mtp] node{node}: layer {args.layer} written", flush=True)

    manifest["num_layers"] = args.layer + 1
    manifest["layer_formats"].append("mxfp4")
    (pool / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[append_mtp] DONE: {args.layer + 1} layers ({stride} B MXFP4 layer stride)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
