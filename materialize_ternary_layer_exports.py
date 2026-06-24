#!/usr/bin/env python3
"""
Materialize ternary hardware exports into both useful layouts:

1. FastSpeech2 folder-per-layer export, matching the HiFi-GAN folder style.
2. HiFi-GAN single .pt packed export, matching the FastSpeech2 .pt style.

Run from tts_tws/tts:
  python materialize_ternary_layer_exports.py \
    --package_dir tts_ternary_hardware_package
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def sanitize(name: str) -> str:
    name = name.replace(".", "__")
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name)


def write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def export_fastspeech2_layer_folders(package_dir: Path) -> Path:
    src = package_dir / "fastspeech2_ternary_retrain_indexed.pt"
    if not src.exists():
        raise FileNotFoundError(src)

    obj = safe_torch_load(src)
    indexed: Dict[str, Dict[str, Any]] = obj["indexed"]
    out_dir = package_dir / "fastspeech2_ternary_layers"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict[str, Any]] = {}
    for name, layer in indexed.items():
        safe = sanitize(name)
        layer_dir = out_dir / safe
        layer_dir.mkdir(parents=True, exist_ok=True)

        indices = layer["indices"].detach().cpu().to(torch.uint8)
        beta = layer["beta"].detach().cpu().float()
        shape = list(map(int, layer["original_shape"]))
        numel = int(layer["original_numel"])
        pad_len = int(layer["pad_len"])
        block_size = int(layer["block_size"])

        indices.numpy().astype(np.uint8).tofile(layer_dir / "q_packed.bin")
        np.save(layer_dir / "beta.npy", beta.numpy().astype(np.float32))

        meta = {
            "layer_name": name,
            "safe_dir": safe,
            "model": "fastspeech2",
            "module_type": layer.get("module_type", "unknown"),
            "weight_shape": shape,
            "matrix_rows": int(shape[0]) if shape else 0,
            "matrix_cols": int(np.prod(shape[1:])) if len(shape) > 1 else 1,
            "num_weights": numel,
            "packed_weight_bytes": int(indices.numel()),
            "scale_bytes": int(beta.numel() * beta.element_size()),
            "pad_len": pad_len,
            "block_size": block_size,
            "weights_per_uint8_index": block_size,
            "encoding": "0->0, +1->1, -1->2",
            "scale_mode": "per_output_channel_mean_abs_beta",
            "has_bias": False,
            "source_pt": str(src),
        }
        write_json(layer_dir / "meta.json", meta)
        summary[name] = meta
        print(f"[FS2] {name} -> {layer_dir}")

    write_json(out_dir / "export_summary.json", summary)
    return out_dir


def pack_hifigan_layer_folders_to_pt(package_dir: Path) -> Path:
    src_dir = package_dir / "hifigan_ternary_resblocks"
    summary_path = src_dir / "export_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    with open(summary_path, "r", encoding="utf-8") as f:
        summary: Dict[str, Dict[str, Any]] = json.load(f)

    packed: Dict[str, Dict[str, Any]] = {}
    for name, meta in summary.items():
        layer_dir = src_dir / meta["safe_dir"]
        q_path = layer_dir / "q_packed.bin"
        beta_path = layer_dir / "beta.npy"
        bias_path = layer_dir / "bias.npy"
        if not q_path.exists() or not beta_path.exists():
            raise FileNotFoundError(layer_dir)

        packed[name] = {
            "indices": torch.from_numpy(np.fromfile(q_path, dtype=np.uint8).copy()),
            "beta": torch.from_numpy(np.load(beta_path).copy()).float(),
            "bias": torch.from_numpy(np.load(bias_path).copy()).float() if bias_path.exists() else None,
            "original_shape": list(map(int, meta["weight_shape"])),
            "original_numel": int(meta["num_weights"]),
            "pad_len": int(meta["pad_len"]),
            "block_size": int(meta["block_size"]),
            "module_type": meta["op_type"],
            "safe_dir": meta["safe_dir"],
            "encoding": "0->0, +1->1, -1->2",
        }
        print(f"[HIFIGAN] packed {name}")

    out_pt = package_dir / "hifigan_ternary_resblocks_indexed.pt"
    torch.save(
        {
            "indexed": packed,
            "summary": {
                "total_indexed_layers": len(packed),
                "index_bytes": sum(int(v["indices"].numel()) for v in packed.values()),
                "scale_bytes": sum(int(v["beta"].numel() * v["beta"].element_size()) for v in packed.values()),
                "has_bias": True,
                "block_size": 5,
                "weights_per_uint8_index": 5,
                "encoding": "0->0, +1->1, -1->2",
            },
            "source_dir": str(src_dir),
            "note": "Packed ternary HiFi-GAN resblock weights for hardware storage/reconstruction.",
        },
        out_pt,
    )
    return out_pt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--package_dir", type=Path, default=Path("tts_ternary_hardware_package"))
    args = p.parse_args()

    if not args.package_dir.exists():
        raise FileNotFoundError(args.package_dir)

    fs2_dir = export_fastspeech2_layer_folders(args.package_dir)
    hifigan_pt = pack_hifigan_layer_folders_to_pt(args.package_dir)

    print("-" * 80)
    print("[DONE] FastSpeech2 layer folders:", fs2_dir)
    print("[DONE] HiFi-GAN packed .pt:", hifigan_pt)


if __name__ == "__main__":
    main()
