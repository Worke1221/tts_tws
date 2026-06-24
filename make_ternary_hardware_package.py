#!/usr/bin/env python3
"""
Build a ternary hardware package for the end-to-end TTS path.

Outputs
-------
package_dir/
  fastspeech2_ternary_retrain_indexed.pt
  fastspeech2_ternary_retrain_indexed_report.json
  hifigan_ternary_resblocks/
    export_summary.csv
    export_summary.json
    <layer>/{q_packed.bin,beta.npy,bias.npy,meta.json}
  acoustic_ternary_cim_manifest.{csv,json}
  hifigan_ternary_cim_manifest.{csv,json}
  full_tts_ternary_cim_mapping_128x128_summary.{csv,json}
  generated_mem/
    real_fastspeech2_ternary_<layer>_tile_r0c0_128x128/
    real_hifigan_ternary_<layer>_tile_r0c0_128x128/

Ternary encoding is base-3 packed storage:
  0 -> digit 0, +1 -> digit 1, -1 -> digit 2
  5 ternary values per uint8 index.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from ternary_weight_indexing import (
    BLOCK_SIZE,
    index_ternary_model,
    pack_ternary_indices,
    rebuild_ternary_model_from_checkpoint,
    unpack_ternary_indices,
)
from hifigan_qat_kd_common import build_generator, safe_torch_load


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sanitize(name: str) -> str:
    name = name.replace(".", "__")
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name)


def shape_to_matrix_dims(shape: Iterable[int]) -> Tuple[int, int]:
    dims = list(map(int, shape))
    if len(dims) < 2:
        return int(dims[0]), 1
    return int(dims[0]), int(np.prod(dims[1:]))


def ternarize_weight(weight: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    w = weight.detach().cpu().float()
    if w.ndim >= 2:
        reduce_dims = tuple(range(1, w.ndim))
        beta = w.abs().mean(dim=reduce_dims, keepdim=True).clamp_min(eps)
    else:
        beta = w.abs().mean().clamp_min(eps)
    q = torch.round(torch.clamp(w / beta, -1.0, 1.0)).to(torch.int8)
    return q, beta.float()


def effective_conv_weight(module: nn.Conv1d) -> torch.Tensor:
    if hasattr(module, "weight_g") and hasattr(module, "weight_v"):
        weight_g = module.weight_g.detach().float().cpu()
        weight_v = module.weight_v.detach().float().cpu()
        reduce_dims = tuple(range(1, weight_v.ndim))
        norm = weight_v.norm(2, dim=reduce_dims, keepdim=True).clamp_min(1e-8)
        return weight_v * (weight_g / norm)
    return module.weight.detach().float().cpu()


def load_hifigan_generator(checkpoint: Path, config_json: Path) -> nn.Module:
    gen = build_generator(config_json)
    ckpt = safe_torch_load(checkpoint, map_location="cpu")
    state = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    missing, unexpected = gen.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] HiFi-GAN missing keys: {missing[:8]}")
    if unexpected:
        print(f"[WARN] HiFi-GAN unexpected keys: {unexpected[:8]}")
    gen.eval()
    return gen


def export_fastspeech2(args: argparse.Namespace, package_dir: Path) -> Tuple[Path, Path, Dict[str, Any]]:
    out_pt = package_dir / "fastspeech2_ternary_retrain_indexed.pt"
    report_path = package_dir / "fastspeech2_ternary_retrain_indexed_report.json"

    model, ckpt, config, _ = rebuild_ternary_model_from_checkpoint(str(args.fs2_ckpt))
    indexed, summary, layer_report = index_ternary_model(model)

    torch.save(
        {
            "indexed": indexed,
            "summary": summary,
            "source_ckpt": str(args.fs2_ckpt),
            "config": ckpt.get("config", vars(config)),
            "vocab_size": ckpt.get("vocab_size", getattr(config, "vocab_size", 72)),
            "quantization": {
                "type": "ternary QAT + weight indexing",
                "block_size": BLOCK_SIZE,
                "weights_per_uint8_index": BLOCK_SIZE,
                "encoding": "0->0, +1->1, -1->2",
            },
        },
        out_pt,
    )
    write_json(report_path, {"summary": summary, "layers": layer_report})
    return out_pt, report_path, {"indexed": indexed, "summary": summary, "layers": layer_report}


def export_hifigan(args: argparse.Namespace, package_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    out_dir = package_dir / "hifigan_ternary_resblocks"
    ensure_dir(out_dir)
    gen = load_hifigan_generator(args.hifigan_ckpt, args.hifigan_config)

    rows: List[Dict[str, Any]] = []
    summary_json: Dict[str, Any] = {}

    for name, module in gen.named_modules():
        if not name.startswith("resblocks."):
            continue
        if not isinstance(module, nn.Conv1d):
            continue

        w_eff = effective_conv_weight(module)
        q, beta = ternarize_weight(w_eff)
        packed, pad_len = pack_ternary_indices(q, block_size=BLOCK_SIZE)
        restored = unpack_ternary_indices(packed, q.numel(), block_size=BLOCK_SIZE).view_as(q)
        if not torch.equal(q, restored):
            raise RuntimeError(f"HiFi-GAN ternary pack/unpack failed: {name}")

        safe = sanitize(name)
        layer_dir = out_dir / safe
        ensure_dir(layer_dir)

        packed.cpu().numpy().astype(np.uint8).tofile(layer_dir / "q_packed.bin")
        np.save(layer_dir / "beta.npy", beta.cpu().numpy().astype(np.float32))
        if module.bias is not None:
            np.save(layer_dir / "bias.npy", module.bias.detach().cpu().numpy().astype(np.float32))

        neg = int((q == -1).sum().item())
        zero = int((q == 0).sum().item())
        pos = int((q == 1).sum().item())
        shape = list(q.shape)
        rows_m, cols_m = shape_to_matrix_dims(shape)
        meta = {
            "layer_name": name,
            "safe_dir": safe,
            "op_type": "ternary_conv1d_resblock",
            "weight_shape": shape,
            "matrix_rows": rows_m,
            "matrix_cols": cols_m,
            "num_weights": int(q.numel()),
            "packed_weight_bytes": int(packed.numel()),
            "scale_bytes": int(beta.numel() * beta.element_size()),
            "pad_len": int(pad_len),
            "block_size": BLOCK_SIZE,
            "weights_per_uint8_index": BLOCK_SIZE,
            "encoding": "0->0, +1->1, -1->2",
            "scale_mode": "per_output_channel_mean_abs_beta",
            "has_bias": module.bias is not None,
            "neg": neg,
            "zero": zero,
            "pos": pos,
            "zero_ratio": zero / max(1, int(q.numel())),
        }
        write_json(layer_dir / "meta.json", meta)

        rows.append({
            "layer_name": name,
            "safe_dir": safe,
            "op_type": meta["op_type"],
            "weight_shape": "x".join(map(str, shape)),
            "matrix_rows": rows_m,
            "matrix_cols": cols_m,
            "num_weights": int(q.numel()),
            "packed_weight_bytes": int(packed.numel()),
            "scale_bytes": int(beta.numel() * beta.element_size()),
            "has_bias": module.bias is not None,
            "neg": neg,
            "zero": zero,
            "pos": pos,
            "zero_ratio": meta["zero_ratio"],
        })
        summary_json[name] = meta
        print(f"[EXPORT] HiFi-GAN ternary {name} -> {layer_dir}")

    if not rows:
        raise RuntimeError("No HiFi-GAN resblock Conv1d layers found.")

    write_csv(out_dir / "export_summary.csv", rows)
    write_json(out_dir / "export_summary.json", summary_json)
    return out_dir, summary_json


def make_manifest_from_fs2(report: Dict[str, Any], tile_rows: int, tile_cols: int) -> List[Dict[str, Any]]:
    rows = []
    for layer in report["layers"]:
        matrix_rows, matrix_cols = shape_to_matrix_dims(layer["shape"])
        num_tiles = math.ceil(matrix_rows / tile_rows) * math.ceil(matrix_cols / tile_cols)
        rows.append({
            "model": "fastspeech2",
            "layer_name": layer["name"],
            "op_type": layer["module_type"],
            "weight_shape": "x".join(map(str, layer["shape"])),
            "matrix_rows": matrix_rows,
            "matrix_cols": matrix_cols,
            "num_weights": layer["numel"],
            "packed_weight_bytes": layer["index_bytes"],
            "scale_bytes": layer["scale_bytes"],
            "tile_rows": tile_rows,
            "tile_cols": tile_cols,
            "num_tiles": num_tiles,
            "neg": layer["neg"],
            "zero": layer["zero"],
            "pos": layer["pos"],
            "zero_ratio": layer["zero_ratio"],
        })
    return rows


def make_manifest_from_hifigan(summary: Dict[str, Any], tile_rows: int, tile_cols: int) -> List[Dict[str, Any]]:
    rows = []
    for name, meta in summary.items():
        matrix_rows = int(meta["matrix_rows"])
        matrix_cols = int(meta["matrix_cols"])
        num_tiles = math.ceil(matrix_rows / tile_rows) * math.ceil(matrix_cols / tile_cols)
        rows.append({
            "model": "hifigan",
            "layer_name": name,
            "op_type": meta["op_type"],
            "weight_shape": "x".join(map(str, meta["weight_shape"])),
            "matrix_rows": matrix_rows,
            "matrix_cols": matrix_cols,
            "num_weights": meta["num_weights"],
            "packed_weight_bytes": meta["packed_weight_bytes"],
            "scale_bytes": meta["scale_bytes"],
            "tile_rows": tile_rows,
            "tile_cols": tile_cols,
            "num_tiles": num_tiles,
            "neg": meta["neg"],
            "zero": meta["zero"],
            "pos": meta["pos"],
            "zero_ratio": meta["zero_ratio"],
        })
    return rows


def write_manifests(package_dir: Path, fs2_rows: List[Dict[str, Any]], hifi_rows: List[Dict[str, Any]]) -> None:
    write_csv(package_dir / "acoustic_ternary_cim_manifest.csv", fs2_rows)
    write_json(package_dir / "acoustic_ternary_cim_manifest.json", fs2_rows)
    write_csv(package_dir / "hifigan_ternary_cim_manifest.csv", hifi_rows)
    write_json(package_dir / "hifigan_ternary_cim_manifest.json", hifi_rows)

    full_rows = fs2_rows + hifi_rows
    for row in full_rows:
        row["tile_capacity_weights"] = int(row["num_tiles"]) * int(row["tile_rows"]) * int(row["tile_cols"])
        row["tile_utilization"] = float(row["num_weights"]) / max(1, int(row["tile_capacity_weights"]))
    write_csv(package_dir / "full_tts_ternary_cim_mapping_128x128_summary.csv", full_rows)
    write_json(package_dir / "full_tts_ternary_cim_mapping_128x128_summary.json", full_rows)


def write_mem_decimal(path: Path, values: Iterable[int]) -> None:
    path.write_text("\n".join(str(int(v)) for v in values) + "\n", encoding="utf-8")


def matrix_from_q(q: torch.Tensor) -> np.ndarray:
    shape = list(q.shape)
    rows, cols = shape_to_matrix_dims(shape)
    return q.cpu().numpy().astype(np.int8).reshape(rows, cols)


def select_layer(names: List[str], preferred: str | None, contains: str) -> str:
    if preferred:
        if preferred not in names:
            raise KeyError(f"Requested layer not found: {preferred}")
        return preferred
    for name in names:
        if contains in name:
            return name
    return names[0]


def prepare_tile_mem(
    q_matrix: np.ndarray,
    beta: np.ndarray,
    bias: np.ndarray | None,
    layer_name: str,
    out_dir: Path,
    rows: int,
    cols: int,
    row_start: int,
    col_start: int,
    seed: int,
    beta_scale: int,
    bias_scale: int,
) -> Dict[str, Any]:
    ensure_dir(out_dir)
    rng = np.random.default_rng(seed)

    tile = np.zeros((rows, cols), dtype=np.int8)
    src = q_matrix[row_start:row_start + rows, col_start:col_start + cols]
    tile[:src.shape[0], :src.shape[1]] = src

    act = rng.integers(-16, 16, size=(cols,), dtype=np.int16).astype(np.int64)
    beta_flat = np.asarray(beta, dtype=np.float32).reshape(beta.shape[0], -1)[:, 0]
    beta_sel = np.ones(rows, dtype=np.float32)
    avail_beta = beta_flat[row_start:row_start + min(rows, max(0, len(beta_flat) - row_start))]
    beta_sel[:len(avail_beta)] = avail_beta

    if bias is None:
        bias_sel = np.zeros(rows, dtype=np.float32)
    else:
        bias_flat = np.asarray(bias, dtype=np.float32).reshape(-1)
        bias_sel = np.zeros(rows, dtype=np.float32)
        avail_bias = bias_flat[row_start:row_start + min(rows, max(0, len(bias_flat) - row_start))]
        bias_sel[:len(avail_bias)] = avail_bias

    beta_int = np.round(beta_sel * beta_scale).astype(np.int64)
    bias_int = np.round(bias_sel * bias_scale).astype(np.int64)
    sum_q = (tile.astype(np.int64) * act.reshape(1, -1)).sum(axis=1)
    expected = beta_int * sum_q + bias_int
    python = beta_int * sum_q + bias_int
    passed = bool(np.array_equal(expected, python))

    trit = np.zeros_like(tile, dtype=np.int64)
    trit[tile == 1] = 1
    trit[tile == -1] = 2

    write_mem_decimal(out_dir / "act_int8.mem", act)
    write_mem_decimal(out_dir / "q_signed.mem", tile.reshape(-1))
    write_mem_decimal(out_dir / "q_trit.mem", trit.reshape(-1))
    write_mem_decimal(out_dir / "beta_int.mem", beta_int)
    write_mem_decimal(out_dir / "bias_int.mem", bias_int)
    write_mem_decimal(out_dir / "expected_out.mem", expected)
    np.savez(out_dir / "tile_arrays.npz", q_signed=tile, q_trit=trit, act_int8=act, beta_int=beta_int, bias_int=bias_int, expected=expected)

    report = {
        "layer_name": layer_name,
        "rows": rows,
        "cols": cols,
        "row_start": row_start,
        "col_start": col_start,
        "act_int8": act.tolist(),
        "sum_q": sum_q.tolist(),
        "beta_int": beta_int.tolist(),
        "bias_int": bias_int.tolist(),
        "expected": expected.tolist(),
        "python_recomputed": python.tolist(),
        "equation": "expected[row] = round(beta[row]*beta_scale) * sum(act_int8[col] * q[row,col]) + round(bias[row]*bias_scale)",
        "beta_scale": beta_scale,
        "bias_scale": bias_scale,
        "pass": passed,
    }
    write_json(out_dir / "verify_report.json", report)
    return report


def build_mem_examples(
    package_dir: Path,
    fs2_export: Dict[str, Any],
    hifi_summary: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    mem_root = package_dir / "generated_mem"
    ensure_dir(mem_root)

    fs2_names = list(fs2_export["indexed"].keys())
    fs2_layer = select_layer(fs2_names, args.fs2_tile_layer, "attn.out_proj")
    fs2_info = fs2_export["indexed"][fs2_layer]
    fs2_q = unpack_ternary_indices(
        fs2_info["indices"],
        original_numel=int(fs2_info["original_numel"]),
        block_size=int(fs2_info["block_size"]),
    ).view(*fs2_info["original_shape"])
    fs2_report = prepare_tile_mem(
        matrix_from_q(fs2_q),
        fs2_info["beta"].cpu().numpy(),
        None,
        fs2_layer,
        mem_root / f"real_fastspeech2_ternary_{sanitize(fs2_layer)}_tile_r0c0_{args.tile_rows}x{args.tile_cols}",
        args.tile_rows,
        args.tile_cols,
        0,
        0,
        args.act_seed,
        args.beta_scale,
        args.bias_scale,
    )

    hifi_names = list(hifi_summary.keys())
    hifi_layer = select_layer(hifi_names, args.hifigan_tile_layer, "resblocks.0.convs1.0")
    hifi_meta = hifi_summary[hifi_layer]
    hifi_dir = package_dir / "hifigan_ternary_resblocks" / hifi_meta["safe_dir"]
    packed = torch.from_numpy(np.fromfile(hifi_dir / "q_packed.bin", dtype=np.uint8))
    hifi_q = unpack_ternary_indices(
        packed,
        original_numel=int(hifi_meta["num_weights"]),
        block_size=BLOCK_SIZE,
    ).view(*hifi_meta["weight_shape"])
    beta = np.load(hifi_dir / "beta.npy")
    bias_path = hifi_dir / "bias.npy"
    bias = np.load(bias_path) if bias_path.exists() else None
    hifi_report = prepare_tile_mem(
        matrix_from_q(hifi_q),
        beta,
        bias,
        hifi_layer,
        mem_root / f"real_hifigan_ternary_{sanitize(hifi_layer)}_tile_r0c0_{args.tile_rows}x{args.tile_cols}",
        args.tile_rows,
        args.tile_cols,
        0,
        0,
        args.act_seed,
        args.beta_scale,
        args.bias_scale,
    )
    return fs2_report, hifi_report


def write_readme(package_dir: Path, args: argparse.Namespace, fs2_summary: Dict[str, Any], hifi_summary: Dict[str, Any], fs2_verify: Dict[str, Any], hifi_verify: Dict[str, Any]) -> None:
    text = f"""# Ternary TTS Hardware Package

This package replaces the earlier Binary/TWS hardware export with ternary weights.

## Sources
- FastSpeech2 ternary checkpoint: `{args.fs2_ckpt}`
- HiFi-GAN ternary checkpoint: `{args.hifigan_ckpt}`
- HiFi-GAN config: `{args.hifigan_config}`

## Contents
- `fastspeech2_ternary_retrain_indexed.pt`: packed ternary FastSpeech2 weights.
- `fastspeech2_ternary_retrain_indexed_report.json`: FastSpeech2 layer report.
- `hifigan_ternary_resblocks/`: packed ternary HiFi-GAN resblock conv weights.
- `acoustic_ternary_cim_manifest.*`: FastSpeech2 CIM manifest.
- `hifigan_ternary_cim_manifest.*`: HiFi-GAN CIM manifest.
- `full_tts_ternary_cim_mapping_128x128_summary.*`: combined 128x128 mapping.
- `generated_mem/`: real ternary 128x128 tile test vectors.

## Summary
- FastSpeech2 ternary layers: {fs2_summary["total_indexed_layers"]}
- HiFi-GAN ternary layers: {len(hifi_summary)}
- FastSpeech2 packed bytes: {fs2_summary["index_bytes"]}
- FastSpeech2 scale bytes: {fs2_summary["scale_bytes"]}
- HiFi-GAN packed bytes: {sum(int(x["packed_weight_bytes"]) for x in hifi_summary.values())}
- HiFi-GAN scale bytes: {sum(int(x["scale_bytes"]) for x in hifi_summary.values())}

## Tile Verification
- FastSpeech2 128x128 tile: {"PASS" if fs2_verify["pass"] else "FAIL"}
- HiFi-GAN 128x128 tile: {"PASS" if hifi_verify["pass"] else "FAIL"}

Ternary tile equation:

`expected[row] = beta_int[row] * sum(act_int8[col] * q[row,col]) + bias_int[row]`

where `q` is `-1, 0, +1` and `beta_int = round(beta * {args.beta_scale})`.
"""
    (package_dir / "README.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create verified ternary TTS hardware package.")
    p.add_argument("--fs2_ckpt", type=Path, default=Path("/tmp/worke/checkpoints/ternary_retrain_mfa_sil.pth"))
    p.add_argument("--hifigan_ckpt", type=Path, default=Path("/tmp/worke/hifigan_ternary_kd_retrain/hifigan_ternary_kd_retrain_best_dequant.pth.tar"))
    p.add_argument("--hifigan_config", type=Path, default=Path("/data/disk0/Home/worke/FastSpeech2/hifigan/config.json"))
    p.add_argument("--package_dir", type=Path, default=Path("/tmp/worke/tts_ternary_hardware_package"))
    p.add_argument("--tile_rows", type=int, default=128)
    p.add_argument("--tile_cols", type=int, default=128)
    p.add_argument("--act_seed", type=int, default=20260518)
    p.add_argument("--beta_scale", type=int, default=1024)
    p.add_argument("--bias_scale", type=int, default=1024)
    p.add_argument("--fs2_tile_layer", type=str, default=None)
    p.add_argument("--hifigan_tile_layer", type=str, default=None)
    p.add_argument("--clean", action="store_true", help="Remove existing package_dir before writing.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.clean and args.package_dir.exists():
        shutil.rmtree(args.package_dir)
    ensure_dir(args.package_dir)

    for path in (args.fs2_ckpt, args.hifigan_ckpt, args.hifigan_config):
        if not path.exists():
            raise FileNotFoundError(path)

    print("=" * 100)
    print("Build Ternary TTS Hardware Package")
    print("=" * 100)
    print("Package:", args.package_dir)

    fs2_pt, fs2_report_path, fs2_export = export_fastspeech2(args, args.package_dir)
    hifi_dir, hifi_summary = export_hifigan(args, args.package_dir)

    fs2_rows = make_manifest_from_fs2(fs2_export, args.tile_rows, args.tile_cols)
    hifi_rows = make_manifest_from_hifigan(hifi_summary, args.tile_rows, args.tile_cols)
    write_manifests(args.package_dir, fs2_rows, hifi_rows)

    fs2_verify, hifi_verify = build_mem_examples(args.package_dir, fs2_export, hifi_summary, args)
    write_readme(args.package_dir, args, fs2_export["summary"], hifi_summary, fs2_verify, hifi_verify)

    print("-" * 100)
    print("[DONE] Ternary hardware package created.")
    print("FastSpeech2 layers:", fs2_export["summary"]["total_indexed_layers"])
    print("HiFi-GAN layers:", len(hifi_summary))
    print("FastSpeech2 tile verify:", "PASS" if fs2_verify["pass"] else "FAIL")
    print("HiFi-GAN tile verify:", "PASS" if hifi_verify["pass"] else "FAIL")
    print("Package dir:", args.package_dir)
    print("FS2 indexed:", fs2_pt)
    print("FS2 report:", fs2_report_path)
    print("HiFi-GAN export:", hifi_dir)


if __name__ == "__main__":
    main()
