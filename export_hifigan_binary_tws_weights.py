#!/usr/bin/env python3
"""
Export deployable Binary/TWS weights from a trained quantized HiFi-GAN student.

Inputs
------
- HiFi-GAN config JSON
- Trained checkpoint created by train_hifigan_binary_tws_kd.py

Outputs
-------
output_dir/
  export_summary.csv
  export_summary.json
  <safe_layer_name>/
    b1_packed.bin
    b2_packed.bin
    alpha1.npy
    alpha2.npy
    bias.npy                 [if bias exists]
    meta.json

Packing
-------
Binary signs are packed as bits:
    +1 -> 1
    -1 -> 0

The exported bits represent the two binary bases used by:
    W_eff = alpha1 * B1 + alpha2 * B2
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from quant_layers_hifigan_binary_tws import (
    replace_hifigan_layers_with_binary_tws,
    iter_tws_layers,
    BinaryTWSConv1d,
    BinaryTWSConvTranspose1d,
)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_torch_load(path: str | Path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}


def extract_generator_state(ckpt: Dict) -> Dict[str, torch.Tensor]:
    for key in ("generator", "state_dict", "model", "net_g"):
        state = ckpt.get(key)
        if isinstance(state, dict):
            return strip_module_prefix(state)
    return strip_module_prefix(ckpt)


def sanitize_layer_name(name: str) -> str:
    name = name.replace(".", "__")
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name)
    return name


def pack_sign_tensor(sign_tensor: torch.Tensor) -> np.ndarray:
    """
    +1 -> bit 1
    -1 -> bit 0
    """
    flat = sign_tensor.detach().cpu().reshape(-1)
    bits = (flat > 0).to(torch.uint8).numpy()
    return np.packbits(bits, bitorder="little")


def write_bin(path: Path, array: np.ndarray) -> None:
    array.astype(np.uint8).tofile(path)


# ---------------------------------------------------------------------
# HiFi-GAN model loading
# ---------------------------------------------------------------------

def _try_build_generator_from_common_modules(config_dict: Dict) -> Optional[nn.Module]:
    class AttrDict(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__

    h = AttrDict(config_dict)
    candidates = [
        ("models", "Generator"),
        ("hifigan.models", "Generator"),
        ("vocoder.models", "Generator"),
        ("hifi_gan.models", "Generator"),
    ]
    for mod_name, cls_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            Generator = getattr(mod, cls_name)
            return Generator(h)
        except Exception:
            continue
    return None


def load_quantized_student(
    checkpoint_path: str | Path,
    config_json: str | Path,
    replace_mode: str,
    alpha_init: str,
    remove_weight_norm: bool = False,
) -> nn.Module:
    ckpt = safe_torch_load(checkpoint_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError("Expected checkpoint dictionary.")
    ckpt_args = ckpt.get("args", {})
    remove_weight_norm = remove_weight_norm or bool(ckpt_args.get("remove_weight_norm", False))

    config = load_json(config_json)
    gen = _try_build_generator_from_common_modules(config)
    if gen is None:
        raise ImportError(
            "Could not auto-import HiFi-GAN Generator. "
            "Edit this loader using your working mel_to_wav.py if necessary."
        )

    if remove_weight_norm and hasattr(gen, "remove_weight_norm"):
        try:
            gen.remove_weight_norm()
        except Exception as e:
            print(f"[WARN] remove_weight_norm() failed or was already removed: {e}")

    # Recreate same Binary/TWS structure BEFORE loading checkpoint.
    replacement = replace_hifigan_layers_with_binary_tws(
        gen, mode=replace_mode, alpha_init=alpha_init, learnable_alpha=True
    )
    print("[INFO] Recreated Binary/TWS structure:", replacement)

    state = extract_generator_state(ckpt)
    missing, unexpected = gen.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] Missing keys: {missing[:10]} ...")
    if unexpected:
        print(f"[WARN] Unexpected keys: {unexpected[:10]} ...")
    gen.eval()
    return gen


# ---------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------

def layer_metadata(name: str, layer: nn.Module) -> Dict:
    if isinstance(layer, BinaryTWSConv1d):
        op_type = "binary_tws_conv1d"
        weight_shape = list(layer.weight1_fp.shape)
        meta = {
            "layer_name": name,
            "op_type": op_type,
            "in_channels": layer.in_channels,
            "out_channels": layer.out_channels,
            "kernel_size": list(layer.kernel_size),
            "stride": list(layer.stride),
            "padding": list(layer.padding),
            "dilation": list(layer.dilation),
            "groups": layer.groups,
            "weight_shape": weight_shape,
            "binary_basis_count": 2,
            "bit_mapping": {"+1": 1, "-1": 0},
        }
    elif isinstance(layer, BinaryTWSConvTranspose1d):
        op_type = "binary_tws_convtranspose1d"
        weight_shape = list(layer.weight1_fp.shape)
        meta = {
            "layer_name": name,
            "op_type": op_type,
            "in_channels": layer.in_channels,
            "out_channels": layer.out_channels,
            "kernel_size": list(layer.kernel_size),
            "stride": list(layer.stride),
            "padding": list(layer.padding),
            "output_padding": list(layer.output_padding),
            "dilation": list(layer.dilation),
            "groups": layer.groups,
            "weight_shape": weight_shape,
            "binary_basis_count": 2,
            "bit_mapping": {"+1": 1, "-1": 0},
        }
    else:
        raise TypeError(f"Unsupported Binary/TWS layer type: {type(layer)}")

    meta["num_weights_per_basis"] = int(layer.weight1_fp.numel())
    meta["num_bits_total_two_bases"] = int(2 * layer.weight1_fp.numel())
    meta["alpha1"] = float(layer.alpha1.detach().cpu().item())
    meta["alpha2"] = float(layer.alpha2.detach().cpu().item())
    meta["has_bias"] = layer.bias is not None
    return meta


def export(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    ensure_dir(out)

    gen = load_quantized_student(
        args.checkpoint,
        args.config_json,
        replace_mode=args.replace_mode,
        alpha_init=args.alpha_init,
        remove_weight_norm=args.remove_weight_norm,
    )

    summary_rows: List[Dict] = []
    summary_json: Dict[str, Dict] = {}

    for name, layer in iter_tws_layers(gen):
        safe_name = sanitize_layer_name(name)
        layer_dir = out / safe_name
        ensure_dir(layer_dir)

        b1, b2 = layer.hard_binary_signs()
        p1 = pack_sign_tensor(b1)
        p2 = pack_sign_tensor(b2)

        write_bin(layer_dir / "b1_packed.bin", p1)
        write_bin(layer_dir / "b2_packed.bin", p2)

        np.save(layer_dir / "alpha1.npy", np.array([float(layer.alpha1.detach().cpu().item())], dtype=np.float32))
        np.save(layer_dir / "alpha2.npy", np.array([float(layer.alpha2.detach().cpu().item())], dtype=np.float32))

        if layer.bias is not None:
            np.save(layer_dir / "bias.npy", layer.bias.detach().cpu().numpy().astype(np.float32))

        meta = layer_metadata(name, layer)
        meta["packed_b1_bytes"] = int(p1.nbytes)
        meta["packed_b2_bytes"] = int(p2.nbytes)
        meta["layer_dir"] = safe_name

        with open(layer_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        summary_json[name] = meta
        summary_rows.append({
            "layer_name": name,
            "safe_dir": safe_name,
            "op_type": meta["op_type"],
            "weight_shape": "x".join(map(str, meta["weight_shape"])),
            "num_weights_per_basis": meta["num_weights_per_basis"],
            "packed_b1_bytes": meta["packed_b1_bytes"],
            "packed_b2_bytes": meta["packed_b2_bytes"],
            "total_packed_weight_bytes": meta["packed_b1_bytes"] + meta["packed_b2_bytes"],
            "alpha1": meta["alpha1"],
            "alpha2": meta["alpha2"],
            "has_bias": meta["has_bias"],
        })

        print(f"[EXPORT] {name} -> {layer_dir}")

    if not summary_rows:
        raise RuntimeError("No Binary/TWS layers found to export. Check replace_mode and checkpoint.")

    csv_path = out / "export_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = out / "export_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    total_bytes = sum(r["total_packed_weight_bytes"] for r in summary_rows)
    print(f"[DONE] Exported {len(summary_rows)} Binary/TWS layers.")
    print(f"[DONE] Total packed Binary/TWS vocoder weight bytes: {total_bytes:,}")
    print(f"[DONE] CSV:  {csv_path}")
    print(f"[DONE] JSON: {json_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Binary/TWS HiFi-GAN packed weights")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--config_json", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="deploy_hifigan_binary_tws")
    p.add_argument("--replace_mode", type=str, default="resblocks",
                   choices=["resblocks", "all_conv1d_except_post", "all_conv1d", "ups_transpose", "resblocks_plus_ups"])
    p.add_argument("--alpha_init", type=str, default="mean_abs_half",
                   choices=["mean_abs_half", "mean_abs", "unit"])
    p.add_argument(
        "--remove_weight_norm",
        action="store_true",
        help="Use if the trained checkpoint was saved after HiFi-GAN weight norm removal",
    )
    return p.parse_args()


if __name__ == "__main__":
    export(parse_args())
