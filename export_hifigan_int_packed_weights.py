#!/usr/bin/env python3
"""
Export packed INT8/INT4 HiFi-GAN weights from an existing checkpoint.

The output mirrors the deploy style used by the Binary/TWS and ternary
HiFi-GAN exporters:

output_dir/
  export_summary.csv
  export_summary.json
  hifigan_<quant>_packed.pt
  <safe_tensor_name>/
    qweight_packed.bin
    scale.npy
    bias.npy                 [for matching layer bias if present]
    meta.json

INT4 packing stores two signed values per byte using offset +8:
  signed [-8, 7] -> unsigned [0, 15], high nibble first.
INT8 stores one signed value per byte.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch


PROTECTED_PREFIXES = ("conv_pre", "ups.", "conv_post")


def safe_torch_load(path: str | Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}


def extract_state(ckpt) -> Tuple[Dict[str, torch.Tensor], str]:
    if isinstance(ckpt, dict):
        for key in (
            "student",
            "generator",
            "generator_int8",
            "generator_int4",
            "generator_int4_packed",
            "state_dict",
            "model",
            "net_g",
        ):
            state = ckpt.get(key)
            if isinstance(state, dict):
                return strip_module_prefix(state), key
    if isinstance(ckpt, dict):
        return strip_module_prefix(ckpt), "plain_state_dict"
    raise TypeError("Expected checkpoint/state_dict dictionary.")


def sanitize_name(name: str) -> str:
    name = name.replace(".", "__")
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name)


def is_protected(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in PROTECTED_PREFIXES)


def should_pack(name: str, value: torch.Tensor, include_protected: bool) -> bool:
    if not torch.is_tensor(value):
        return False
    if "weight" not in name or value.ndim < 2:
        return False
    if not value.is_floating_point() and value.dtype not in (torch.int8, torch.uint8):
        return False
    if not include_protected and is_protected(name):
        return False
    return True


def matching_bias_name(weight_name: str) -> str | None:
    if weight_name.endswith(".weight_v"):
        return weight_name[: -len(".weight_v")] + ".bias"
    if weight_name.endswith(".weight"):
        return weight_name[: -len(".weight")] + ".bias"
    return None


def quantize_per_output_channel(weight: torch.Tensor, bits: int):
    w = weight.detach().cpu().float()
    reduce_dims = tuple(range(1, w.ndim))
    max_abs = w.abs().amax(dim=reduce_dims, keepdim=True)
    qmax = 127 if bits == 8 else 7
    qmin = -128 if bits == 8 else -8
    scale = torch.where(max_abs > 0, max_abs / float(qmax), torch.ones_like(max_abs)).float()
    q = torch.clamp(torch.round(w / scale), qmin, qmax).to(torch.int8)
    return q, scale


def find_saved_scale(ckpt, name: str):
    if not isinstance(ckpt, dict):
        return None
    scales = ckpt.get("scales")
    if not isinstance(scales, dict):
        return None
    return scales.get(f"{name}_scale") or scales.get(name)


def pack_int4_signed(q: torch.Tensor) -> torch.Tensor:
    q16 = q.contiguous().view(-1).to(torch.int16)
    q16 = torch.clamp(q16, -8, 7)
    u = (q16 + 8).to(torch.uint8)
    original_numel = int(u.numel())
    if original_numel % 2:
        u = torch.cat([u, torch.zeros(1, dtype=torch.uint8)])
    return ((u[0::2] << 4) | u[1::2]).contiguous()


def pack_quantized(q: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 8:
        return q.contiguous().view(-1).to(torch.int8)
    if bits == 4:
        return pack_int4_signed(q)
    raise ValueError(f"Unsupported bits: {bits}")


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().contiguous().numpy()


def iter_packable(state: Dict[str, torch.Tensor], include_protected: bool) -> Iterable[Tuple[str, torch.Tensor]]:
    for name, value in state.items():
        if should_pack(name, value, include_protected):
            yield name, value


def export(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = safe_torch_load(args.checkpoint)
    state, state_key = extract_state(ckpt)

    bits = int(args.bits)
    quant_name = f"int{bits}"
    packed_layers = {}
    summary_rows = []
    summary_json = {}
    original_weight_bytes = 0
    packed_weight_bytes = 0
    aux_bytes = 0

    for name, weight in iter_packable(state, args.include_protected):
        saved_scale = find_saved_scale(ckpt, name)
        if weight.is_floating_point():
            q, scale = quantize_per_output_channel(weight, bits)
        else:
            q = weight.detach().cpu().to(torch.int8)
            scale = (
                saved_scale.detach().cpu().float()
                if torch.is_tensor(saved_scale)
                else torch.ones((), dtype=torch.float32)
            )
        packed = pack_quantized(q, bits)

        safe_name = sanitize_name(name)
        layer_dir = out_dir / safe_name
        layer_dir.mkdir(parents=True, exist_ok=True)

        packed_np = tensor_to_numpy(packed)
        scale_np = tensor_to_numpy(scale.float())
        packed_np.tofile(layer_dir / "qweight_packed.bin")
        np.save(layer_dir / "scale.npy", scale_np.astype(np.float32))

        bias_name = matching_bias_name(name)
        has_bias = bool(bias_name and bias_name in state and torch.is_tensor(state[bias_name]))
        bias_bytes = 0
        if has_bias:
            bias_np = tensor_to_numpy(state[bias_name].float())
            np.save(layer_dir / "bias.npy", bias_np.astype(np.float32))
            bias_bytes = int(bias_np.nbytes)

        original_bytes = int(weight.numel() * 4)
        packed_bytes = int(packed.numel() * packed.element_size())
        scale_bytes = int(scale.numel() * scale.element_size())
        original_weight_bytes += original_bytes
        packed_weight_bytes += packed_bytes
        aux_bytes += scale_bytes + bias_bytes

        meta = {
            "tensor_name": name,
            "safe_dir": safe_name,
            "quantization": f"symmetric_{quant_name}_per_output_channel",
            "source_checkpoint": str(args.checkpoint),
            "source_state_key": state_key,
            "protected": is_protected(name),
            "shape": list(weight.shape),
            "numel": int(weight.numel()),
            "bits_per_weight": bits,
            "qmin": -128 if bits == 8 else -8,
            "qmax": 127 if bits == 8 else 7,
            "scale_shape": list(scale.shape),
            "scale_source": "checkpoint_scales" if saved_scale is not None and not weight.is_floating_point() else "computed_per_output_channel",
            "packed_weight_bytes": packed_bytes,
            "scale_bytes": scale_bytes,
            "has_bias": has_bias,
            "bias_name": bias_name if has_bias else None,
            "bias_bytes": bias_bytes,
            "packing": "int8_one_value_per_byte" if bits == 8 else "signed_int4_plus_8_high_low_nibble",
        }
        (layer_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        packed_layers[name] = {
            "qweight_packed": packed,
            "scale": scale,
            "original_shape": list(weight.shape),
            "numel_original": int(weight.numel()),
            "module_type": "hifigan_weight_tensor",
            "quantization": meta["quantization"],
            "packing": meta["packing"],
            "protected": meta["protected"],
        }
        if has_bias:
            packed_layers[name]["bias"] = state[bias_name].detach().cpu().float()

        summary_rows.append(
            {
                "tensor_name": name,
                "safe_dir": safe_name,
                "shape": "x".join(map(str, weight.shape)),
                "numel": int(weight.numel()),
                "bits_per_weight": bits,
                "packed_weight_bytes": packed_bytes,
                "scale_bytes": scale_bytes,
                "bias_bytes": bias_bytes,
                "total_bytes": packed_bytes + scale_bytes + bias_bytes,
                "protected": is_protected(name),
            }
        )
        summary_json[name] = meta
        print(f"[EXPORT] {name} -> {layer_dir}")

    if not summary_rows:
        raise RuntimeError("No packable HiFi-GAN weight tensors found.")

    summary_csv = out_dir / "export_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_json_path = out_dir / "export_summary.json"
    summary_json_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    packed_pt = out_dir / f"hifigan_{quant_name}_packed.pt"
    torch.save(
        {
            "packed": packed_layers,
            "summary": {
                "quantization": quant_name,
                "source_checkpoint": str(args.checkpoint),
                "source_state_key": state_key,
                "include_protected": bool(args.include_protected),
                "num_packed_tensors": len(packed_layers),
                "original_weight_bytes": original_weight_bytes,
                "packed_weight_bytes": packed_weight_bytes,
                "aux_bytes": aux_bytes,
                "total_bytes": packed_weight_bytes + aux_bytes,
            },
        },
        packed_pt,
    )

    fp32 = original_weight_bytes
    print("[DONE] Packed tensors:", len(packed_layers))
    print("[DONE] Packed weight bytes:", f"{packed_weight_bytes:,}")
    print("[DONE] Aux bytes:", f"{aux_bytes:,}")
    print("[DONE] FP32 source bytes:", f"{fp32:,}")
    print("[DONE] Weight compression:", f"{fp32 / packed_weight_bytes:.2f}x")
    print("[DONE] Total compression:", f"{fp32 / (packed_weight_bytes + aux_bytes):.2f}x")
    print("[DONE] Packed PT:", packed_pt)
    print("[DONE] Summary CSV:", summary_csv)
    print("[DONE] Summary JSON:", summary_json_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export packed INT8/INT4 HiFi-GAN weights")
    p.add_argument("--checkpoint", required=True, help="HiFi-GAN checkpoint/state_dict to pack")
    p.add_argument("--bits", type=int, choices=(4, 8), required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument(
        "--include_protected",
        action="store_true",
        help="Also pack conv_pre, ups.*, and conv_post. Default packs resblock weights only.",
    )
    return p.parse_args()


if __name__ == "__main__":
    export(parse_args())
