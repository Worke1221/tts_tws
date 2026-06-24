#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import torch


DEFAULT_CKPTS = [
    "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal_conv_int8_weightonly.pth.tar",
    "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal_conv_int4_packed.pth.tar",
    "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal_conv_ternary_packed.pth.tar",
    "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal_conv_sparse_t0_packed.pth.tar",
    "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal_conv_binary_tws_packed.pth.tar",
]


SENSITIVE_PREFIXES = ("conv_pre", "ups.", "conv_post")


def safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def detect_state_and_meta(ckpt):
    if "generator_int8" in ckpt:
        return "int8", ckpt["generator_int8"], set(k.removesuffix("_scale") for k in ckpt.get("scales", {}))
    if "generator_int4_packed" in ckpt:
        return "int4", ckpt["generator_int4_packed"], set(ckpt.get("quant_meta", {}))
    if "generator_ternary_packed" in ckpt:
        return "ternary", ckpt["generator_ternary_packed"], set(ckpt.get("quant_meta", {}))
    if "generator_sparse_ternary_packed" in ckpt:
        return "sparse_t0", ckpt["generator_sparse_ternary_packed"], set(ckpt.get("quant_meta", {}))
    if "generator_binary_tws_packed" in ckpt:
        return "binary_tws", ckpt["generator_binary_tws_packed"], set(ckpt.get("quant_meta", {}))
    if "generator" in ckpt:
        return "fp32", ckpt["generator"], set()
    return "unknown", ckpt, set()


def tensor_desc(value):
    if isinstance(value, dict):
        keys = ",".join(sorted(value.keys()))
        return f"dict[{keys}]", ""
    if torch.is_tensor(value):
        return str(value.dtype), "x".join(str(v) for v in value.shape)
    return type(value).__name__, ""


def group_name(name):
    if name.startswith("conv_pre"):
        return "conv_pre"
    if name.startswith("ups."):
        return "ups"
    if name.startswith("conv_post"):
        return "conv_post"
    if name.startswith("resblocks."):
        return "resblocks"
    return "other"


def audit_one(path):
    ckpt = safe_torch_load(path)
    fmt, state, quantized_names = detect_state_and_meta(ckpt)
    rows = []
    for name, value in sorted(state.items()):
        dtype, shape = tensor_desc(value)
        quantized = name in quantized_names
        rows.append(
            {
                "checkpoint": str(path),
                "format": fmt,
                "name": name,
                "group": group_name(name),
                "sensitive": any(name.startswith(p) for p in SENSITIVE_PREFIXES),
                "quantized": quantized,
                "stored_dtype": dtype,
                "shape": shape,
            }
        )
    return rows


def summarize(rows):
    summary = {}
    for row in rows:
        key = (row["format"], row["group"])
        stats = summary.setdefault(
            key,
            {
                "format": row["format"],
                "group": row["group"],
                "total_tensors": 0,
                "quantized_tensors": 0,
                "sensitive_quantized_tensors": 0,
            },
        )
        stats["total_tensors"] += 1
        if row["quantized"]:
            stats["quantized_tensors"] += 1
        if row["sensitive"] and row["quantized"]:
            stats["sensitive_quantized_tensors"] += 1
    return sorted(summary.values(), key=lambda x: (x["format"], x["group"]))


def main():
    parser = argparse.ArgumentParser(description="Audit which HiFi-GAN tensors were quantized.")
    parser.add_argument("--ckpts", nargs="*", default=DEFAULT_CKPTS)
    parser.add_argument("--out_json", default="hifigan_quantized_layer_audit.json")
    parser.add_argument("--out_csv", default="hifigan_quantized_layer_audit.csv")
    args = parser.parse_args()

    rows = []
    for ckpt in args.ckpts:
        path = Path(ckpt)
        if not path.exists():
            print("[SKIP] missing", path)
            continue
        rows.extend(audit_one(path))

    if not rows:
        raise RuntimeError("No checkpoints audited.")

    summary = summarize(rows)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Summary:")
    for item in summary:
        print(item)
    print("Saved:", args.out_json)
    print("Saved:", args.out_csv)


if __name__ == "__main__":
    main()
