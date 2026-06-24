#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch


HIFIGAN_DIR = Path("/data/disk0/Home/worke/FastSpeech2/hifigan")
DEFAULT_INPUT = HIFIGAN_DIR / "generator_universal.pth.tar"
DEFAULT_OUTPUT = HIFIGAN_DIR / "generator_universal_conv_int4_protected_dequant_fp32.pth.tar"
PROTECTED_PREFIXES = ("conv_pre", "ups.", "conv_post")


def safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def is_protected(name):
    return any(name.startswith(prefix) for prefix in PROTECTED_PREFIXES)


def should_quantize(name, tensor):
    if is_protected(name):
        return False
    if not torch.is_tensor(tensor) or not tensor.is_floating_point():
        return False
    if "weight" not in name or tensor.ndim < 2:
        return False
    return True


def quant_dequant_int4_per_channel(weight):
    w = weight.detach().cpu().float()
    reduce_dims = tuple(range(1, w.ndim))
    max_abs = w.abs().amax(dim=reduce_dims, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / 7.0, torch.ones_like(max_abs)).float()
    q = torch.clamp(torch.round(w / scale), -8, 7)
    return q * scale, scale


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create an FP32 HiFi-GAN checkpoint where non-sensitive conv weights are "
            "INT4 quantized/dequantized, while conv_pre, ups.*, and conv_post stay FP32."
        )
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report", default="hifigan_int4_protected_dequant_report.json")
    args = parser.parse_args()

    ckpt = safe_torch_load(args.input)
    state = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt

    out_state = {}
    rows = []
    for name, value in state.items():
        if should_quantize(name, value):
            dequant, scale = quant_dequant_int4_per_channel(value)
            out_state[name] = dequant
            action = "int4_dequant"
            scale_shape = list(scale.shape)
        else:
            out_state[name] = value.detach().cpu().float() if torch.is_tensor(value) and value.is_floating_point() else value
            action = "protected_fp32" if is_protected(name) else "kept_original"
            scale_shape = []

        if torch.is_tensor(value):
            rows.append(
                {
                    "name": name,
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "action": action,
                    "scale_shape": scale_shape,
                }
            )

    out = {
        "generator": out_state,
        "source_checkpoint": str(args.input),
        "quantization": "int4_per_output_channel_dequantized_fp32",
        "protected_prefixes": list(PROTECTED_PREFIXES),
        "note": "Protected conv_pre, ups.*, and conv_post remain FP32; other weight tensors are INT4 dequantized.",
    }
    torch.save(out, args.output)

    summary = {
        "output": str(args.output),
        "protected_prefixes": list(PROTECTED_PREFIXES),
        "num_tensors": len(rows),
        "num_int4_dequant": sum(1 for row in rows if row["action"] == "int4_dequant"),
        "num_protected_fp32": sum(1 for row in rows if row["action"] == "protected_fp32"),
        "rows": rows,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved:", args.output)
    print("Report:", args.report)
    print("INT4 dequant tensors:", summary["num_int4_dequant"])
    print("Protected fp32 tensors:", summary["num_protected_fp32"])


if __name__ == "__main__":
    main()
