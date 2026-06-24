#!/usr/bin/env python3
import argparse
from pathlib import Path

import torch


HIFIGAN_DIR = Path("/data/disk0/Home/worke/FastSpeech2/hifigan")

DEFAULT_INPUTS = {
    "int8": HIFIGAN_DIR / "generator_universal_conv_int8_weightonly.pth.tar",
    "int4": HIFIGAN_DIR / "generator_universal_conv_int4_packed.pth.tar",
    "ternary": HIFIGAN_DIR / "generator_universal_conv_ternary_packed.pth.tar",
    "sparse_t0": HIFIGAN_DIR / "generator_universal_conv_sparse_t0_packed.pth.tar",
    "binary_tws": HIFIGAN_DIR / "generator_universal_conv_binary_tws_packed.pth.tar",
}

DEFAULT_OUTPUTS = {
    name: HIFIGAN_DIR / f"generator_universal_conv_{name}_dequant_fp32.pth.tar"
    for name in DEFAULT_INPUTS
}


def safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def tensor_numel(x) -> int:
    if torch.is_tensor(x):
        return int(x.item())
    return int(x)


def tensor_shape(x):
    if torch.is_tensor(x):
        return [int(v) for v in x.tolist()]
    return [int(v) for v in x]


def unpack_int4_signed(packed, shape, numel):
    packed = packed.contiguous().view(-1).to(torch.uint8)
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F

    u = torch.empty(packed.numel() * 2, dtype=torch.uint8)
    u[0::2] = high
    u[1::2] = low
    u = u[:numel]

    q = u.to(torch.int16) - 8
    return q.float().view(*shape)


def unpack_ternary(packed, shape, numel):
    packed = packed.contiguous().view(-1).to(torch.int64)

    digits = []
    for _ in range(5):
        digits.append(packed % 3)
        packed = packed // 3

    digits = torch.stack(digits, dim=1).reshape(-1)[:numel]
    q = torch.zeros_like(digits, dtype=torch.float32)
    q[digits == 1] = 1.0
    q[digits == 2] = -1.0
    return q.view(*shape)


def unpack_sign_bits(packed, shape, numel):
    packed = packed.contiguous().view(-1).to(torch.uint8)

    bits = []
    for i in range(8):
        bits.append((packed >> i) & 1)

    bits = torch.stack(bits, dim=1).reshape(-1)[:numel]
    signs = torch.where(bits > 0, torch.ones_like(bits, dtype=torch.float32), -torch.ones_like(bits, dtype=torch.float32))
    return signs.view(*shape)


def dequant_int4(ckpt):
    state = ckpt["generator_int4_packed"]
    meta = ckpt["quant_meta"]

    out = {}
    for name, value in state.items():
        if name in meta:
            shape = tensor_shape(meta[name]["shape"])
            numel = tensor_numel(meta[name]["numel"])
            scale = meta[name]["scale"].float()
            out[name] = unpack_int4_signed(value, shape, numel) * scale
        else:
            out[name] = value.float() if torch.is_tensor(value) and value.is_floating_point() else value
    return out


def dequant_int8(ckpt):
    state = ckpt["generator_int8"]
    scales = ckpt["scales"]

    out = {}
    for name, value in state.items():
        scale = scales.get(name + "_scale")
        if scale is not None:
            out[name] = value.float() * scale.float()
        else:
            out[name] = value.float() if torch.is_tensor(value) and value.is_floating_point() else value
    return out


def dequant_ternary_like(ckpt, state_key):
    state = ckpt[state_key]
    meta = ckpt["quant_meta"]

    out = {}
    for name, value in state.items():
        if name in meta:
            shape = tensor_shape(meta[name]["shape"])
            numel = tensor_numel(meta[name]["numel"])
            scale = meta[name].get("beta", meta[name].get("scale")).float()
            out[name] = unpack_ternary(value, shape, numel) * scale
        else:
            out[name] = value.float() if torch.is_tensor(value) and value.is_floating_point() else value
    return out


def dequant_binary_tws(ckpt):
    state = ckpt["generator_binary_tws_packed"]
    meta = ckpt["quant_meta"]

    out = {}
    for name, value in state.items():
        if name in meta:
            shape = tensor_shape(meta[name]["shape"])
            numel = tensor_numel(meta[name]["numel"])
            alpha1 = meta[name]["alpha1"].float()
            alpha2 = meta[name]["alpha2"].float()
            b1 = unpack_sign_bits(value["b1_packed"], shape, numel)
            b2 = unpack_sign_bits(value["b2_packed"], shape, numel)
            out[name] = alpha1 * b1 + alpha2 * b2
        else:
            out[name] = value.float() if torch.is_tensor(value) and value.is_floating_point() else value
    return out


def infer_format(ckpt):
    if "generator_int8" in ckpt:
        return "int8"
    if "generator_int4_packed" in ckpt:
        return "int4"
    if "generator_ternary_packed" in ckpt:
        return "ternary"
    if "generator_sparse_ternary_packed" in ckpt:
        return "sparse_t0"
    if "generator_binary_tws_packed" in ckpt:
        return "binary_tws"
    raise ValueError("Unknown packed checkpoint format.")


def dequantize_one(input_path, output_path, fmt=None):
    ckpt = safe_torch_load(input_path, map_location="cpu")
    fmt = fmt or infer_format(ckpt)

    if fmt == "int8":
        state = dequant_int8(ckpt)
    elif fmt == "int4":
        state = dequant_int4(ckpt)
    elif fmt == "ternary":
        state = dequant_ternary_like(ckpt, "generator_ternary_packed")
    elif fmt.startswith("sparse"):
        state = dequant_ternary_like(ckpt, "generator_sparse_ternary_packed")
    elif fmt == "binary_tws":
        state = dequant_binary_tws(ckpt)
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    out = {
        "generator": state,
        "dequantized_from": str(input_path),
        "dequantized_format": fmt,
        "note": "FP32 reconstructed checkpoint for normal PyTorch HiFi-GAN inference/testing.",
    }

    torch.save(out, output_path)
    print(f"[OK] {fmt}: {input_path} -> {output_path}")
    print(f"     size: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MiB")


def main():
    parser = argparse.ArgumentParser(
        description="Dequantize packed HiFi-GAN exports back to normal FP32 generator checkpoints."
    )
    parser.add_argument("--input", help="One packed checkpoint to dequantize.")
    parser.add_argument("--output", help="Output FP32 checkpoint path.")
    parser.add_argument("--format", choices=["int8", "int4", "ternary", "sparse_t0", "binary_tws"])
    parser.add_argument("--all", action="store_true", help="Dequantize all default packed checkpoints.")
    args = parser.parse_args()

    if args.all:
        for name, input_path in DEFAULT_INPUTS.items():
            if input_path.exists():
                dequantize_one(input_path, DEFAULT_OUTPUTS[name], fmt=name)
            else:
                print(f"[SKIP] missing {input_path}")
        return

    if not args.input or not args.output:
        parser.error("Use --all, or provide both --input and --output.")

    dequantize_one(Path(args.input), Path(args.output), fmt=args.format)


if __name__ == "__main__":
    main()
