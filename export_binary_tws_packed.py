# export_binary_tws_packed.py
#
# Export compressed deployable Binary/TWS weights.
#
# Input:
#   fastspeech2_binary_tws_qat.pth
#
# Output:
#   fastspeech2_binary_tws_packed.pt
#
# This file stores:
#   b1 packed as 1-bit
#   b2 packed as 1-bit
#   beta scale
#   bias
#   shape metadata
#
# It does NOT store FP32 b1_fp / b2_fp training tensors.

import os
import json
import argparse
from pathlib import Path

import torch

from config_tts import Config
from fastspeech2_model_variance import FastSpeech2Variance
from quant_layers_binary_tws import (
    replace_linear_conv_with_binary_tws,
    BinaryTWSLinear,
    BinaryTWSConv1d,
)


def apply_saved_config(config, ckpt_config):
    if not isinstance(ckpt_config, dict):
        return config

    for k, v in ckpt_config.items():
        if hasattr(config, k):
            try:
                setattr(config, k, v)
            except Exception:
                pass

    return config


def pack_bits(sign_tensor):
    """
    Pack {-1,+1} tensor into uint8 bits.

    Encoding:
        -1 -> 0
        +1 -> 1

    Returns:
        packed uint8 tensor
        original_numel
        pad_len
    """
    flat = sign_tensor.contiguous().view(-1)
    bits = (flat > 0).to(torch.uint8)

    original_numel = bits.numel()
    pad_len = (8 - (original_numel % 8)) % 8

    if pad_len > 0:
        bits = torch.cat([bits, torch.zeros(pad_len, dtype=torch.uint8)])

    bits = bits.view(-1, 8)

    powers = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)
    packed = (bits * powers).sum(dim=1).to(torch.uint8)

    return packed, int(original_numel), int(pad_len)


def unpack_bits(packed, original_numel):
    """
    For verification only.
    Decode uint8 bits back to {-1,+1}.
    """
    packed = packed.view(-1).to(torch.uint8)

    bits = []
    for i in range(8):
        bits.append(((packed >> i) & 1).to(torch.uint8))

    bits = torch.stack(bits, dim=1).reshape(-1)
    bits = bits[:original_numel]

    sign = torch.where(bits == 1, torch.ones_like(bits, dtype=torch.int8), -torch.ones_like(bits, dtype=torch.int8))
    return sign


def load_binary_tws_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))

    vocab_size = ckpt.get("vocab_size", getattr(config, "vocab_size", 72))
    config.vocab_size = vocab_size

    quant_info = ckpt.get("quantization", {})
    quantize_mel_proj = bool(quant_info.get("mel_proj_quantized", False))

    model = FastSpeech2Variance(config, vocab_size=vocab_size)

    model, replaced = replace_linear_conv_with_binary_tws(
        model,
        quantize_mel_proj=quantize_mel_proj,
        per_channel=True,
    )

    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    return model, ckpt, config, replaced


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default="fastspeech2_binary_tws_qat.pth",
        help="Binary/TWS QAT training checkpoint",
    )
    parser.add_argument(
        "--out",
        default="fastspeech2_binary_tws_packed.pt",
        help="Compressed deployable packed Binary/TWS file",
    )
    parser.add_argument(
        "--report",
        default="binary_tws_packed_report.json",
        help="JSON report",
    )
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Missing checkpoint: {args.ckpt}")

    print("=" * 80)
    print("Export compressed Binary/TWS packed weights")
    print("=" * 80)
    print("Input:", args.ckpt)

    model, ckpt, config, replaced = load_binary_tws_model(args.ckpt)

    packed_layers = {}
    layer_report = []

    total_weights = 0
    total_fp32_bytes = 0
    total_b1_bytes = 0
    total_b2_bytes = 0
    total_beta_bytes = 0
    total_bias_bytes = 0

    for name, module in model.named_modules():
        if not isinstance(module, (BinaryTWSLinear, BinaryTWSConv1d)):
            continue

        b1 = torch.where(module.b1_fp.detach().cpu() >= 0, 1, -1).to(torch.int8)
        b2 = torch.where(module.b2_fp.detach().cpu() >= 0, 1, -1).to(torch.int8)

        b1_packed, b1_numel, b1_pad = pack_bits(b1)
        b2_packed, b2_numel, b2_pad = pack_bits(b2)

        # Verification
        b1_rec = unpack_bits(b1_packed, b1_numel).view_as(b1)
        b2_rec = unpack_bits(b2_packed, b2_numel).view_as(b2)

        if not torch.equal(b1, b1_rec):
            raise RuntimeError(f"B1 pack/unpack failed for {name}")
        if not torch.equal(b2, b2_rec):
            raise RuntimeError(f"B2 pack/unpack failed for {name}")

        beta = module.beta.detach().cpu().float()

        bias = None
        if getattr(module, "bias", None) is not None:
            bias = module.bias.detach().cpu().float()

        n = b1.numel()

        fp32_bytes = n * 4
        b1_bytes = b1_packed.numel()
        b2_bytes = b2_packed.numel()
        beta_bytes = beta.numel() * 4
        bias_bytes = 0 if bias is None else bias.numel() * 4

        total_weights += n
        total_fp32_bytes += fp32_bytes
        total_b1_bytes += b1_bytes
        total_b2_bytes += b2_bytes
        total_beta_bytes += beta_bytes
        total_bias_bytes += bias_bytes

        packed_layers[name] = {
            "b1_packed": b1_packed,
            "b2_packed": b2_packed,
            "beta": beta,
            "bias": bias,
            "shape": list(b1.shape),
            "numel": int(n),
            "b1_pad_len": int(b1_pad),
            "b2_pad_len": int(b2_pad),
            "module_type": type(module).__name__,
            "encoding": {
                "bit_0": -1,
                "bit_1": 1,
                "weight_reconstruction": "W = beta * (B1 + B2) / 2",
            },
        }

        layer_report.append({
            "name": name,
            "module_type": type(module).__name__,
            "shape": list(b1.shape),
            "numel": int(n),
            "fp32_bytes": int(fp32_bytes),
            "b1_packed_bytes": int(b1_bytes),
            "b2_packed_bytes": int(b2_bytes),
            "beta_bytes": int(beta_bytes),
            "bias_bytes": int(bias_bytes),
            "deploy_total_bytes": int(b1_bytes + b2_bytes + beta_bytes + bias_bytes),
        })

    deploy_total = total_b1_bytes + total_b2_bytes + total_beta_bytes + total_bias_bytes

    summary = {
        "packed_binary_tws_layers": len(layer_report),
        "total_weights": int(total_weights),
        "fp32_weight_bytes_equivalent": int(total_fp32_bytes),
        "b1_packed_bytes": int(total_b1_bytes),
        "b2_packed_bytes": int(total_b2_bytes),
        "beta_bytes": int(total_beta_bytes),
        "bias_bytes": int(total_bias_bytes),
        "deploy_total_bytes": int(deploy_total),
        "deploy_total_MB": deploy_total / (1024 * 1024),
        "compression_vs_fp32_weights": total_fp32_bytes / max(1, deploy_total),
        "note": "This is compressed deployable Binary/TWS storage. The original QAT checkpoint stores FP32 latent tensors and is not compressed.",
    }

    output = {
        "packed_layers": packed_layers,
        "summary": summary,
        "source_checkpoint": args.ckpt,
        "config": ckpt.get("config", vars(config)),
        "vocab_size": ckpt.get("vocab_size", getattr(config, "vocab_size", 72)),
        "quantization": {
            "type": "Binary/TWS packed deployment",
            "b1_dtype": "1-bit packed",
            "b2_dtype": "1-bit packed",
            "beta_dtype": "float32",
            "bias_dtype": "float32",
            "vocoder_quantized": False,
            "mel_proj_quantized": ckpt.get("quantization", {}).get("mel_proj_quantized", False),
        },
    }

    torch.save(output, args.out)

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "layers": layer_report,
            },
            f,
            indent=2,
        )

    print("\nSaved compressed Binary/TWS packed file:", args.out)
    print("Saved report:", args.report)

    print("\nSummary:")
    for k, v in summary.items():
        print(k, ":", v)

    print("\nTop 10 largest packed layers:")
    top = sorted(layer_report, key=lambda x: x["fp32_bytes"], reverse=True)[:10]
    for r in top:
        print(
            f"{r['name']} | {r['module_type']} | shape={r['shape']} | "
            f"b1={r['b1_packed_bytes']} | b2={r['b2_packed_bytes']} | "
            f"beta={r['beta_bytes']} | bias={r['bias_bytes']} | "
            f"total={r['deploy_total_bytes']}"
        )


if __name__ == "__main__":
    main()
