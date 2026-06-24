# ternary_weight_indexing.py
#
# BitTTS-style ternary weight indexing for FastSpeech2 ternary QAT model.
#
# This script:
#   1. Loads fastspeech2_ternary_qat.pth
#   2. Rebuilds the ternary-QAT model
#   3. Extracts ternary weights {-1, 0, +1}
#   4. Packs every 5 ternary weights into one uint8 index
#   5. Saves indexed weights, scales, shapes, and metadata
#   6. Reports compression ratio
#
# Encoding rule:
#   value  0 -> digit 0
#   value +1 -> digit 1
#   value -1 -> digit 2
#
# For a block of 5 ternary values:
#   index = d0 + 3*d1 + 3^2*d2 + 3^3*d3 + 3^4*d4
#
# Since 3^5 = 243 < 256, one block fits in uint8.

import os
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from config_tts import Config
from fastspeech2_model_variance import FastSpeech2Variance
from quant_layers_ternary_qat import (
    replace_linear_conv_with_ternary_qat,
    TernaryQATLinear,
    TernaryQATConv1d,
)


BLOCK_SIZE = 5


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


def ternarize_weight(weight_fp: torch.Tensor, per_channel=True, eps=1e-8):
    """
    Convert FP-trained QAT weights to ternary values {-1, 0, +1}
    using the same beta scaling used during ternary QAT forward pass.

    Returns:
        q: int8 tensor with values {-1, 0, +1}
        beta: scale tensor
    """
    w = weight_fp.detach().float().cpu()

    if per_channel and w.dim() >= 2:
        reduce_dims = tuple(range(1, w.dim()))
        beta = w.abs().mean(dim=reduce_dims, keepdim=True).clamp(min=eps)
    else:
        beta = w.abs().mean().clamp(min=eps)

    q = torch.round(torch.clamp(w / beta, -1.0, 1.0)).to(torch.int8)
    return q, beta.float()


def ternary_to_digit(q_flat: torch.Tensor):
    """
    Convert ternary values:
        0  -> 0
        +1 -> 1
        -1 -> 2
    """
    digits = torch.zeros_like(q_flat, dtype=torch.int64)
    digits[q_flat == 1] = 1
    digits[q_flat == -1] = 2
    return digits


def digit_to_ternary(digits: torch.Tensor):
    """
    Convert digits back:
        0 -> 0
        1 -> +1
        2 -> -1
    """
    q = torch.zeros_like(digits, dtype=torch.int8)
    q[digits == 1] = 1
    q[digits == 2] = -1
    return q


def pack_ternary_indices(q: torch.Tensor, block_size=BLOCK_SIZE):
    """
    Pack ternary tensor {-1,0,+1} into uint8 indices.
    Every 5 ternary weights are stored as one uint8.

    Returns:
        indices: uint8 tensor [ceil(numel / 5)]
        pad_len: number of padded zeros
    """
    q_flat = q.contiguous().view(-1).to(torch.int8)
    original_numel = q_flat.numel()

    remainder = original_numel % block_size
    pad_len = 0 if remainder == 0 else block_size - remainder

    if pad_len > 0:
        pad = torch.zeros(pad_len, dtype=torch.int8)
        q_flat = torch.cat([q_flat, pad], dim=0)

    digits = ternary_to_digit(q_flat).view(-1, block_size)

    # powers: [1, 3, 9, 27, 81]
    powers = torch.tensor(
        [3 ** i for i in range(block_size)],
        dtype=torch.int64,
    )

    indices = (digits * powers).sum(dim=1).to(torch.uint8)

    return indices, pad_len


def unpack_ternary_indices(indices: torch.Tensor, original_numel: int, block_size=BLOCK_SIZE):
    """
    Unpack uint8 indices back to ternary values {-1,0,+1}.
    Used for verification and future inference reconstruction.
    """
    idx = indices.to(torch.int64).view(-1)

    digits_all = []
    for _ in range(block_size):
        digits_all.append(idx % 3)
        idx = idx // 3

    digits = torch.stack(digits_all, dim=1).reshape(-1)
    q = digit_to_ternary(digits)

    q = q[:original_numel]
    return q


def rebuild_ternary_model_from_checkpoint(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))

    vocab_size = ckpt.get("vocab_size", getattr(config, "vocab_size", 72))
    config.vocab_size = vocab_size

    quant_info = ckpt.get("quantization", {})
    quantize_mel_proj = bool(quant_info.get("mel_proj_quantized", False))

    model = FastSpeech2Variance(config, vocab_size=vocab_size)

    model, replaced = replace_linear_conv_with_ternary_qat(
        model,
        quantize_mel_proj=quantize_mel_proj,
        per_channel=True,
    )

    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    return model, ckpt, config, replaced


def index_ternary_model(model):
    indexed = {}
    layer_report = []

    total_fp32_bytes = 0
    total_ternary_ideal_bits = 0
    total_index_bytes = 0
    total_scale_bytes = 0
    total_weights = 0

    total_neg = 0
    total_zero = 0
    total_pos = 0

    for name, module in model.named_modules():
        if not isinstance(module, (TernaryQATLinear, TernaryQATConv1d)):
            continue

        q, beta = ternarize_weight(module.weight_fp, per_channel=module.per_channel)

        indices, pad_len = pack_ternary_indices(q, block_size=BLOCK_SIZE)

        # Verify unpack correctness
        q_recovered = unpack_ternary_indices(
            indices,
            original_numel=q.numel(),
            block_size=BLOCK_SIZE,
        ).view_as(q)

        if not torch.equal(q, q_recovered):
            raise RuntimeError(f"Index pack/unpack verification failed for layer: {name}")

        n = q.numel()
        fp32_bytes = n * 4
        ideal_bits = n * torch.log2(torch.tensor(3.0)).item()
        index_bytes = indices.numel()
        scale_bytes = beta.numel() * 4

        c_neg = int((q == -1).sum().item())
        c_zero = int((q == 0).sum().item())
        c_pos = int((q == 1).sum().item())

        total_fp32_bytes += fp32_bytes
        total_ternary_ideal_bits += ideal_bits
        total_index_bytes += index_bytes
        total_scale_bytes += scale_bytes
        total_weights += n

        total_neg += c_neg
        total_zero += c_zero
        total_pos += c_pos

        indexed[name] = {
            "indices": indices,
            "beta": beta,
            "original_shape": list(q.shape),
            "original_numel": int(n),
            "pad_len": int(pad_len),
            "block_size": BLOCK_SIZE,
            "module_type": type(module).__name__,
            "encoding": {
                "0": 0,
                "+1": 1,
                "-1": 2,
                "formula": "index = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4",
            },
        }

        layer_report.append({
            "name": name,
            "module_type": type(module).__name__,
            "shape": list(q.shape),
            "numel": int(n),
            "fp32_bytes": int(fp32_bytes),
            "index_bytes": int(index_bytes),
            "scale_bytes": int(scale_bytes),
            "packed_total_bytes": int(index_bytes + scale_bytes),
            "pad_len": int(pad_len),
            "neg": c_neg,
            "zero": c_zero,
            "pos": c_pos,
            "zero_ratio": c_zero / max(1, n),
            "index_min": int(indices.min().item()) if indices.numel() > 0 else 0,
            "index_max": int(indices.max().item()) if indices.numel() > 0 else 0,
        })

    packed_total_bytes = total_index_bytes + total_scale_bytes

    summary = {
        "total_indexed_layers": len(layer_report),
        "total_ternary_weights": int(total_weights),

        "fp32_bytes_for_indexed_weights": int(total_fp32_bytes),
        "ideal_ternary_bits_log2_3": float(total_ternary_ideal_bits),
        "ideal_ternary_bytes_log2_3": float(total_ternary_ideal_bits / 8.0),

        "index_bytes": int(total_index_bytes),
        "scale_bytes": int(total_scale_bytes),
        "packed_total_bytes": int(packed_total_bytes),

        "compression_vs_fp32_for_indexed_weights": (
            total_fp32_bytes / max(1, packed_total_bytes)
        ),

        "block_size": BLOCK_SIZE,
        "weights_per_index": BLOCK_SIZE,
        "index_dtype": "uint8",
        "ternary_values": "{-1, 0, +1}",

        "neg": int(total_neg),
        "zero": int(total_zero),
        "pos": int(total_pos),
        "neg_ratio": total_neg / max(1, total_weights),
        "zero_ratio": total_zero / max(1, total_weights),
        "pos_ratio": total_pos / max(1, total_weights),
    }

    return indexed, summary, layer_report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default="fastspeech2_ternary_qat.pth",
        help="Input ternary QAT checkpoint",
    )
    parser.add_argument(
        "--out",
        default="fastspeech2_ternary_indexed.pt",
        help="Output indexed ternary weights",
    )
    parser.add_argument(
        "--report",
        default="ternary_weight_indexing_report.json",
        help="JSON report output",
    )

    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Missing ternary QAT checkpoint: {args.ckpt}")

    print("=" * 80)
    print("Ternary Weight Indexing")
    print("=" * 80)
    print("Input checkpoint:", args.ckpt)

    model, ckpt, config, replaced = rebuild_ternary_model_from_checkpoint(args.ckpt)

    indexed, summary, layer_report = index_ternary_model(model)

    output = {
        "indexed": indexed,
        "summary": summary,
        "source_ckpt": args.ckpt,
        "config": ckpt.get("config", vars(config)),
        "vocab_size": ckpt.get("vocab_size", getattr(config, "vocab_size", 72)),
        "quantization": {
            "type": "ternary QAT + weight indexing",
            "block_size": BLOCK_SIZE,
            "weights_per_uint8_index": BLOCK_SIZE,
            "encoding": "0->0, +1->1, -1->2",
            "vocoder_quantized": False,
            "note": "HiFi-GAN remains FP32. Indexed weights are for storage / reconstruction.",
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

    print("\nSaved indexed ternary weights:", args.out)
    print("Saved report:", args.report)

    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\nTop 10 largest indexed layers:")
    top = sorted(layer_report, key=lambda x: x["fp32_bytes"], reverse=True)[:10]
    for r in top:
        print(
            f"  {r['name']} | {r['module_type']} | shape={r['shape']} | "
            f"index_bytes={r['index_bytes']} | scale_bytes={r['scale_bytes']} | "
            f"zero_ratio={r['zero_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()
