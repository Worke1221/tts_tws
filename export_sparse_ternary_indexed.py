# export_sparse_ternary_indexed.py
# Compress sparse ternary QAT checkpoint into indexed ternary storage.
# This removes FP32 latent weight_fp and stores only ternary indices + scales.

import os
import json
import argparse
from pathlib import Path
import torch

from config_tts import Config
from fastspeech2_model_variance import FastSpeech2Variance
from quant_layers_sparse_ternary_qat import (
    replace_linear_conv_with_sparse_ternary_qat,
    SparseTernaryQATLinear,
    SparseTernaryQATConv1d,
    ternarize_sparse_weight,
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


def ternary_to_digit(q_flat):
    digits = torch.zeros_like(q_flat, dtype=torch.int64)
    digits[q_flat == 1] = 1
    digits[q_flat == -1] = 2
    return digits


def digit_to_ternary(digits):
    q = torch.zeros_like(digits, dtype=torch.int8)
    q[digits == 1] = 1
    q[digits == 2] = -1
    return q


def pack_ternary_indices(q, block_size=BLOCK_SIZE):
    q_flat = q.contiguous().view(-1).to(torch.int8)
    original_numel = q_flat.numel()

    rem = original_numel % block_size
    pad_len = 0 if rem == 0 else block_size - rem

    if pad_len > 0:
        q_flat = torch.cat([q_flat, torch.zeros(pad_len, dtype=torch.int8)])

    digits = ternary_to_digit(q_flat).view(-1, block_size)
    powers = torch.tensor([3 ** i for i in range(block_size)], dtype=torch.int64)
    indices = (digits * powers).sum(dim=1).to(torch.uint8)

    return indices, pad_len


def unpack_ternary_indices(indices, original_numel, block_size=BLOCK_SIZE):
    idx = indices.to(torch.int64).view(-1)
    digits_all = []
    for _ in range(block_size):
        digits_all.append(idx % 3)
        idx = idx // 3
    digits = torch.stack(digits_all, dim=1).reshape(-1)
    q = digit_to_ternary(digits)
    return q[:original_numel]


def load_sparse_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))

    vocab_size = ckpt.get("vocab_size", getattr(config, "vocab_size", 72))
    config.vocab_size = vocab_size

    quant_info = ckpt.get("quantization", {})
    threshold_mult = float(quant_info.get("threshold_mult", 0.9))
    quantize_mel_proj = bool(quant_info.get("mel_proj_quantized", False))

    model = FastSpeech2Variance(config, vocab_size=vocab_size)
    model, replaced = replace_linear_conv_with_sparse_ternary_qat(
        model,
        quantize_mel_proj=quantize_mel_proj,
        per_channel=True,
        threshold_mult=threshold_mult,
    )

    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    return model, ckpt, config, replaced, threshold_mult


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="fastspeech2_sparse_ternary_qat_t0p9.pth")
    parser.add_argument("--out", default="fastspeech2_sparse_ternary_t0p9_indexed.pt")
    parser.add_argument("--report", default="sparse_ternary_t0p9_indexed_report.json")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(args.ckpt)

    print("=" * 80)
    print("Export sparse ternary indexed deploy file")
    print("=" * 80)
    print("Input checkpoint:", args.ckpt)

    model, ckpt, config, replaced, threshold_mult = load_sparse_model(args.ckpt)

    indexed = {}
    layers = []

    total_fp32_bytes = 0
    total_index_bytes = 0
    total_scale_bytes = 0
    total_weights = 0
    n_neg = 0
    n_zero = 0
    n_pos = 0

    for name, module in model.named_modules():
        if not isinstance(module, (SparseTernaryQATLinear, SparseTernaryQATConv1d)):
            continue

        q, scale = ternarize_sparse_weight(
            module.weight_fp,
            per_channel=module.per_channel,
            threshold_mult=module.threshold_mult,
        )

        indices, pad_len = pack_ternary_indices(q)

        # verify lossless packing
        q_rec = unpack_ternary_indices(indices, q.numel()).view_as(q)
        if not torch.equal(q, q_rec):
            raise RuntimeError(f"pack/unpack failed for {name}")

        c_neg = int((q == -1).sum())
        c_zero = int((q == 0).sum())
        c_pos = int((q == 1).sum())
        n = q.numel()

        fp32_bytes = n * 4
        index_bytes = indices.numel()
        scale_bytes = scale.numel() * 4

        total_weights += n
        total_fp32_bytes += fp32_bytes
        total_index_bytes += index_bytes
        total_scale_bytes += scale_bytes
        n_neg += c_neg
        n_zero += c_zero
        n_pos += c_pos

        indexed[name] = {
            "indices": indices,
            "scale": scale.float(),
            "shape": list(q.shape),
            "numel": int(n),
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

        layers.append({
            "name": name,
            "module_type": type(module).__name__,
            "shape": list(q.shape),
            "numel": int(n),
            "fp32_bytes": int(fp32_bytes),
            "index_bytes": int(index_bytes),
            "scale_bytes": int(scale_bytes),
            "packed_total_bytes": int(index_bytes + scale_bytes),
            "neg": c_neg,
            "zero": c_zero,
            "pos": c_pos,
            "zero_ratio": c_zero / max(1, n),
        })

    packed_total = total_index_bytes + total_scale_bytes

    summary = {
        "type": "sparse ternary indexed deployment file",
        "source_checkpoint": args.ckpt,
        "threshold_mult": threshold_mult,
        "indexed_layers": len(layers),
        "total_weights": int(total_weights),
        "fp32_weight_bytes_equivalent": int(total_fp32_bytes),
        "index_bytes": int(total_index_bytes),
        "scale_bytes": int(total_scale_bytes),
        "packed_total_bytes": int(packed_total),
        "packed_total_MB": packed_total / (1024 * 1024),
        "compression_vs_fp32_weights": total_fp32_bytes / max(1, packed_total),
        "neg": int(n_neg),
        "zero": int(n_zero),
        "pos": int(n_pos),
        "neg_ratio": n_neg / max(1, total_weights),
        "zero_ratio": n_zero / max(1, total_weights),
        "pos_ratio": n_pos / max(1, total_weights),
        "note": "The QAT .pth stores FP32 latent weights. This indexed .pt is the compressed deploy file.",
    }

    torch.save(
        {
            "indexed": indexed,
            "summary": summary,
            "config": ckpt.get("config", vars(config)),
            "vocab_size": ckpt.get("vocab_size", getattr(config, "vocab_size", 72)),
            "quantization": {
                "type": "entropy-aware sparse ternary indexed",
                "threshold_mult": threshold_mult,
                "block_size": BLOCK_SIZE,
                "weights_per_uint8_index": BLOCK_SIZE,
                "vocoder_quantized": False,
                "mel_proj_quantized": ckpt.get("quantization", {}).get("mel_proj_quantized", False),
            },
        },
        args.out,
    )

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "layers": layers}, f, indent=2)

    print("\nSaved:", args.out)
    print("Saved report:", args.report)
    print("\nSummary:")
    for k, v in summary.items():
        print(k, ":", v)


if __name__ == "__main__":
    main()
