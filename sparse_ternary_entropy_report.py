# sparse_ternary_entropy_report.py

import json
import math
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


def entropy_bits(probs):
    h = 0.0
    for p in probs:
        if p > 0:
            h -= p * math.log2(p)
    return h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="fastspeech2_sparse_ternary_qat.pth")
    parser.add_argument("--out", default="sparse_ternary_entropy_report.json")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))

    vocab_size = ckpt.get("vocab_size", getattr(config, "vocab_size", 72))
    config.vocab_size = vocab_size

    quant_info = ckpt.get("quantization", {})
    threshold_mult = float(quant_info.get("threshold_mult", 0.7))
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

    total = 0
    n_neg = 0
    n_zero = 0
    n_pos = 0
    scale_bytes = 0

    layers = []

    for name, module in model.named_modules():
        if isinstance(module, (SparseTernaryQATLinear, SparseTernaryQATConv1d)):
            q, scale = ternarize_sparse_weight(
                module.weight_fp,
                per_channel=module.per_channel,
                threshold_mult=module.threshold_mult,
            )

            c_neg = int((q == -1).sum())
            c_zero = int((q == 0).sum())
            c_pos = int((q == 1).sum())
            n = q.numel()

            total += n
            n_neg += c_neg
            n_zero += c_zero
            n_pos += c_pos
            scale_bytes += scale.numel() * 4

            p_neg = c_neg / n
            p_zero = c_zero / n
            p_pos = c_pos / n
            h = entropy_bits([p_neg, p_zero, p_pos])

            layers.append({
                "name": name,
                "shape": list(q.shape),
                "numel": n,
                "neg": c_neg,
                "zero": c_zero,
                "pos": c_pos,
                "zero_ratio": p_zero,
                "entropy_bits_per_weight": h,
            })

    p_neg = n_neg / total
    p_zero = n_zero / total
    p_pos = n_pos / total

    h_total = entropy_bits([p_neg, p_zero, p_pos])
    ideal_entropy_bytes = total * h_total / 8.0

    # Existing fixed ternary indexing: 5 weights per byte
    fixed_index_bytes = math.ceil(total / 5)

    summary = {
        "total_weights": total,
        "neg": n_neg,
        "zero": n_zero,
        "pos": n_pos,
        "neg_ratio": p_neg,
        "zero_ratio": p_zero,
        "pos_ratio": p_pos,

        "entropy_bits_per_weight": h_total,
        "ideal_entropy_bytes_no_overhead": ideal_entropy_bytes,
        "ideal_entropy_MB_no_overhead": ideal_entropy_bytes / (1024 * 1024),

        "fixed_5ternary_index_bytes": fixed_index_bytes,
        "fixed_5ternary_index_MB": fixed_index_bytes / (1024 * 1024),

        "scale_bytes": scale_bytes,
        "ideal_entropy_plus_scale_MB": (ideal_entropy_bytes + scale_bytes) / (1024 * 1024),
        "fixed_index_plus_scale_MB": (fixed_index_bytes + scale_bytes) / (1024 * 1024),

        "can_reach_1bit": h_total <= 1.0,
        "note": "Entropy is theoretical lower bound. Real Huffman/arithmetic coding has overhead.",
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "layers": layers}, f, indent=2)

    print("=" * 80)
    print("Sparse ternary entropy report")
    print("=" * 80)
    for k, v in summary.items():
        print(k, ":", v)

    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
