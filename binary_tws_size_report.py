# binary_tws_size_report.py
# Estimate deployable Binary/TWS storage size.
#
# Binary/TWS stores:
#   b1: 1 bit per weight
#   b2: 1 bit per weight
#   beta: FP32 per output channel scale
# Therefore:
#   binary weight bits = 2 * num_weights
#   binary weight bytes = ceil(2*num_weights / 8)

import json
import math
from pathlib import Path

import torch

from config_tts import Config
from fastspeech2_model_variance import FastSpeech2Variance
from quant_layers_binary_tws import (
    replace_linear_conv_with_binary_tws,
    BinaryTWSLinear,
    BinaryTWSConv1d,
)


CKPT = "fastspeech2_binary_tws_qat.pth"
OUT_JSON = "binary_tws_size_report.json"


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


def load_binary_tws_model():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)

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

    return model, ckpt, replaced


def main():
    if not Path(CKPT).exists():
        raise FileNotFoundError(f"Missing checkpoint: {CKPT}")

    model, ckpt, replaced = load_binary_tws_model()

    total_weights = 0
    total_fp32_bytes = 0
    total_binary_bits = 0
    total_binary_bytes = 0
    total_beta_bytes = 0
    total_bias_bytes = 0

    layer_rows = []

    for name, module in model.named_modules():
        if not isinstance(module, (BinaryTWSLinear, BinaryTWSConv1d)):
            continue

        n = module.b1_fp.numel()

        # FP32 equivalent for one original weight matrix
        fp32_bytes = n * 4

        # Binary/TWS has two binary matrices: B1 and B2
        binary_bits = 2 * n
        binary_bytes = math.ceil(binary_bits / 8)

        # beta scale tensor
        beta_bytes = module.beta.numel() * 4

        # bias stays FP32 if present
        bias_bytes = 0
        if getattr(module, "bias", None) is not None:
            bias_bytes = module.bias.numel() * 4

        total_weights += n
        total_fp32_bytes += fp32_bytes
        total_binary_bits += binary_bits
        total_binary_bytes += binary_bytes
        total_beta_bytes += beta_bytes
        total_bias_bytes += bias_bytes

        layer_rows.append({
            "name": name,
            "module_type": type(module).__name__,
            "shape": list(module.b1_fp.shape),
            "num_weights": int(n),
            "fp32_bytes": int(fp32_bytes),
            "binary_bits_b1_b2": int(binary_bits),
            "binary_bytes_b1_b2": int(binary_bytes),
            "beta_bytes": int(beta_bytes),
            "bias_bytes": int(bias_bytes),
            "deploy_total_bytes": int(binary_bytes + beta_bytes + bias_bytes),
        })

    deploy_total = total_binary_bytes + total_beta_bytes + total_bias_bytes

    summary = {
        "binary_tws_layers": len(layer_rows),
        "total_weights": int(total_weights),

        "fp32_weight_bytes_equivalent": int(total_fp32_bytes),

        "binary_bits_b1_b2": int(total_binary_bits),
        "binary_bytes_b1_b2": int(total_binary_bytes),

        "beta_bytes": int(total_beta_bytes),
        "bias_bytes": int(total_bias_bytes),

        "deploy_total_bytes_binary_plus_beta_plus_bias": int(deploy_total),
        "deploy_total_MB": deploy_total / (1024 * 1024),

        "compression_vs_fp32_weights": total_fp32_bytes / max(1, deploy_total),
        "note": "This is estimated deployable Binary/TWS storage, not the PyTorch training checkpoint size.",
    }

    out = {
        "summary": summary,
        "layers": layer_rows,
        "source_checkpoint": CKPT,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=" * 80)
    print("Binary/TWS deployable size report")
    print("=" * 80)
    for k, v in summary.items():
        print(k, ":", v)

    print("\nTop 10 largest Binary/TWS layers:")
    top = sorted(layer_rows, key=lambda x: x["fp32_bytes"], reverse=True)[:10]
    for r in top:
        print(
            f"{r['name']} | {r['module_type']} | shape={r['shape']} | "
            f"binary_bytes={r['binary_bytes_b1_b2']} | "
            f"beta_bytes={r['beta_bytes']} | "
            f"bias_bytes={r['bias_bytes']} | "
            f"deploy_total={r['deploy_total_bytes']}"
        )

    print("\nSaved:", OUT_JSON)


if __name__ == "__main__":
    main()
