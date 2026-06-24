# quantize_int8_ptq_mfa_pe.py
#
# INT8 PTQ for FastSpeech2 variance acoustic model.
# This script quantizes selected Linear/Conv1d weights to INT8,
# dequantizes them back for normal PyTorch inference, and also
# saves packed INT8 tensors for model-size reporting.
#
# Vocoder is NOT quantized.

import os
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from config_tts import Config
from fastspeech2_model_variance import FastSpeech2Variance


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


def symmetric_int8_per_output_channel(weight: torch.Tensor, ch_axis: int = 0):
    """
    Per-output-channel symmetric INT8 quantization.

    For Linear: weight shape [out_features, in_features], ch_axis=0
    For Conv1d: weight shape [out_channels, in_channels, kernel], ch_axis=0

    Returns:
        qweight: int8
        scale: fp32 tensor broadcastable to weight
        dequant: fp32 quant-dequant weight
    """
    w = weight.detach().float().cpu()

    reduce_dims = [i for i in range(w.dim()) if i != ch_axis]
    max_abs = w.abs().amax(dim=reduce_dims, keepdim=True)

    scale = max_abs / 127.0
    scale = torch.clamp(scale, min=1e-8)

    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    deq = q.float() * scale

    return q, scale.float(), deq.float()


def should_quantize_param(name: str, skip_mel_proj=True):
    """
    Conservative default:
    - Quantize encoder/decoder FFN linear layers
    - Quantize attention projection weights
    - Quantize variance predictor conv/linear layers
    - Keep embeddings, LayerNorm, and final mel projection FP32 by default
    """
    lower = name.lower()

    if "phoneme_emb" in lower:
        return False

    if "norm" in lower or "layer_norm" in lower:
        return False

    if skip_mel_proj and "mel_proj" in lower:
        return False

    if not lower.endswith(".weight"):
        return False

    return True


def get_module_by_name(model: nn.Module, module_name: str):
    modules = dict(model.named_modules())
    return modules.get(module_name, None)


def quantize_model_weights(model: nn.Module, skip_mel_proj=True):
    state = model.state_dict()
    new_state = {}
    packed = {}
    report = []

    total_fp32_bytes = 0
    total_int8_bytes = 0
    total_scale_bytes = 0
    quantized_param_count = 0

    for name, tensor in state.items():
        new_state[name] = tensor.clone()

        if not should_quantize_param(name, skip_mel_proj=skip_mel_proj):
            continue

        module_name = name.rsplit(".", 1)[0]
        module = get_module_by_name(model, module_name)

        if not isinstance(module, (nn.Linear, nn.Conv1d)):
            continue

        q, scale, deq = symmetric_int8_per_output_channel(tensor, ch_axis=0)

        new_state[name] = deq.to(tensor.device).type_as(tensor)

        packed[name] = {
            "qweight": q,
            "scale": scale,
            "original_shape": list(tensor.shape),
            "module_type": type(module).__name__,
            "quantization": "symmetric_int8_per_output_channel",
            "ch_axis": 0,
        }

        fp32_bytes = tensor.numel() * 4
        int8_bytes = q.numel()
        scale_bytes = scale.numel() * 4

        total_fp32_bytes += fp32_bytes
        total_int8_bytes += int8_bytes
        total_scale_bytes += scale_bytes
        quantized_param_count += 1

        mse = torch.mean((tensor.detach().cpu().float() - deq.float()) ** 2).item()
        mae = torch.mean((tensor.detach().cpu().float() - deq.float()).abs()).item()

        report.append({
            "name": name,
            "module_type": type(module).__name__,
            "shape": list(tensor.shape),
            "fp32_bytes": fp32_bytes,
            "int8_bytes": int8_bytes,
            "scale_bytes": scale_bytes,
            "mse": mse,
            "mae": mae,
        })

    summary = {
        "quantized_param_count": quantized_param_count,
        "quantized_fp32_bytes": total_fp32_bytes,
        "packed_int8_weight_bytes": total_int8_bytes,
        "scale_bytes": total_scale_bytes,
        "packed_total_bytes": total_int8_bytes + total_scale_bytes,
        "compression_ratio_for_quantized_weights": (
            total_fp32_bytes / max(1, total_int8_bytes + total_scale_bytes)
        ),
        "skip_mel_proj": skip_mel_proj,
    }

    return new_state, packed, report, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fp32_ckpt",
        default="fastspeech2_teacher_fp32_mfa_sil_norm_pe_best.pth",
        help="Input FP32 teacher checkpoint",
    )
    parser.add_argument(
        "--out_ckpt",
        default="fastspeech2_int8_ptq_dequant.pth",
        help="Output INT8 PTQ checkpoint with dequantized FP32 weights for PyTorch inference",
    )
    parser.add_argument(
        "--packed_out",
        default="fastspeech2_int8_ptq_packed.pt",
        help="Packed INT8 weights and scales for storage-size analysis",
    )
    parser.add_argument(
        "--report_out",
        default="int8_ptq_report.json",
        help="JSON report",
    )
    parser.add_argument(
        "--quantize_mel_proj",
        action="store_true",
        help="Also quantize final mel projection. Default keeps it FP32 for quality.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.fp32_ckpt):
        raise FileNotFoundError(f"Missing FP32 checkpoint: {args.fp32_ckpt}")

    device = "cpu"

    ckpt = torch.load(args.fp32_ckpt, map_location=device, weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))

    vocab_size = ckpt.get("vocab_size", getattr(config, "vocab_size", 72))
    config.vocab_size = vocab_size

    print("=" * 70)
    print("INT8 PTQ for FastSpeech2 acoustic model")
    print("=" * 70)
    print("Input checkpoint:", args.fp32_ckpt)
    print("Vocab size:", vocab_size)
    print("Quantize mel_proj:", args.quantize_mel_proj)

    model = FastSpeech2Variance(config, vocab_size=vocab_size).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    new_state, packed, report, summary = quantize_model_weights(
        model,
        skip_mel_proj=not args.quantize_mel_proj,
    )

    out_ckpt = {
        "model": new_state,
        "config": ckpt.get("config", vars(config)),
        "vocab_size": vocab_size,
        "source_fp32_ckpt": args.fp32_ckpt,
        "quantization": {
            "type": "INT8 PTQ",
            "method": "symmetric per-output-channel weight-only quantization",
            "runtime": "dequantized weights for PyTorch inference",
            "vocoder_quantized": False,
            "mel_proj_quantized": args.quantize_mel_proj,
        },
        "summary": summary,
    }

    torch.save(out_ckpt, args.out_ckpt)
    torch.save(
        {
            "packed": packed,
            "summary": summary,
            "source_fp32_ckpt": args.fp32_ckpt,
        },
        args.packed_out,
    )

    with open(args.report_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "layers": report,
            },
            f,
            indent=2,
        )

    print("\nSaved INT8 dequant checkpoint:", args.out_ckpt)
    print("Saved packed INT8 weights:", args.packed_out)
    print("Saved report:", args.report_out)

    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\nTop 10 largest quantized layers:")
    report_sorted = sorted(report, key=lambda x: x["fp32_bytes"], reverse=True)
    for r in report_sorted[:10]:
        print(
            f"  {r['name']} | {r['module_type']} | "
            f"shape={r['shape']} | mse={r['mse']:.3e} | mae={r['mae']:.3e}"
        )


if __name__ == "__main__":
    main()
