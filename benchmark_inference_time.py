import time
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config_tts import Config
from data_libritts_mfa_pitch_energy import (
    LibriTTSMFAPitchEnergyDataset,
    collate_fn,
    vocab_size,
)
from fastspeech2_model_variance import FastSpeech2Variance

from quant_layers_ternary_qat import replace_linear_conv_with_ternary_qat
from quant_layers_binary_tws import replace_linear_conv_with_binary_tws
from quant_layers_sparse_ternary_qat import replace_linear_conv_with_sparse_ternary_qat


MODELS = {
    "FP32": {
        "ckpt": "fastspeech2_teacher_fp32_mfa_sil_norm_pe_best.pth",
        "type": "fp32",
    },
    "INT8_PTQ": {
        "ckpt": "fastspeech2_int8_ptq_dequant.pth",
        "type": "fp32",
    },
    "INT4_PTQ": {
        "ckpt": "fastspeech2_int4_ptq_dequant.pth",
        "type": "fp32",
    },
    "TERNARY_QAT": {
        "ckpt": "fastspeech2_ternary_qat.pth",
        "type": "ternary",
    },
    "SPARSE_TERNARY_T0P9": {
        "ckpt": "fastspeech2_sparse_ternary_qat_t0p9.pth",
        "type": "sparse_ternary",
    },
    "BINARY_TWS": {
        "ckpt": "fastspeech2_binary_tws_qat.pth",
        "type": "binary_tws",
    },
}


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


def build_model(name, info, device):
    ckpt_path = info["ckpt"]

    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Missing checkpoint for {name}: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = ckpt.get("vocab_size", vocab_size())

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)

    qtype = info["type"]

    if qtype == "ternary":
        qinfo = ckpt.get("quantization", {})
        model, _ = replace_linear_conv_with_ternary_qat(
            model,
            quantize_mel_proj=bool(qinfo.get("mel_proj_quantized", False)),
            per_channel=True,
        )

    elif qtype == "sparse_ternary":
        qinfo = ckpt.get("quantization", {})
        model, _ = replace_linear_conv_with_sparse_ternary_qat(
            model,
            quantize_mel_proj=bool(qinfo.get("mel_proj_quantized", False)),
            per_channel=True,
            threshold_mult=float(qinfo.get("threshold_mult", 0.9)),
        )

    elif qtype == "binary_tws":
        qinfo = ckpt.get("quantization", {})
        model, _ = replace_linear_conv_with_binary_tws(
            model,
            quantize_mel_proj=bool(qinfo.get("mel_proj_quantized", False)),
            per_channel=True,
        )

    model.load_state_dict(ckpt["model"], strict=False)
    model.to(device)
    model.eval()

    return model, config


def benchmark_one(model, loader, device, warmup=5, runs=30):
    times = []
    seen = 0

    with torch.no_grad():
        for batch in loader:
            text_ids = batch["text_ids"].to(device)
            duration = batch["duration"].to(device)
            pitch = batch["pitch"].to(device)
            energy = batch["energy"].to(device)
            text_mask = batch["text_mask"].to(device)
            text_pad_mask = batch["text_pad_mask"].to(device)
            mel = batch["mel"].to(device)

            mel_max_len = mel.size(1)

            if device == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()

            _ = model(
                text_ids=text_ids,
                duration=duration,
                pitch_target=pitch,
                energy_target=energy,
                mel_max_len=mel_max_len,
                text_mask=text_mask,
                text_pad_mask=text_pad_mask,
            )

            if device == "cuda":
                torch.cuda.synchronize()

            t1 = time.perf_counter()

            if seen >= warmup:
                times.append(t1 - t0)

            seen += 1

            if len(times) >= runs:
                break

    avg_sec = sum(times) / len(times)
    return {
        "avg_sec_per_sample": avg_sec,
        "avg_ms_per_sample": avg_sec * 1000,
        "runs": len(times),
    }


def main():
    config = Config()
    device = config.device

    print("=" * 90)
    print("Acoustic model inference time benchmark")
    print("=" * 90)
    print("Device:", device)
    print("Note: This measures mel prediction only. It excludes HiFi-GAN vocoder.")
    print("=" * 90)

    dataset = LibriTTSMFAPitchEnergyDataset(
        config=config,
        max_utts=80,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    results = {}

    for name, info in MODELS.items():
        print("\nBenchmarking:", name)

        try:
            model, _ = build_model(name, info, device)
            r = benchmark_one(model, loader, device)
            results[name] = r

            print(f"{name:25s}: {r['avg_ms_per_sample']:.3f} ms/sample")

        except Exception as e:
            print("FAILED:", name, e)
            results[name] = {
                "error": str(e),
            }

    with open("final_inference_time.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nSaved: final_inference_time.json")


if __name__ == "__main__":
    main()
