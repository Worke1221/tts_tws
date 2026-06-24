#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.io.wavfile import write

from activation_quant_real_common import collect_wrapper_summaries, install_activation_wrappers
from mel_to_wav import CONFIG, CHECKPOINT, HIFIGAN_DIR, MAX_WAV_VALUE, load_hifigan, load_mel


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = w.readframes(n)
    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    return sr, audio


def compare_wavs(ref_path, test_path):
    sr_ref, ref = read_wav(ref_path)
    sr_test, test = read_wav(test_path)
    if sr_ref != sr_test:
        raise ValueError(f"Sample rate mismatch: {ref_path}={sr_ref}, {test_path}={sr_test}")
    n = min(ref.shape[0], test.shape[0])
    ref = ref[:n]
    test = test[:n]
    diff = ref - test
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff))) if n else 0.0
    ref_power = float(np.mean(ref ** 2)) if n else 0.0
    snr_db = float(10.0 * np.log10((ref_power + 1e-12) / (mse + 1e-12)))
    return {
        "samples": int(n),
        "duration_sec": float(n / sr_ref),
        "mse_vs_fp32_wav": mse,
        "mae_vs_fp32_wav": mae,
        "max_abs_vs_fp32_wav": max_abs,
        "snr_db_vs_fp32_wav": snr_db,
    }


def parse_kinds(text: str):
    return [x.strip().lower() for x in text.split(",") if x.strip()]


def save_wav(audio, sampling_rate, output):
    audio = np.asarray(audio, dtype=np.float32)
    bad_count = int(np.isnan(audio).sum() + np.isinf(audio).sum())
    finite_audio = audio[np.isfinite(audio)]
    raw_stats = {
        "bad_audio_values": bad_count,
        "raw_audio_min": float(finite_audio.min()) if finite_audio.size else 0.0,
        "raw_audio_max": float(finite_audio.max()) if finite_audio.size else 0.0,
        "raw_audio_mean": float(finite_audio.mean()) if finite_audio.size else 0.0,
        "raw_audio_std": float(finite_audio.std()) if finite_audio.size else 0.0,
    }
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    audio = np.clip(audio, -1.0, 1.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    write(str(output), int(sampling_rate), (audio * MAX_WAV_VALUE).astype(np.int16))
    raw_stats.update(
        {
            "saved_audio_min": float(audio.min()) if audio.size else 0.0,
            "saved_audio_max": float(audio.max()) if audio.size else 0.0,
            "saved_audio_mean": float(audio.mean()) if audio.size else 0.0,
            "saved_audio_std": float(audio.std()) if audio.size else 0.0,
        }
    )
    return raw_stats


def synthesize(generator, mel, sampling_rate, output):
    with torch.no_grad():
        audio = generator(mel).squeeze().detach().cpu().numpy()
    return save_wav(audio, sampling_rate, output)


def main():
    p = argparse.ArgumentParser(description="Evaluate HiFi-GAN with fixed real activation quantization boundaries.")
    p.add_argument("--mel_dir", required=True)
    p.add_argument("--mel_key", default="mel_pred", choices=["mel_gt", "mel_pred"])
    p.add_argument("--activation_scales", required=True)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--hifigan_dir", default=HIFIGAN_DIR)
    p.add_argument("--max_files", type=int, default=50)
    p.add_argument("--kinds", default="conv1d")
    p.add_argument("--include", default="")
    p.add_argument("--exclude_prefixes", default="")
    p.add_argument("--method_name", default="")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--out_json", required=True)
    p.add_argument("--out_csv", required=True)
    args = p.parse_args()

    with open(args.activation_scales, "r", encoding="utf-8") as f:
        scale_doc = json.load(f)
    scales = scale_doc["layers"]
    mode = scale_doc.get("mode", "actq")
    method = args.method_name or f"{Path(args.checkpoint).stem}_{mode}_act"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32_gen, h = load_hifigan(device, checkpoint=args.checkpoint, config=args.config, hifigan_dir=args.hifigan_dir)
    q_gen, _ = load_hifigan(device, checkpoint=args.checkpoint, config=args.config, hifigan_dir=args.hifigan_dir)

    installed = install_activation_wrappers(
        q_gen,
        scales=scales,
        kinds=parse_kinds(args.kinds),
        include=args.include or None,
        exclude_prefixes=parse_kinds(args.exclude_prefixes),
    )
    if not installed:
        raise RuntimeError("No activation wrappers installed. Check scales and layer filters.")

    mel_files = sorted(Path(args.mel_dir).glob("sample_*.pt"))[: args.max_files]
    if not mel_files:
        raise FileNotFoundError(f"No sample_*.pt files found in {args.mel_dir}")

    out_dir = Path(args.out_dir)
    rows = []
    print("[INFO] Device:", device)
    print("[INFO] Method:", method)
    print("[INFO] Installed wrappers:", len(installed))
    print("[INFO] Mel files:", len(mel_files))

    for i, mel_file in enumerate(mel_files):
        sample = mel_file.stem
        mel = load_mel(str(mel_file), mel_key=args.mel_key).to(device)

        fp32_wav = out_dir / "fp32" / f"{sample}.wav"
        q_wav = out_dir / method / f"{sample}.wav"
        fp32_stats = synthesize(fp32_gen, mel, getattr(h, "sampling_rate", 22050), fp32_wav)
        q_stats = synthesize(q_gen, mel, getattr(h, "sampling_rate", 22050), q_wav)
        metrics = compare_wavs(fp32_wav, q_wav)

        row = {
            "method": method,
            "activation_mode": mode,
            "mel_file": str(mel_file),
            "fp32_wav_file": str(fp32_wav),
            "wav_file": str(q_wav),
            **metrics,
            "fp32_bad_audio_values": fp32_stats["bad_audio_values"],
            "quant_bad_audio_values": q_stats["bad_audio_values"],
            "quant_saved_audio_std": q_stats["saved_audio_std"],
        }
        rows.append(row)
        print(
            f"[EVAL] {i + 1:04d}/{len(mel_files):04d} {sample} "
            f"MAE={metrics['mae_vs_fp32_wav']:.6f} "
            f"SNR={metrics['snr_db_vs_fp32_wav']:.2f}dB"
        )

    wrapper_summary = collect_wrapper_summaries(q_gen)
    finite_snr = [r["snr_db_vs_fp32_wav"] for r in rows if np.isfinite(r["snr_db_vs_fp32_wav"])]
    summary = {
        "method": method,
        "activation_mode": mode,
        "num_files": len(rows),
        "num_wrapped_layers": len(installed),
        "avg_mse_vs_fp32_wav": float(np.mean([r["mse_vs_fp32_wav"] for r in rows])),
        "avg_mae_vs_fp32_wav": float(np.mean([r["mae_vs_fp32_wav"] for r in rows])),
        "avg_max_abs_vs_fp32_wav": float(np.mean([r["max_abs_vs_fp32_wav"] for r in rows])),
        "avg_snr_db_vs_fp32_wav": float(np.mean(finite_snr)) if finite_snr else float("inf"),
        "total_quant_bad_audio_values": int(sum(r["quant_bad_audio_values"] for r in rows)),
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "rows": rows,
                "wrapped_layers": installed,
                "activation_layer_summary": wrapper_summary,
                "activation_scales": args.activation_scales,
                "note": "Activations are quantized to integer tensors and dequantized at PyTorch module boundaries for quality checking.",
            },
            f,
            indent=2,
        )

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSummary:")
    print(summary)
    print("Saved:", args.out_json)
    print("Saved:", args.out_csv)


if __name__ == "__main__":
    main()
