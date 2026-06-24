#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
import wave
from pathlib import Path

import numpy as np


HIFIGAN_DIR = Path("/data/disk0/Home/worke/FastSpeech2/hifigan")

CHECKPOINTS = {
    "fp32": HIFIGAN_DIR / "generator_universal.pth.tar",
    "int8_dequant": HIFIGAN_DIR / "generator_universal_conv_int8_dequant_fp32.pth.tar",
    "int4_dequant": HIFIGAN_DIR / "generator_universal_conv_int4_dequant_fp32.pth.tar",
    "int4_protected_dequant": HIFIGAN_DIR / "generator_universal_conv_int4_protected_dequant_fp32.pth.tar",
    "int4_qat_protected_dequant": Path("hifigan_int4_protected_qat/hifigan_int4_qat_protected_best_dequant.pth.tar"),
    "int4_qat_protected_long_dequant": Path("hifigan_int4_protected_qat_long/hifigan_int4_qat_protected_best_dequant.pth.tar"),
    "int4_qat_kd_dequant": Path("hifigan_int4_qat_kd/hifigan_int4_qat_kd_best_dequant.pth.tar"),
    "ternary_dequant": HIFIGAN_DIR / "generator_universal_conv_ternary_dequant_fp32.pth.tar",
    "ternary_kd_dequant": Path("hifigan_ternary_kd/hifigan_ternary_kd_best_dequant.pth.tar"),
    "ternary_protected_qat_kd_dequant": Path("hifigan_ternary_protected_qat_kd/hifigan_ternary_protected_qat_kd_best_dequant.pth.tar"),
    "ternary_protected_qat_kd_long_exportfix_dequant": Path("hifigan_ternary_protected_qat_kd_long/hifigan_ternary_protected_qat_kd_long_best_dequant_exportfix.pth.tar"),
    "sparse_t0_dequant": HIFIGAN_DIR / "generator_universal_conv_sparse_t0_dequant_fp32.pth.tar",
    "binary_tws_dequant": HIFIGAN_DIR / "generator_universal_conv_binary_tws_dequant_fp32.pth.tar",
    "binary_tws_kd_dequant": Path("/data/disk0/Home/worke/miniconda3/envs/whisper/tts_tws/tts/hifigan_binary_tws_kd/hifigan_binary_tws_kd_best_dequant.pth.tar"),
}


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
    max_abs = float(np.max(np.abs(diff)))
    ref_power = float(np.mean(ref ** 2))
    snr_db = float(10.0 * np.log10((ref_power + 1e-12) / (mse + 1e-12)))

    return {
        "samples": int(n),
        "duration_sec": float(n / sr_ref),
        "mse_vs_fp32_wav": mse,
        "mae_vs_fp32_wav": mae,
        "max_abs_vs_fp32_wav": max_abs,
        "snr_db_vs_fp32_wav": snr_db,
    }


def synthesize(mel_file, mel_key, checkpoint, output_wav, stats_json):
    cmd = [
        "python",
        "mel_to_wav.py",
        "--mel_file",
        str(mel_file),
        "--mel_key",
        mel_key,
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(output_wav),
        "--stats_json",
        str(stats_json),
    ]
    subprocess.run(cmd, check=True)
    with open(stats_json, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Generate WAVs from dequantized HiFi-GAN checkpoints and compare against FP32 WAV output."
    )
    parser.add_argument("--mel_dir", default="vocoder_mel_exports/int4_ptq")
    parser.add_argument("--mel_key", default="mel_pred", choices=["mel_gt", "mel_pred"])
    parser.add_argument("--out_dir", default="dequant_quality_wavs")
    parser.add_argument("--max_files", type=int, default=5)
    parser.add_argument("--methods", nargs="*", default=list(CHECKPOINTS))
    parser.add_argument("--out_json", default="dequant_hifigan_quality.json")
    parser.add_argument("--out_csv", default="dequant_hifigan_quality.csv")
    args = parser.parse_args()

    mel_files = sorted(Path(args.mel_dir).glob("sample_*.pt"))[: args.max_files]
    if not mel_files:
        raise FileNotFoundError(f"No sample_*.pt files found in {args.mel_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for mel_file in mel_files:
        sample_name = mel_file.stem
        print("=" * 80)
        print("Sample:", sample_name)

        ref_wav = out_dir / "fp32" / f"{sample_name}.wav"
        ref_stats = out_dir / "fp32" / f"{sample_name}.stats.json"
        ref_wav.parent.mkdir(parents=True, exist_ok=True)

        if "fp32" in args.methods:
            ref_diag = synthesize(mel_file, args.mel_key, CHECKPOINTS["fp32"], ref_wav, ref_stats)
            ref_metrics = compare_wavs(ref_wav, ref_wav)

            rows.append({
                "method": "fp32",
                "mel_file": str(mel_file),
                "wav_file": str(ref_wav),
                "samples": ref_metrics["samples"],
                "duration_sec": ref_metrics["duration_sec"],
                "mse_vs_fp32_wav": 0.0,
                "mae_vs_fp32_wav": 0.0,
                "max_abs_vs_fp32_wav": 0.0,
                "snr_db_vs_fp32_wav": float("inf"),
                "bad_audio_values": int(ref_diag.get("bad_audio_values", 0)),
                "invalid_audio": bool(ref_diag.get("bad_audio_values", 0)),
                "saved_audio_std": float(ref_diag.get("saved_audio_std", 0.0)),
            })
        elif not ref_wav.exists():
            synthesize(mel_file, args.mel_key, CHECKPOINTS["fp32"], ref_wav, ref_stats)

        for method, checkpoint in CHECKPOINTS.items():
            if method == "fp32":
                continue
            if method not in args.methods:
                continue
            if not checkpoint.exists():
                print(f"[SKIP] missing checkpoint for {method}: {checkpoint}")
                continue

            wav_path = out_dir / method / f"{sample_name}.wav"
            stats_path = out_dir / method / f"{sample_name}.stats.json"
            wav_path.parent.mkdir(parents=True, exist_ok=True)

            diag = synthesize(mel_file, args.mel_key, checkpoint, wav_path, stats_path)
            metrics = compare_wavs(ref_wav, wav_path)

            row = {
                "method": method,
                "mel_file": str(mel_file),
                "wav_file": str(wav_path),
                **metrics,
                "bad_audio_values": int(diag.get("bad_audio_values", 0)),
                "invalid_audio": bool(diag.get("bad_audio_values", 0)),
                "saved_audio_std": float(diag.get("saved_audio_std", 0.0)),
            }
            rows.append(row)

            print(
                f"{method:20s} "
                f"MAE={metrics['mae_vs_fp32_wav']:.6f} "
                f"MSE={metrics['mse_vs_fp32_wav']:.6e} "
                f"SNR={metrics['snr_db_vs_fp32_wav']:.2f} dB "
                f"bad={row['bad_audio_values']}"
            )

    summary = {}
    for method in sorted({row["method"] for row in rows}):
        method_rows = [row for row in rows if row["method"] == method]
        finite_snr = [
            row["snr_db_vs_fp32_wav"]
            for row in method_rows
            if np.isfinite(row["snr_db_vs_fp32_wav"])
        ]
        summary[method] = {
            "num_files": len(method_rows),
            "num_invalid_audio_files": int(sum(1 for row in method_rows if row["invalid_audio"])),
            "total_bad_audio_values": int(sum(row["bad_audio_values"] for row in method_rows)),
            "avg_mse_vs_fp32_wav": float(np.mean([row["mse_vs_fp32_wav"] for row in method_rows])),
            "avg_mae_vs_fp32_wav": float(np.mean([row["mae_vs_fp32_wav"] for row in method_rows])),
            "avg_max_abs_vs_fp32_wav": float(np.mean([row["max_abs_vs_fp32_wav"] for row in method_rows])),
            "avg_snr_db_vs_fp32_wav": float(np.mean(finite_snr)) if finite_snr else float("inf"),
            "avg_saved_audio_std": float(np.mean([row["saved_audio_std"] for row in method_rows])),
        }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSummary:")
    for method, stats in summary.items():
        print(method, stats)
    print("\nSaved:", args.out_json)
    print("Saved:", args.out_csv)


if __name__ == "__main__":
    main()
