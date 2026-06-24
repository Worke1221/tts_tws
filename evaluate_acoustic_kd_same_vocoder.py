#!/usr/bin/env python3
"""
Evaluate acoustic-model KD through the same FP32 HiFi-GAN vocoder.

This isolates the FastSpeech2 KD effect:
  FP32 acoustic mel      -> FP32 HiFi-GAN -> reference wav
  quantized before-KD mel -> FP32 HiFi-GAN -> before wav
  quantized after-KD mel  -> FP32 HiFi-GAN -> after wav

The script reports waveform metrics in three forms:
- raw: same start, cropped to common length
- aligned: cross-correlation alignment within a small lag window
- voiced: aligned comparison restricted to non-silent reference samples
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import wave
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from scipy.io.wavfile import write

from mel_to_wav import HIFIGAN_DIR, CHECKPOINT, CONFIG, MAX_WAV_VALUE, load_hifigan, load_mel


DEFAULT_METHODS = {
    "ternary": {
        "before": Path("vocoder_mel_exports/ternary_qat"),
        "after": Path("kd_results/mel_exports/ternary_kd"),
    },
    "binary_tws": {
        "before": Path("vocoder_mel_exports/binary_tws"),
        "after": Path("kd_results/mel_exports/binary_tws_kd"),
    },
    "sparse_ternary_t0p9": {
        "before": Path("vocoder_mel_exports/sparse_ternary_qat_t0p9"),
        "after": Path("kd_results/mel_exports/sparse_ternary_t0p9_kd"),
    },
}


def load_pt(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def pair_key(path: Path) -> str:
    try:
        data = load_pt(path)
        if isinstance(data, dict) and data.get("utt_id"):
            return str(data["utt_id"])
    except Exception:
        pass
    return path.name


def safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return name or "sample"


def discover_common_triplets(ref_dir: Path, before_dir: Path, after_dir: Path) -> List[Tuple[str, Path, Path, Path]]:
    refs = {pair_key(p): p for p in ref_dir.glob("*.pt")}
    before = {pair_key(p): p for p in before_dir.glob("*.pt")}
    after = {pair_key(p): p for p in after_dir.glob("*.pt")}
    keys = sorted(refs.keys() & before.keys() & after.keys())
    return [(key, refs[key], before[key], after[key]) for key in keys]


def synthesize(generator, device: str, mel_path: Path, mel_key: str, wav_path: Path, sample_rate: int) -> Dict:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    mel = load_mel(str(mel_path), mel_key=mel_key).to(device)

    with torch.no_grad():
        audio = generator(mel).squeeze().detach().cpu().numpy()

    bad_values = int(np.isnan(audio).sum() + np.isinf(audio).sum())
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
    write(str(wav_path), sample_rate, (audio * MAX_WAV_VALUE).astype(np.int16))

    return {
        "mel_min": float(mel.min().item()),
        "mel_max": float(mel.max().item()),
        "mel_mean": float(mel.mean().item()),
        "mel_std": float(mel.std().item()),
        "audio_samples": int(audio.shape[0]),
        "audio_std": float(audio.std()) if audio.size else 0.0,
        "bad_audio_values": bad_values,
    }


def read_wav(path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as f:
        sr = f.getframerate()
        channels = f.getnchannels()
        width = f.getsampwidth()
        frames = f.getnframes()
        raw = f.readframes(frames)

    if width == 1:
        audio = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    elif width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {width}: {path}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return sr, audio.astype(np.float64)


def crop_pair(ref: np.ndarray, pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(ref), len(pred))
    return ref[:n], pred[:n]


def align_pair(ref: np.ndarray, pred: np.ndarray, max_lag: int) -> Tuple[np.ndarray, np.ndarray, int]:
    ref_c, pred_c = crop_pair(ref, pred)
    if not len(ref_c) or not len(pred_c) or max_lag <= 0:
        return ref_c, pred_c, 0

    ref_z = ref_c - np.mean(ref_c)
    pred_z = pred_c - np.mean(pred_c)
    corr = np.correlate(ref_z, pred_z, mode="full")
    center = len(pred_z) - 1
    lo = max(0, center - max_lag)
    hi = min(len(corr), center + max_lag + 1)
    lag = int(np.argmax(corr[lo:hi]) + lo - center)

    if lag > 0:
        ref_a = ref_c[lag:]
        pred_a = pred_c[: len(ref_a)]
    elif lag < 0:
        pred_a = pred_c[-lag:]
        ref_a = ref_c[: len(pred_a)]
    else:
        ref_a, pred_a = ref_c, pred_c

    ref_a, pred_a = crop_pair(ref_a, pred_a)
    return ref_a, pred_a, lag


def metrics(ref: np.ndarray, pred: np.ndarray, eps: float = 1e-12) -> Dict:
    ref, pred = crop_pair(ref, pred)
    if len(ref) == 0:
        return {"n": 0, "mse": float("nan"), "mae": float("nan"), "max_abs": float("nan"), "snr_db": float("nan")}
    diff = pred - ref
    mse = float(np.mean(diff ** 2))
    ref_power = float(np.mean(ref ** 2))
    return {
        "n": int(len(ref)),
        "mse": mse,
        "mae": float(np.mean(np.abs(diff))),
        "max_abs": float(np.max(np.abs(diff))),
        "snr_db": float(10.0 * np.log10((ref_power + eps) / (mse + eps))),
    }


def voiced_metrics(ref: np.ndarray, pred: np.ndarray, threshold: float) -> Dict:
    ref, pred = crop_pair(ref, pred)
    mask = np.abs(ref) >= threshold
    if not np.any(mask):
        return {"n": 0, "mse": float("nan"), "mae": float("nan"), "max_abs": float("nan"), "snr_db": float("nan")}
    return metrics(ref[mask], pred[mask])


def prefix_metrics(prefix: str, values: Dict) -> Dict:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def reduction(before: float, after: float) -> float:
    if not np.isfinite(before) or not np.isfinite(after) or before == 0:
        return float("nan")
    return float((before - after) / before * 100.0)


def compare_pair(ref_wav: Path, pred_wav: Path, max_lag_samples: int, voiced_threshold: float) -> Dict:
    sr_ref, ref = read_wav(ref_wav)
    sr_pred, pred = read_wav(pred_wav)
    if sr_ref != sr_pred:
        raise ValueError(f"Sample-rate mismatch: {ref_wav}={sr_ref}, {pred_wav}={sr_pred}")

    raw_ref, raw_pred = crop_pair(ref, pred)
    aligned_ref, aligned_pred, lag = align_pair(ref, pred, max_lag_samples)

    out = {"sample_rate": sr_ref, "alignment_lag_samples": lag}
    out.update(prefix_metrics("raw", metrics(raw_ref, raw_pred)))
    out.update(prefix_metrics("aligned", metrics(aligned_ref, aligned_pred)))
    out.update(prefix_metrics("voiced", voiced_metrics(aligned_ref, aligned_pred, voiced_threshold)))
    return out


def summarize(rows: List[Dict]) -> Dict:
    summary = {}
    for stage in sorted({row["stage"] for row in rows}):
        stage_rows = [row for row in rows if row["stage"] == stage]
        summary[stage] = {
            "n": len(stage_rows),
            "raw_mse": mean(row["raw_mse"] for row in stage_rows),
            "raw_mae": mean(row["raw_mae"] for row in stage_rows),
            "aligned_mse": mean(row["aligned_mse"] for row in stage_rows),
            "aligned_mae": mean(row["aligned_mae"] for row in stage_rows),
            "voiced_mse": mean(row["voiced_mse"] for row in stage_rows),
            "voiced_mae": mean(row["voiced_mae"] for row in stage_rows),
            "aligned_snr_db": mean(row["aligned_snr_db"] for row in stage_rows),
            "voiced_snr_db": mean(row["voiced_snr_db"] for row in stage_rows),
            "bad_audio_values": int(sum(row["bad_audio_values"] for row in stage_rows)),
        }

    if "before" in summary and "after" in summary:
        summary["after_vs_before"] = {
            "raw_mse_reduction_pct": reduction(summary["before"]["raw_mse"], summary["after"]["raw_mse"]),
            "raw_mae_reduction_pct": reduction(summary["before"]["raw_mae"], summary["after"]["raw_mae"]),
            "aligned_mse_reduction_pct": reduction(summary["before"]["aligned_mse"], summary["after"]["aligned_mse"]),
            "aligned_mae_reduction_pct": reduction(summary["before"]["aligned_mae"], summary["after"]["aligned_mae"]),
            "voiced_mse_reduction_pct": reduction(summary["before"]["voiced_mse"], summary["after"]["voiced_mse"]),
            "voiced_mae_reduction_pct": reduction(summary["before"]["voiced_mae"], summary["after"]["voiced_mae"]),
        }
    return summary


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate KD acoustic mels through the same FP32 HiFi-GAN")
    parser.add_argument("--method", choices=sorted(DEFAULT_METHODS), default="ternary")
    parser.add_argument("--ref_mel_dir", type=Path, default=Path("vocoder_mel_exports/fp32"))
    parser.add_argument("--before_mel_dir", type=Path)
    parser.add_argument("--after_mel_dir", type=Path)
    parser.add_argument("--mel_key", default="mel_pred", choices=["mel_gt", "mel_pred"])
    parser.add_argument("--out_dir", type=Path, default=Path("same_vocoder_acoustic_kd_eval"))
    parser.add_argument("--max_files", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path, default=Path(CHECKPOINT))
    parser.add_argument("--config", type=Path, default=Path(CONFIG))
    parser.add_argument("--hifigan_dir", type=Path, default=Path(HIFIGAN_DIR))
    parser.add_argument("--max_lag_ms", type=float, default=50.0)
    parser.add_argument("--voiced_threshold", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    method_dirs = DEFAULT_METHODS[args.method]
    before_dir = args.before_mel_dir or method_dirs["before"]
    after_dir = args.after_mel_dir or method_dirs["after"]

    triplets = discover_common_triplets(args.ref_mel_dir, before_dir, after_dir)[: args.max_files]
    if not triplets:
        raise FileNotFoundError(
            f"No common .pt files found across {args.ref_mel_dir}, {before_dir}, and {after_dir}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator, h = load_hifigan(
        device,
        checkpoint=str(args.checkpoint),
        config=str(args.config),
        hifigan_dir=str(args.hifigan_dir),
    )
    sample_rate = int(h.sampling_rate)
    max_lag_samples = int(round(sample_rate * args.max_lag_ms / 1000.0))

    rows = []
    wav_root = args.out_dir / args.method / "wavs"
    for key, ref_mel, before_mel, after_mel in triplets:
        sample = safe_name(Path(key).stem)
        print(f"[INFO] Synthesizing {sample}", flush=True)
        ref_wav = wav_root / "fp32_ref" / f"{sample}.wav"
        before_wav = wav_root / "before_kd" / f"{sample}.wav"
        after_wav = wav_root / "after_kd" / f"{sample}.wav"

        print("  - FP32 reference mel -> FP32 HiFi-GAN", flush=True)
        ref_diag = synthesize(generator, device, ref_mel, args.mel_key, ref_wav, sample_rate)
        print("  - before-KD mel -> same FP32 HiFi-GAN", flush=True)
        before_diag = synthesize(generator, device, before_mel, args.mel_key, before_wav, sample_rate)
        print("  - after-KD mel -> same FP32 HiFi-GAN", flush=True)
        after_diag = synthesize(generator, device, after_mel, args.mel_key, after_wav, sample_rate)

        for stage, mel_path, wav_path, diag in (
            ("before", before_mel, before_wav, before_diag),
            ("after", after_mel, after_wav, after_diag),
        ):
            row = {
                "method": args.method,
                "stage": stage,
                "sample_key": key,
                "ref_mel": str(ref_mel),
                "method_mel": str(mel_path),
                "ref_wav": str(ref_wav),
                "method_wav": str(wav_path),
                "bad_audio_values": int(ref_diag["bad_audio_values"] + diag["bad_audio_values"]),
                "method_audio_std": diag["audio_std"],
            }
            row.update(compare_pair(ref_wav, wav_path, max_lag_samples, args.voiced_threshold))
            rows.append(row)

    summary = summarize(rows)
    payload = {
        "config": {
            "method": args.method,
            "ref_mel_dir": str(args.ref_mel_dir),
            "before_mel_dir": str(before_dir),
            "after_mel_dir": str(after_dir),
            "mel_key": args.mel_key,
            "checkpoint": str(args.checkpoint),
            "sample_rate": sample_rate,
            "max_lag_ms": args.max_lag_ms,
            "voiced_threshold": args.voiced_threshold,
        },
        "summary": summary,
        "rows": rows,
    }

    out_json = args.out_dir / f"{args.method}_same_vocoder_summary.json"
    out_csv = args.out_dir / f"{args.method}_same_vocoder_detail.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(out_csv, rows)

    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_json}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
