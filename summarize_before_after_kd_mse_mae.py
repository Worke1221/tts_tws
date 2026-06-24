#!/usr/bin/env python3
"""
Summarize MSE/MAE before and after KD for quantized TTS outputs.

Two comparisons are supported:
- mel: FastSpeech2 mel predictions vs FP32 mel predictions
- wav: end-to-end generated WAVs vs FP32 end-to-end WAVs

Default folders are chosen from the artifacts in this workspace. Missing KD
folders are reported in the CSV with status="missing".
"""

from __future__ import annotations

import argparse
import csv
import json
import wave
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch


MEL_REF = Path("vocoder_mel_exports/fp32")
MEL_METHODS = {
    "INT8": {
        "before": Path("vocoder_mel_exports/int8_ptq"),
        "after": Path("vocoder_mel_exports/int8_kd"),
    },
    "INT4": {
        "before": Path("vocoder_mel_exports/int4_ptq"),
        "after": Path("vocoder_mel_exports/int4_kd"),
    },
    "Ternary": {
        "before": Path("vocoder_mel_exports/ternary_qat"),
        "after": Path("kd_results/mel_exports/ternary_kd"),
    },
    "Binary/TWS": {
        "before": Path("vocoder_mel_exports/binary_tws"),
        "after": Path("kd_results/mel_exports/binary_tws_kd"),
    },
}

WAV_REF = Path("full_rtf_wavs/FP32")
WAV_METHODS = {
    "INT8": {
        "before": Path("full_rtf_wavs/INT8_PTQ"),
        "after": Path("full_rtf_wavs/INT8_KD"),
    },
    "INT4": {
        "before": Path("full_rtf_wavs/INT4_PTQ"),
        "after": Path("full_rtf_wavs/INT4_KD"),
    },
    "Ternary": {
        "before": Path("full_rtf_wavs/TERNARY_QAT"),
        "after": Path("full_rtf_wavs/TERNARY_KD"),
    },
    "Binary/TWS": {
        "before": Path("full_rtf_wavs/BINARY_TWS"),
        "after": Path("full_rtf_wavs/BINARY_TWS_KD"),
    },
}


def load_mel(path: Path) -> torch.Tensor:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        for key in ("mel_pred", "mel", "mel_out"):
            if key in data:
                return data[key].float()
    if torch.is_tensor(data):
        return data.float()
    raise KeyError(f"Could not find mel tensor in {path}")


def load_pt(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def mel_pair_key(path: Path) -> str:
    try:
        data = load_pt(path)
        if isinstance(data, dict) and data.get("utt_id"):
            return str(data["utt_id"])
    except Exception:
        pass
    return path.name


def read_wav_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as f:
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
        raise ValueError(f"Unsupported WAV sample width {width} in {path}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


def common_files(ref_dir: Path, method_dir: Path, suffix: str) -> List[Tuple[Path, Path]]:
    refs = {p.name: p for p in ref_dir.glob(f"*{suffix}")}
    methods = {p.name: p for p in method_dir.glob(f"*{suffix}")}
    return [(refs[name], methods[name]) for name in sorted(refs.keys() & methods.keys())]


def common_mel_files(ref_dir: Path, method_dir: Path) -> List[Tuple[Path, Path]]:
    refs = {mel_pair_key(p): p for p in ref_dir.glob("*.pt")}
    methods = {mel_pair_key(p): p for p in method_dir.glob("*.pt")}
    return [(refs[key], methods[key]) for key in sorted(refs.keys() & methods.keys())]


def tensor_metrics(ref: torch.Tensor, pred: torch.Tensor) -> Tuple[float, float, float]:
    if ref.ndim >= 1 and pred.ndim >= 1:
        n = min(ref.shape[0], pred.shape[0])
        ref = ref[:n]
        pred = pred[:n]
    diff = pred.float() - ref.float()
    return float((diff ** 2).mean()), float(diff.abs().mean()), float(diff.abs().max())


def array_metrics(ref: np.ndarray, pred: np.ndarray) -> Tuple[float, float, float]:
    n = min(len(ref), len(pred))
    diff = pred[:n].astype(np.float64) - ref[:n].astype(np.float64)
    return float(np.mean(diff ** 2)), float(np.mean(np.abs(diff))), float(np.max(np.abs(diff)))


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def compare_mel(ref_dir: Path, method_dir: Path) -> Dict:
    pairs = common_mel_files(ref_dir, method_dir)
    rows = []
    for ref_path, pred_path in pairs:
        mse, mae, max_abs = tensor_metrics(load_mel(ref_path), load_mel(pred_path))
        rows.append({"sample": ref_path.name, "mse": mse, "mae": mae, "max_abs": max_abs})
    return summarize_rows(rows)


def compare_wav(ref_dir: Path, method_dir: Path) -> Dict:
    pairs = common_files(ref_dir, method_dir, ".wav")
    rows = []
    for ref_path, pred_path in pairs:
        mse, mae, max_abs = array_metrics(read_wav_mono(ref_path), read_wav_mono(pred_path))
        rows.append({"sample": ref_path.name, "mse": mse, "mae": mae, "max_abs": max_abs})
    return summarize_rows(rows)


def summarize_rows(rows: List[Dict]) -> Dict:
    return {
        "n": len(rows),
        "mse": mean(row["mse"] for row in rows),
        "mae": mean(row["mae"] for row in rows),
        "max_abs": mean(row["max_abs"] for row in rows),
        "samples": rows,
    }


def reduction(before: float, after: float) -> float:
    if before != before or after != after or before == 0:
        return float("nan")
    return (before - after) / before * 100.0


def add_summary_rows(task: str, ref_dir: Path, methods: Dict, compare_fn, detail_root: Path) -> List[Dict]:
    out = []
    detail_root.mkdir(parents=True, exist_ok=True)

    for method, dirs in methods.items():
        summaries = {}
        for stage, method_dir in dirs.items():
            if not ref_dir.exists() or not method_dir.exists():
                summaries[stage] = None
                out.append(
                    {
                        "task": task,
                        "method": method,
                        "stage": stage,
                        "status": "missing",
                        "ref_dir": str(ref_dir),
                        "method_dir": str(method_dir),
                        "n": 0,
                        "mse": "",
                        "mae": "",
                        "max_abs": "",
                        "mse_reduction_vs_before_pct": "",
                        "mae_reduction_vs_before_pct": "",
                    }
                )
                continue

            summary = compare_fn(ref_dir, method_dir)
            summaries[stage] = summary
            detail_path = detail_root / f"{task}_{method}_{stage}.json".replace("/", "_")
            detail_path.write_text(json.dumps(summary["samples"], indent=2), encoding="utf-8")
            out.append(
                {
                    "task": task,
                    "method": method,
                    "stage": stage,
                    "status": "ok" if summary["n"] else "no_common_files",
                    "ref_dir": str(ref_dir),
                    "method_dir": str(method_dir),
                    "n": summary["n"],
                    "mse": summary["mse"],
                    "mae": summary["mae"],
                    "max_abs": summary["max_abs"],
                    "mse_reduction_vs_before_pct": "",
                    "mae_reduction_vs_before_pct": "",
                }
            )

        before = summaries.get("before")
        after = summaries.get("after")
        if before and after:
            out.append(
                {
                    "task": task,
                    "method": method,
                    "stage": "after_vs_before",
                    "status": "ok" if before["n"] and after["n"] else "no_common_files",
                    "ref_dir": str(ref_dir),
                    "method_dir": "",
                    "n": min(before["n"], after["n"]),
                    "mse": "",
                    "mae": "",
                    "max_abs": "",
                    "mse_reduction_vs_before_pct": reduction(before["mse"], after["mse"]),
                    "mae_reduction_vs_before_pct": reduction(before["mae"], after["mae"]),
                }
            )

    return out


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task",
        "method",
        "stage",
        "status",
        "n",
        "mse",
        "mae",
        "max_abs",
        "mse_reduction_vs_before_pct",
        "mae_reduction_vs_before_pct",
        "ref_dir",
        "method_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize before/after KD MSE and MAE")
    parser.add_argument("--out", default="mse_mae_before_after_kd_summary.csv")
    parser.add_argument("--details_dir", default="mse_mae_before_after_kd_details")
    parser.add_argument("--mel", action="store_true", help="Only compute mel metrics")
    parser.add_argument("--wav", action="store_true", help="Only compute end-to-end WAV metrics")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    detail_root = Path(args.details_dir)
    run_mel = args.mel or not args.wav
    run_wav = args.wav or not args.mel

    if run_mel:
        rows.extend(add_summary_rows("mel", MEL_REF, MEL_METHODS, compare_mel, detail_root))
    if run_wav:
        rows.extend(add_summary_rows("wav", WAV_REF, WAV_METHODS, compare_wav, detail_root))

    write_csv(Path(args.out), rows)
    print(f"Saved summary: {args.out}")
    print(f"Saved per-sample details: {args.details_dir}")

    for row in rows:
        if row["stage"] in ("before", "after") and row["status"] == "ok":
            print(
                f"{row['task']:3s} {row['method']:10s} {row['stage']:6s} "
                f"n={row['n']} mse={float(row['mse']):.8e} mae={float(row['mae']):.8e}"
            )
        elif row["stage"] == "after_vs_before" and row["status"] == "ok":
            print(
                f"{row['task']:3s} {row['method']:10s} KD change: "
                f"MSE {float(row['mse_reduction_vs_before_pct']):.2f}% "
                f"MAE {float(row['mae_reduction_vs_before_pct']):.2f}%"
            )
        elif row["status"] == "missing":
            print(f"{row['task']:3s} {row['method']:10s} {row['stage']:6s} missing: {row['method_dir']}")


if __name__ == "__main__":
    main()
