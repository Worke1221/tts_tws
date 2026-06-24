#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


DEFAULT_METHODS = [
    "int4_dequant",
    "ternary_dequant",
    "sparse_t0_dequant",
    "binary_tws_dequant",
        "binary_tws_kd_dequant",
]


def require_metric_packages():
    try:
        from pesq import pesq
    except Exception as e:
        pesq = None
        print("[WARN] PESQ unavailable:", e)
        print("       Install with: pip install pesq")

    try:
        from pystoi import stoi
    except Exception as e:
        stoi = None
        print("[WARN] STOI unavailable:", e)
        print("       Install with: pip install pystoi")

    return pesq, stoi


def load_mono(path: Path, target_sr: int):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        gcd = math.gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // gcd, sr // gcd)
    return audio.astype(np.float32), target_sr


def align(a, b):
    n = min(len(a), len(b))
    return a[:n], b[:n]


def safe_call(fn, *args, **kwargs):
    try:
        value = fn(*args, **kwargs)
        return float(value), ""
    except Exception as e:
        return float("nan"), str(e)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute PESQ/STOI for generated WAVs. By default, compares quantized "
            "methods against the fp32 generated WAVs as a proxy reference."
        )
    )
    parser.add_argument("--wav_root", default="dequant_quality_wavs_fixed_fp32mel")
    parser.add_argument("--ref_method", default="fp32")
    parser.add_argument(
        "--ref_dir",
        help="Optional external clean/reference WAV directory. Filenames must match method WAVs.",
    )
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    parser.add_argument("--max_files", type=int, default=0, help="0 means all common files.")
    parser.add_argument("--out_json", default="dequant_hifigan_pesq_stoi.json")
    parser.add_argument("--out_csv", default="dequant_hifigan_pesq_stoi.csv")
    args = parser.parse_args()

    pesq_fn, stoi_fn = require_metric_packages()
    if pesq_fn is None and stoi_fn is None:
        raise RuntimeError("Neither PESQ nor STOI is available. Install pesq and/or pystoi first.")

    wav_root = Path(args.wav_root)
    ref_dir = Path(args.ref_dir) if args.ref_dir else wav_root / args.ref_method
    if not ref_dir.is_dir():
        raise FileNotFoundError(ref_dir)

    rows = []
    for method in args.methods:
        method_dir = wav_root / method
        if not method_dir.is_dir():
            print(f"[SKIP] missing method directory: {method_dir}")
            continue

        names = sorted(set(p.name for p in method_dir.glob("*.wav")) & set(p.name for p in ref_dir.glob("*.wav")))
        if args.max_files and args.max_files > 0:
            names = names[: args.max_files]
        if not names:
            print(f"[SKIP] no common WAVs for {method}")
            continue

        for name in names:
            ref_path = ref_dir / name
            deg_path = method_dir / name

            ref16, _ = load_mono(ref_path, 16000)
            deg16, _ = load_mono(deg_path, 16000)
            ref16, deg16 = align(ref16, deg16)

            row = {
                "method": method,
                "wav_file": str(deg_path),
                "ref_file": str(ref_path),
                "duration_sec": len(ref16) / 16000.0,
            }

            if pesq_fn is not None:
                row["pesq_wb"], row["pesq_error"] = safe_call(pesq_fn, 16000, ref16, deg16, "wb")
            else:
                row["pesq_wb"], row["pesq_error"] = float("nan"), "pesq package missing"

            if stoi_fn is not None:
                row["stoi"], row["stoi_error"] = safe_call(stoi_fn, ref16, deg16, 16000, extended=False)
                row["estoi"], row["estoi_error"] = safe_call(stoi_fn, ref16, deg16, 16000, extended=True)
            else:
                row["stoi"], row["stoi_error"] = float("nan"), "pystoi package missing"
                row["estoi"], row["estoi_error"] = float("nan"), "pystoi package missing"

            rows.append(row)
            print(
                f"{method:20s} {name:16s} "
                f"PESQ={row['pesq_wb']:.3f} STOI={row['stoi']:.3f} ESTOI={row['estoi']:.3f}"
            )

    if not rows:
        raise RuntimeError("No metric rows computed.")

    summary = {}
    for method in sorted(set(row["method"] for row in rows)):
        mrows = [row for row in rows if row["method"] == method]
        summary[method] = {"num_files": len(mrows)}
        for key in ["pesq_wb", "stoi", "estoi"]:
            vals = np.array([row[key] for row in mrows], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            summary[method][f"avg_{key}"] = float(vals.mean()) if vals.size else float("nan")
            summary[method][f"std_{key}"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0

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
    if not args.ref_dir:
        print("\nNote: reference is fp32 generated audio, not ground-truth clean speech.")


if __name__ == "__main__":
    main()
