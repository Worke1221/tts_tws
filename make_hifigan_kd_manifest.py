#!/usr/bin/env python3
"""
Optional helper: create a simple mel-only CSV manifest for
train_hifigan_binary_tws_kd.py from a directory of mel .pt/.pth files.

Example:
python make_hifigan_kd_manifest.py \
  --mel_dir vocoder_mel_exports/fp32 \
  --output_csv manifests/hifigan_train_mels.csv \
  --max_files 4000
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


MEL_SUFFIXES = (".pt", ".pth")


def find_mel_files(mel_dir: Path) -> list[Path]:
    return sorted(path for path in mel_dir.rglob("*") if path.suffix.lower() in MEL_SUFFIXES)


def path_for_manifest(path: Path, absolute_paths: bool) -> str:
    if absolute_paths:
        return str(path.resolve())
    return str(path)


def main():
    p = argparse.ArgumentParser(
        description="Create a mel-only CSV manifest for train_hifigan_binary_tws_kd.py"
    )
    p.add_argument("--mel_dir", required=True, help="Directory containing .pt/.pth mel files")
    p.add_argument("--output_csv", required=True, help="CSV to write with a mel_path column")
    p.add_argument("--max_files", type=int, default=0, help="Limit rows written; 0 means all files")
    p.add_argument(
        "--absolute_paths",
        action="store_true",
        help="Write absolute mel paths so the manifest works from any working directory",
    )
    args = p.parse_args()

    mel_dir = Path(args.mel_dir)
    if not mel_dir.is_dir():
        raise FileNotFoundError(f"mel_dir does not exist or is not a directory: {mel_dir}")

    if args.max_files < 0:
        raise ValueError("--max_files must be >= 0")

    files = find_mel_files(mel_dir)
    if not files:
        raise FileNotFoundError(f"No .pt/.pth mel files found under: {mel_dir}")

    if args.max_files > 0:
        files = files[:args.max_files]
    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mel_path"])
        w.writeheader()
        for path in files:
            w.writerow({"mel_path": path_for_manifest(path, args.absolute_paths)})
    print(f"[DONE] Wrote {len(files)} rows to {out}")

if __name__ == "__main__":
    main()
