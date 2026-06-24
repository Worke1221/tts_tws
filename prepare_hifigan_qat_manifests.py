#!/usr/bin/env python3
import argparse
import csv
import random
from pathlib import Path


def write_manifest(path: Path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mel_path"])
        writer.writeheader()
        for mel_path in files:
            writer.writerow({"mel_path": str(mel_path)})


def main():
    parser = argparse.ArgumentParser(description="Create train/val mel manifests for HiFi-GAN QAT.")
    parser.add_argument("--mel_dir", default="vocoder_mel_exports/fp32_mfa_pe_100batches")
    parser.add_argument("--out_dir", default="hifigan_int4_protected_qat")
    parser.add_argument("--val_count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    mel_dir = Path(args.mel_dir)
    files = sorted(mel_dir.glob("sample_*.pt"))
    if not files:
        raise FileNotFoundError(f"No sample_*.pt files found in {mel_dir}")

    rng = random.Random(args.seed)
    shuffled = list(files)
    rng.shuffle(shuffled)
    val_count = min(max(args.val_count, 1), len(shuffled) - 1)
    val_files = sorted(shuffled[:val_count])
    train_files = sorted(shuffled[val_count:])

    out_dir = Path(args.out_dir)
    train_manifest = out_dir / "train_manifest.csv"
    val_manifest = out_dir / "val_manifest.csv"
    write_manifest(train_manifest, train_files)
    write_manifest(val_manifest, val_files)

    print("Train files:", len(train_files), train_manifest)
    print("Val files:", len(val_files), val_manifest)


if __name__ == "__main__":
    main()
