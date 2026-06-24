#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path

import torch


DEFAULT_SEARCH_ROOTS = [
    Path("/data/disk0/Home/worke/miniconda3/envs/whisper/ternary/LibriTTS"),
    Path("/data/disk0/Home/worke/miniconda3/envs/whisper/LibriTTS"),
    Path("/data/disk0/Home/worke/datasets/LibriTTS"),
    Path("/data/disk0/Home/worke/orpheus-tts/LibriTTS"),
]


def find_wav(utt_id: str, roots):
    name = f"{utt_id}.wav"
    for root in roots:
        if not root.is_dir():
            continue
        matches = list(root.rglob(name))
        if matches:
            return matches[0]
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Create ground-truth reference WAVs named sample_000.wav, sample_001.wav, ..."
    )
    parser.add_argument("--mel_dir", default="vocoder_mel_exports/fp32")
    parser.add_argument("--out_dir", default="ground_truth_refs_fp32mel")
    parser.add_argument("--max_files", type=int, default=0, help="0 means all sample_*.pt files.")
    parser.add_argument("--search_roots", nargs="*", default=[str(p) for p in DEFAULT_SEARCH_ROOTS])
    args = parser.parse_args()

    mel_dir = Path(args.mel_dir)
    out_dir = Path(args.out_dir)
    roots = [Path(p) for p in args.search_roots]

    mel_files = sorted(mel_dir.glob("sample_*.pt"))
    if args.max_files and args.max_files > 0:
        mel_files = mel_files[: args.max_files]
    if not mel_files:
        raise FileNotFoundError(f"No sample_*.pt files found in {mel_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing = []
    for mel_file in mel_files:
        data = torch.load(mel_file, map_location="cpu", weights_only=False)
        utt_id = data.get("utt_id")
        if not utt_id:
            missing.append((mel_file.name, "missing utt_id"))
            continue

        src = find_wav(utt_id, roots)
        if src is None:
            missing.append((mel_file.name, utt_id))
            continue

        dst = out_dir / f"{mel_file.stem}.wav"
        shutil.copy2(src, dst)
        copied += 1
        print(f"[OK] {mel_file.name} {utt_id} -> {dst}")

    print()
    print("Copied:", copied)
    print("Output ref dir:", out_dir)

    if missing:
        print("Missing:", len(missing))
        for item in missing[:20]:
            print("[MISS]", item[0], item[1])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
