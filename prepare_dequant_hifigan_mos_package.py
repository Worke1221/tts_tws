#!/usr/bin/env python3
import argparse
import csv
import random
import shutil
from pathlib import Path


DEFAULT_METHODS = [
    "fp32",
    "int4_dequant",
    "ternary_dequant",
    "sparse_t0_dequant",
    "binary_tws_dequant",
]


def write_protocol(path: Path, num_samples: int, num_clips: int) -> None:
    text = f"""Blind MOS listening protocol
============================

Study contents
--------------
- {num_samples} utterances
- {num_clips} total blind audio clips

Listener instruction
--------------------
Listen using headphones if possible.
Rate each clip for naturalness / overall speech quality:

5 = Excellent
4 = Good
3 = Fair
2 = Poor
1 = Bad

Fill only:
- mos_score_1_to_5
- listener_note, optional

Do not edit clip_id or audio_file.
Do not try to infer the hidden system.
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a blind MOS listening package from method subfolders of generated WAVs."
    )
    parser.add_argument("--wav_root", default="dequant_quality_wavs_fixed_fp32mel")
    parser.add_argument("--out_dir", default="mos_dequant_hifigan_fp32mel")
    parser.add_argument("--max_samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    args = parser.parse_args()

    wav_root = Path(args.wav_root)
    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    if not wav_root.is_dir():
        raise FileNotFoundError(wav_root)

    method_to_files = {}
    for method in args.methods:
        method_dir = wav_root / method
        files = {p.name: p for p in sorted(method_dir.glob("*.wav"))}
        if not files:
            print(f"[SKIP] no WAVs for method {method}: {method_dir}")
            continue
        method_to_files[method] = files

    if len(method_to_files) < 2:
        raise RuntimeError("Need at least two methods with WAVs.")

    common_names = sorted(set.intersection(*(set(files) for files in method_to_files.values())))
    if not common_names:
        raise RuntimeError("No common WAV filenames across methods.")

    random.seed(args.seed)
    selected_names = sorted(random.sample(common_names, min(args.max_samples, len(common_names))))

    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    for old in audio_dir.glob("clip_*.wav"):
        old.unlink()

    clips = []
    clip_num = 1
    for sample_name in selected_names:
        methods = list(method_to_files.keys())
        random.shuffle(methods)
        for method in methods:
            src = method_to_files[method][sample_name]
            clip_id = f"clip_{clip_num:04d}"
            blind_name = f"{clip_id}.wav"
            dst = audio_dir / blind_name
            shutil.copy2(src, dst)
            clips.append({
                "clip_id": clip_id,
                "audio_file": f"audio/{blind_name}",
                "hidden_method": method,
                "sample_name": sample_name,
                "source_wav": str(src),
                "mos_score_1_to_5": "",
                "listener_note": "",
            })
            clip_num += 1

    random.shuffle(clips)

    answer_key = out_dir / "mos_answer_key_private.csv"
    with answer_key.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(clips[0].keys()))
        writer.writeheader()
        writer.writerows(clips)

    listener_rows = [
        {
            "clip_id": row["clip_id"],
            "audio_file": row["audio_file"],
            "mos_score_1_to_5": "",
            "listener_note": "",
        }
        for row in clips
    ]
    listener_sheet = out_dir / "mos_scoring_sheet_for_listeners.csv"
    with listener_sheet.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(listener_rows[0].keys()))
        writer.writeheader()
        writer.writerows(listener_rows)

    write_protocol(out_dir / "mos_protocol.txt", len(selected_names), len(clips))

    print("[DONE] MOS package prepared")
    print("WAV root:", wav_root)
    print("Methods:", ", ".join(method_to_files.keys()))
    print("Samples:", len(selected_names))
    print("Blind clips:", len(clips))
    print("Audio:", audio_dir)
    print("Listener sheet:", listener_sheet)
    print("Private answer key:", answer_key)
    print("Protocol:", out_dir / "mos_protocol.txt")


if __name__ == "__main__":
    main()
