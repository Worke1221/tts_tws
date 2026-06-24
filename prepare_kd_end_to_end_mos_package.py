#!/usr/bin/env python3
import argparse
import csv
import random
import shutil
from pathlib import Path


METHODS = ["INT4_PTQ", "TERNARY_KD", "BINARY_TWS_KD"]


def sample_id(path):
    return path.name.split("_", 1)[0]


def collect_complete_groups(wav_root, methods):
    by_sample = {}
    for method in methods:
        method_dir = wav_root / method
        if not method_dir.is_dir():
            raise FileNotFoundError(f"Missing method WAV folder: {method_dir}")
        for wav in sorted(method_dir.glob("*.wav")):
            by_sample.setdefault(sample_id(wav), {})[method] = wav

    return {
        sid: items
        for sid, items in sorted(by_sample.items())
        if all(method in items for method in methods)
    }


def write_protocol(path, methods, num_utterances, num_clips):
    text = f"""KD end-to-end TTS MOS listening protocol
========================================

Study contents
--------------
- {num_utterances} held-out utterances
- {len(methods)} systems per utterance
- {num_clips} total blind audio clips

Listener instruction
--------------------
Please listen to each clip using headphones if possible.
Rate overall speech naturalness/quality from 1 to 5:

5 = Excellent / very natural
4 = Good
3 = Fair
2 = Poor
1 = Bad / very unnatural

Fill only:
- mos_score_1_to_5
- listener_note, optional

Do not edit clip_id or audio_file.
Do not try to infer the hidden system.
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Prepare blind MOS package for KD end-to-end WAVs.")
    parser.add_argument("--wav_root", type=Path, default=Path("end_to_end_kd_methods/wavs"))
    parser.add_argument("--out_dir", type=Path, default=Path("mos_kd_end_to_end"))
    parser.add_argument("--num_utterances", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)
    groups = collect_complete_groups(args.wav_root, METHODS)
    if len(groups) < args.num_utterances:
        raise RuntimeError(
            f"Only {len(groups)} complete utterances found in {args.wav_root}; "
            f"requested {args.num_utterances}."
        )

    selected_ids = sorted(random.sample(list(groups.keys()), args.num_utterances))

    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for old in audio_dir.glob("clip_*.wav"):
        old.unlink()

    answer_rows = []
    listener_rows = []
    clip_num = 1
    for sid in selected_ids:
        methods = METHODS[:]
        random.shuffle(methods)
        for method in methods:
            src = groups[sid][method]
            clip_id = f"clip_{clip_num:03d}"
            dst = audio_dir / f"{clip_id}.wav"
            shutil.copy2(src, dst)
            answer_rows.append({
                "clip_id": clip_id,
                "audio_file": f"audio/{dst.name}",
                "hidden_method": method,
                "sample_index": sid,
                "source_wav": str(src),
                "mos_score_1_to_5": "",
                "listener_note": "",
            })
            listener_rows.append({
                "clip_id": clip_id,
                "audio_file": f"audio/{dst.name}",
                "mos_score_1_to_5": "",
                "listener_note": "",
            })
            clip_num += 1

    random.shuffle(answer_rows)
    random.shuffle(listener_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    answer_key = args.out_dir / "mos_answer_key_blind.csv"
    with answer_key.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(answer_rows[0].keys()))
        writer.writeheader()
        writer.writerows(answer_rows)

    listener_sheet = args.out_dir / "mos_scoring_sheet_for_listeners.csv"
    with listener_sheet.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(listener_rows[0].keys()))
        writer.writeheader()
        writer.writerows(listener_rows)

    protocol = args.out_dir / "mos_protocol.txt"
    write_protocol(protocol, METHODS, len(selected_ids), len(listener_rows))

    print("[DONE] KD MOS package prepared")
    print("Selected utterances:", len(selected_ids))
    print("Blind clips:", len(listener_rows))
    print("Audio folder:", audio_dir)
    print("Listener sheet:", listener_sheet)
    print("Answer key, keep private:", answer_key)
    print("Protocol:", protocol)


if __name__ == "__main__":
    main()
