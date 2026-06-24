#!/usr/bin/env python3
"""
Prepare a blind end-to-end MOS listening package for the final A/B/C/D TTS systems.

Expected source WAV names
-------------------------
The script expects the output folder from:
    evaluate_joint_binary_tws_tts_vocoder.py --save_wavs

with files similar to:
    000_A_fp32voc_fp32mel.wav
    000_B_fp32voc_twsmel.wav
    000_C_twsvoc_fp32mel.wav
    000_D_twsvoc_twsmel.wav

Systems
-------
A: FP32 acoustic + FP32 vocoder
B: Binary/TWS acoustic + FP32 vocoder
C: FP32 acoustic + Binary/TWS vocoder
D: Binary/TWS acoustic + Binary/TWS vocoder

Outputs
-------
<out_dir>/
  audio/
    clip_001.wav
    ...
  mos_answer_key_blind.csv
  mos_scoring_sheet_for_listeners.csv
  mos_protocol.txt

The answer-key file must NOT be sent to listeners.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path
from typing import Dict, List


SYSTEM_PATTERNS = {
    "_A_": "A_FP32ac_FP32voc",
    "_B_": "B_TWSac_FP32voc",
    "_C_": "C_FP32ac_TWSvoc",
    "_D_": "D_TWSac_TWSvoc",
}


def classify_system(filename: str) -> str | None:
    for marker, system in SYSTEM_PATTERNS.items():
        if marker in filename:
            return system
    return None


def group_wavs_by_utterance(src_dir: Path) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {}
    for wav in sorted(src_dir.glob("*.wav")):
        idx = wav.name.split("_", 1)[0]
        groups.setdefault(idx, []).append(wav)
    return groups


def has_all_systems(files: List[Path]) -> bool:
    systems = {classify_system(p.name) for p in files}
    return set(systems) >= set(SYSTEM_PATTERNS.values())


def write_protocol(path: Path, num_utterances: int, num_clips: int) -> None:
    text = f"""End-to-end TTS MOS listening protocol
====================================

Study contents
--------------
- {num_utterances} held-out utterances
- 4 systems per utterance
- {num_clips} total blind audio clips

Listener instruction
--------------------
Please listen to each audio clip using headphones if possible.
Rate the naturalness/overall speech quality of each clip on a 1–5 scale:

5 = Excellent / very natural
4 = Good
3 = Fair
2 = Poor
1 = Bad / very unnatural

Fill only:
- mos_score_1_to_5
- listener_note (optional)

Do not attempt to infer the hidden system label.
Do not edit clip_id or audio_file.

Research systems hidden from listeners
--------------------------------------
A = FP32 acoustic + FP32 vocoder
B = Binary/TWS acoustic + FP32 vocoder
C = FP32 acoustic + Binary/TWS vocoder
D = Binary/TWS acoustic + Binary/TWS vocoder
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare blind end-to-end MOS package.")
    parser.add_argument(
        "--wav_dir",
        type=Path,
        default=Path("joint_binary_tws_vocoder_eval_final_test297/wav_samples"),
        help="Folder containing A/B/C/D generated WAV files.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("mos_listening_test_final"),
        help="Output MOS package directory.",
    )
    parser.add_argument(
        "--num_utterances",
        type=int,
        default=25,
        help="Number of held-out utterances to sample; total clips = 4x this number.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if not args.wav_dir.is_dir():
        raise FileNotFoundError(f"WAV directory not found: {args.wav_dir}")

    random.seed(args.seed)

    groups = group_wavs_by_utterance(args.wav_dir)
    valid_ids = sorted(idx for idx, files in groups.items() if has_all_systems(files))
    if len(valid_ids) < args.num_utterances:
        raise RuntimeError(
            f"Only {len(valid_ids)} complete A/B/C/D utterances found; "
            f"requested {args.num_utterances}."
        )

    selected_ids = sorted(random.sample(valid_ids, args.num_utterances))

    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    for old in audio_dir.glob("clip_*.wav"):
        old.unlink()

    answer_key_rows = []
    listener_rows = []
    clip_num = 1

    for idx in selected_ids:
        files = groups[idx][:]
        random.shuffle(files)

        for src in files:
            system = classify_system(src.name)
            if system is None:
                continue

            clip_id = f"clip_{clip_num:03d}"
            blind_name = f"{clip_id}.wav"
            dst = audio_dir / blind_name
            shutil.copy2(src, dst)

            answer_key_rows.append({
                "clip_id": clip_id,
                "audio_file": f"audio/{blind_name}",
                "hidden_system": system,
                "utterance_index": idx,
                "source_wav": src.name,
                "mos_score_1_to_5": "",
                "listener_note": "",
            })

            listener_rows.append({
                "clip_id": clip_id,
                "audio_file": f"audio/{blind_name}",
                "mos_score_1_to_5": "",
                "listener_note": "",
            })
            clip_num += 1

    random.shuffle(answer_key_rows)
    random.shuffle(listener_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    answer_key_path = args.out_dir / "mos_answer_key_blind.csv"
    with answer_key_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(answer_key_rows[0].keys()))
        writer.writeheader()
        writer.writerows(answer_key_rows)

    listener_path = args.out_dir / "mos_scoring_sheet_for_listeners.csv"
    with listener_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(listener_rows[0].keys()))
        writer.writeheader()
        writer.writerows(listener_rows)

    protocol_path = args.out_dir / "mos_protocol.txt"
    write_protocol(protocol_path, len(selected_ids), len(listener_rows))

    print("[DONE] MOS package prepared")
    print("Selected utterances:", len(selected_ids))
    print("Blind clips:", len(listener_rows))
    print("Audio folder:", audio_dir)
    print("Listener sheet:", listener_path)
    print("Answer key (keep private):", answer_key_path)
    print("Protocol:", protocol_path)


if __name__ == "__main__":
    main()
