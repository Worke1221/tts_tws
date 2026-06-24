#!/usr/bin/env python3
import argparse
import csv
import subprocess
from pathlib import Path


def valid_score(value):
    value = str(value).strip()
    return value in {"1", "2", "3", "4", "5"}


def play_audio(path, player):
    if not player:
        return
    try:
        subprocess.run([player, str(path)], check=False)
    except FileNotFoundError:
        print(f"[WARN] Audio player not found: {player}")


def main():
    parser = argparse.ArgumentParser(description="Interactively fill missing MOS scores.")
    parser.add_argument("--listener_csv", type=Path, required=True)
    parser.add_argument("--audio_root", type=Path, default=Path("mos_int4_binary_ternary"))
    parser.add_argument(
        "--player",
        default="aplay",
        help="Audio player command. Use empty string to disable playback.",
    )
    args = parser.parse_args()

    with args.listener_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else []

    if "mos_score_1_to_5" not in fieldnames:
        raise RuntimeError("Missing mos_score_1_to_5 column.")
    if "listener_note" not in fieldnames:
        fieldnames.append("listener_note")
        for row in rows:
            row.setdefault("listener_note", "")

    missing = [row for row in rows if not valid_score(row.get("mos_score_1_to_5", ""))]
    print(f"Rows: {len(rows)}")
    print(f"Missing/invalid scores: {len(missing)}")
    print("MOS scale: 5=Excellent, 4=Good, 3=Fair, 2=Poor, 1=Bad")
    print("Press Enter without a score to skip a clip. Type q to quit and save progress.")

    player = args.player.strip()
    for row in missing:
        clip_id = row.get("clip_id", "")
        audio_file = row.get("audio_file", "")
        audio_path = args.audio_root / audio_file

        print()
        print(f"{clip_id}: {audio_path}")
        if audio_path.exists():
            play_audio(audio_path, player)
        else:
            print(f"[WARN] Missing audio file: {audio_path}")

        score = input("Score 1-5: ").strip()
        if score.lower() == "q":
            break
        if not score:
            continue
        while not valid_score(score):
            score = input("Please enter 1, 2, 3, 4, 5, blank to skip, or q to quit: ").strip()
            if score.lower() == "q":
                break
            if not score:
                break
        if score.lower() == "q":
            break
        if valid_score(score):
            row["mos_score_1_to_5"] = score
            note = input("Optional note: ").strip()
            if note:
                row["listener_note"] = note

        with args.listener_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    filled = sum(valid_score(row.get("mos_score_1_to_5", "")) for row in rows)
    print()
    print(f"Saved: {args.listener_csv}")
    print(f"Valid scores now: {filled}/{len(rows)}")


if __name__ == "__main__":
    main()
