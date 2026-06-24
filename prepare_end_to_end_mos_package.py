import argparse
import csv
import random
import shutil
from pathlib import Path


SYSTEM_MAP = {
    "_A_": "FP32_Acoustic_FP32_Vocoder",
    "_B_": "BinaryTWS_Acoustic_FP32_Vocoder",
    "_C_": "FP32_Acoustic_BinaryTWS_Vocoder",
    "_D_": "BinaryTWS_Acoustic_BinaryTWS_Vocoder",
}


def identify_method(filename: str):
    for key, method in SYSTEM_MAP.items():
        if key in filename:
            return method
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--num_utterances", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)

    wav_dir = Path(args.wav_dir)
    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"

    if not wav_dir.exists():
        raise FileNotFoundError(f"WAV folder not found: {wav_dir}")

    audio_dir.mkdir(parents=True, exist_ok=True)

    # Remove old clips if regenerating
    for old in audio_dir.glob("*.wav"):
        old.unlink()

    groups = {}

    for wav in sorted(wav_dir.glob("*.wav")):
        method = identify_method(wav.name)
        if method is None:
            continue

        sample_id = wav.name.split("_", 1)[0]
        groups.setdefault(sample_id, []).append((wav, method))

    valid_groups = []
    for sample_id, items in groups.items():
        methods = {method for _, method in items}
        if len(methods) == 4:
            valid_groups.append((sample_id, items))

    if len(valid_groups) < args.num_utterances:
        raise RuntimeError(
            f"Only {len(valid_groups)} valid 4-system utterances found, "
            f"but {args.num_utterances} requested."
        )

    selected = random.sample(valid_groups, args.num_utterances)
    selected.sort(key=lambda x: x[0])

    blind_rows = []
    listener_rows = []

    clip_counter = 1
    researcher_sample_counter = 1

    for original_sample_id, items in selected:
        new_sample = f"sample_{researcher_sample_counter:03d}"

        for wav, method in sorted(items, key=lambda x: x[1]):
            clip_name = f"clip_{clip_counter:03d}.wav"
            clip_id = f"clip_{clip_counter:03d}"

            shutil.copy2(wav, audio_dir / clip_name)

            blind_rows.append({
                "clip_id": clip_id,
                "audio_file": f"audio/{clip_name}",
                "listener_id": "L1",
                "method": method,
                "sample": new_sample,
                "original_sample": original_sample_id,
                "score": "",
                "comment": "",
            })

            listener_rows.append({
                "clip_id": clip_id,
                "audio_file": f"audio/{clip_name}",
                "score": "",
                "comment": "",
            })

            clip_counter += 1

        researcher_sample_counter += 1

    # Shuffle listener-facing order
    random.shuffle(listener_rows)

    out_dir.mkdir(parents=True, exist_ok=True)

    blind_csv = out_dir / "mos_scoring_sheet_blind.csv"
    with blind_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id",
                "audio_file",
                "listener_id",
                "method",
                "sample",
                "original_sample",
                "score",
                "comment",
            ],
        )
        writer.writeheader()
        writer.writerows(blind_rows)

    listener_csv = out_dir / "mos_scoring_sheet_for_listeners.csv"
    with listener_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["clip_id", "audio_file", "score", "comment"],
        )
        writer.writeheader()
        writer.writerows(listener_rows)

    print("[DONE] End-to-end MOS package prepared.")
    print("Selected utterances:", args.num_utterances)
    print("Total audio clips:", len(listener_rows))
    print("Audio folder:", audio_dir)
    print("Private blind sheet:", blind_csv)
    print("Listener sheet:", listener_csv)


if __name__ == "__main__":
    main()
