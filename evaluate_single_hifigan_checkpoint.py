#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mel_dir", required=True)
    ap.add_argument("--mel_key", default="mel_pred")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--method_name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_files", type=int, default=50)
    args = ap.parse_args()

    mel_files = sorted(Path(args.mel_dir).glob("sample_*.pt"))[:args.max_files]
    if not mel_files:
        raise FileNotFoundError(f"No sample_*.pt found in {args.mel_dir}")

    out_root = Path(args.out_dir) / args.method_name
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for mel_file in mel_files:
        wav_out = out_root / f"{mel_file.stem}.wav"
        stats_out = out_root / f"{mel_file.stem}.stats.json"

        cmd = [
            "python", "mel_to_wav.py",
            "--mel_file", str(mel_file),
            "--mel_key", args.mel_key,
            "--checkpoint", str(args.checkpoint),
            "--output", str(wav_out),
            "--stats_json", str(stats_out),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        stat = {}
        if stats_out.exists():
            stat = json.load(open(stats_out, "r", encoding="utf-8"))

        rows.append({
            "mel_file": str(mel_file),
            "wav_file": str(wav_out),
            "checkpoint": str(args.checkpoint),
            "method": args.method_name,
            **stat
        })

    summary_path = Path(args.out_dir) / f"{args.method_name}_summary.json"
    json.dump(rows, open(summary_path, "w", encoding="utf-8"), indent=2)
    print("Saved:", summary_path)

if __name__ == "__main__":
    main()
