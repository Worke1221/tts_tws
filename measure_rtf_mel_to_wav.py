import argparse
import glob
import json
import subprocess
import time
import wave
from pathlib import Path


def wav_duration_sec(path):
    with wave.open(str(path), "rb") as w:
        frames = w.getnframes()
        sr = w.getframerate()
        return frames / float(sr)


def run_one(mel_file, mel_key, output_wav):
    cmd = [
        "python",
        "mel_to_wav.py",
        "--mel_file",
        str(mel_file),
        "--mel_key",
        mel_key,
        "--output",
        str(output_wav),
    ]

    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    t1 = time.perf_counter()

    synth_time = t1 - t0
    duration = wav_duration_sec(output_wav)
    rtf = synth_time / max(duration, 1e-8)

    return synth_time, duration, rtf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mel_dir", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--mel_key", default="mel_pred")
    parser.add_argument("--out_dir", default="rtf_wavs")
    parser.add_argument("--max_files", type=int, default=5)
    parser.add_argument("--out_json", default="rtf_results.json")
    args = parser.parse_args()

    mel_files = sorted(glob.glob(f"{args.mel_dir}/sample_*.pt"))[: args.max_files]

    if not mel_files:
        raise FileNotFoundError(f"No sample_*.pt files found in {args.mel_dir}")

    out_dir = Path(args.out_dir) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    print("=" * 80)
    print("RTF measurement")
    print("=" * 80)
    print("Method:", args.method)
    print("Mel dir:", args.mel_dir)
    print("Mel key:", args.mel_key)

    for mel_file in mel_files:
        mel_path = Path(mel_file)
        wav_path = out_dir / f"{mel_path.stem}_{args.mel_key}.wav"

        synth_time, duration, rtf = run_one(mel_path, args.mel_key, wav_path)

        row = {
            "method": args.method,
            "mel_file": str(mel_path),
            "wav_file": str(wav_path),
            "synthesis_time_sec": synth_time,
            "audio_duration_sec": duration,
            "rtf": rtf,
        }
        rows.append(row)

        print(
            f"{mel_path.name:20s} "
            f"time={synth_time:.4f}s "
            f"duration={duration:.4f}s "
            f"RTF={rtf:.4f}"
        )

    avg_time = sum(r["synthesis_time_sec"] for r in rows) / len(rows)
    avg_dur = sum(r["audio_duration_sec"] for r in rows) / len(rows)
    avg_rtf = sum(r["rtf"] for r in rows) / len(rows)

    summary = {
        "method": args.method,
        "num_files": len(rows),
        "avg_synthesis_time_sec": avg_time,
        "avg_audio_duration_sec": avg_dur,
        "avg_rtf": avg_rtf,
    }

    print("\nSummary")
    print("Average synthesis time:", avg_time)
    print("Average audio duration:", avg_dur)
    print("Average RTF:", avg_rtf)

    output = {
        "summary": summary,
        "rows": rows,
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\nSaved:", args.out_json)


if __name__ == "__main__":
    main()
