import glob
import json
from pathlib import Path

files = sorted(glob.glob("full_rtf_*.json"))

if not files:
    print("No full_rtf_*.json files found.")
    print("Run measure_full_text_to_wav_rtf_v2.py first.")
    raise SystemExit(1)

print("Full text/phones-to-WAV RTF Summary")
print("=" * 100)
print(f"{'Method':28s} {'Avg RTF':>10s} {'Avg Time (s)':>15s} {'Avg Duration (s)':>18s} {'N':>5s}")
print("-" * 100)

rows = []

for f in files:
    with open(f, "r", encoding="utf-8") as fp:
        data = json.load(fp)

    summary = data.get("summary", {})

    method = summary.get("method", Path(f).stem.replace("full_rtf_", ""))
    avg_rtf = float(summary.get("avg_rtf", 0.0))
    avg_time = float(summary.get("avg_synthesis_time_sec", 0.0))
    avg_dur = float(summary.get("avg_audio_duration_sec", 0.0))
    n = int(summary.get("num_files", 0))

    row = {
        "method": method,
        "avg_rtf": avg_rtf,
        "avg_synthesis_time_sec": avg_time,
        "avg_audio_duration_sec": avg_dur,
        "num_files": n,
        "source_json": f,
    }

    rows.append(row)

    print(
        f"{method:28s} "
        f"{avg_rtf:10.4f} "
        f"{avg_time:15.4f} "
        f"{avg_dur:18.4f} "
        f"{n:5d}"
    )

rows_sorted = sorted(rows, key=lambda x: x["avg_rtf"])

print("\nSorted by RTF, lower is better")
print("=" * 100)
print(f"{'Rank':>5s} {'Method':28s} {'Avg RTF':>10s}")
print("-" * 100)

for i, r in enumerate(rows_sorted, start=1):
    print(f"{i:5d} {r['method']:28s} {r['avg_rtf']:10.4f}")

with open("final_full_rtf_summary.json", "w", encoding="utf-8") as f:
    json.dump(rows_sorted, f, indent=2)

with open("final_full_rtf_summary.csv", "w", encoding="utf-8") as f:
    f.write("method,avg_rtf,avg_synthesis_time_sec,avg_audio_duration_sec,num_files,source_json\n")
    for r in rows_sorted:
        f.write(
            f"{r['method']},"
            f"{r['avg_rtf']},"
            f"{r['avg_synthesis_time_sec']},"
            f"{r['avg_audio_duration_sec']},"
            f"{r['num_files']},"
            f"{r['source_json']}\n"
        )

print("\nSaved: final_full_rtf_summary.json")
print("Saved: final_full_rtf_summary.csv")
