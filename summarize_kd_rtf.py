import json
from pathlib import Path

files = [
    "full_rtf_int4_kd.json",
    "full_rtf_ternary_kd.json",
    "full_rtf_sparse_ternary_t0p9_kd.json",
    "full_rtf_binary_tws_kd.json",
]

rows = []

print("\nKD Full text/phones-to-WAV RTF Summary")
print("=" * 100)
print(f"{'Method':30s} {'Avg RTF':>10s} {'Avg Time (s)':>15s} {'Avg Duration (s)':>18s} {'N':>5s}")
print("-" * 100)

for f in files:
    p = Path(f)
    if not p.exists():
        print(f"{f:30s} MISSING")
        continue

    with open(p, "r", encoding="utf-8") as fp:
        data = json.load(fp)

    s = data["summary"]

    method = s["method"]
    avg_rtf = float(s["avg_rtf"])
    avg_time = float(s["avg_synthesis_time_sec"])
    avg_dur = float(s["avg_audio_duration_sec"])
    n = int(s["num_files"])

    rows.append({
        "method": method,
        "avg_rtf": avg_rtf,
        "avg_synthesis_time_sec": avg_time,
        "avg_audio_duration_sec": avg_dur,
        "num_files": n,
    })

    print(f"{method:30s} {avg_rtf:10.4f} {avg_time:15.4f} {avg_dur:18.4f} {n:5d}")

rows = sorted(rows, key=lambda x: x["avg_rtf"])

with open("final_kd_rtf_summary.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)

with open("final_kd_rtf_summary.csv", "w", encoding="utf-8") as f:
    f.write("method,avg_rtf,avg_synthesis_time_sec,avg_audio_duration_sec,num_files\n")
    for r in rows:
        f.write(
            f"{r['method']},"
            f"{r['avg_rtf']},"
            f"{r['avg_synthesis_time_sec']},"
            f"{r['avg_audio_duration_sec']},"
            f"{r['num_files']}\n"
        )

print("\nSaved: final_kd_rtf_summary.json")
print("Saved: final_kd_rtf_summary.csv")
