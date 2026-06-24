import glob
import json

files = sorted(glob.glob("rtf_*.json"))

print("RTF Summary")
print("=" * 80)

rows = []

for f in files:
    with open(f, "r", encoding="utf-8") as fp:
        data = json.load(fp)

    s = data["summary"]
    rows.append(s)

    print(
        f"{s['method']:25s} "
        f"Avg RTF={s['avg_rtf']:.4f} "
        f"Avg synth time={s['avg_synthesis_time_sec']:.4f}s "
        f"Avg audio duration={s['avg_audio_duration_sec']:.4f}s"
    )

with open("final_rtf_summary.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)

print("\nSaved: final_rtf_summary.json")
