import csv
import math
from collections import defaultdict

csv_path = "mos_scores_kd.csv"
scores = defaultdict(list)

with open(csv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        method = row.get("method", "").strip()
        score_raw = row.get("score", "").strip()

        if not method or not score_raw:
            continue

        try:
            score = float(score_raw)
        except ValueError:
            continue

        if 1 <= score <= 5:
            scores[method].append(score)

print("\nKD MOS Summary")
print("=" * 70)
print(f"{'Method':30s} {'N':>5s} {'MOS':>10s} {'STD':>10s}")
print("-" * 70)

rows = []

for method in sorted(scores.keys()):
    vals = scores[method]
    n = len(vals)
    mean = sum(vals) / n

    if n > 1:
        var = sum((x - mean) ** 2 for x in vals) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0

    rows.append({
        "method": method,
        "num_ratings": n,
        "MOS": mean,
        "MOS_std": std,
    })

    print(f"{method:30s} {n:5d} {mean:10.3f} {std:10.3f}")

with open("mos_summary_kd.csv", "w", newline="", encoding="utf-8") as f:
    fieldnames = ["method", "num_ratings", "MOS", "MOS_std"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved: mos_summary_kd.csv")
