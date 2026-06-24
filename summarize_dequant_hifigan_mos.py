#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def mean_std(vals):
    n = len(vals)
    mean = sum(vals) / n
    if n <= 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    return mean, math.sqrt(var)


def main():
    parser = argparse.ArgumentParser(description="Summarize blind MOS scores by hidden method.")
    parser.add_argument("--answer_key", default="mos_dequant_hifigan_fp32mel/mos_answer_key_private.csv")
    parser.add_argument("--scores", default="mos_dequant_hifigan_fp32mel/mos_scoring_sheet_for_listeners.csv")
    parser.add_argument("--out_csv", default="mos_dequant_hifigan_summary.csv")
    args = parser.parse_args()

    key_by_clip = {}
    with open(args.answer_key, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key_by_clip[row["clip_id"]] = row

    scores = defaultdict(list)
    rows = []
    with open(args.scores, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clip_id = row.get("clip_id", "").strip()
            raw = row.get("mos_score_1_to_5", "").strip()
            if not clip_id or not raw or clip_id not in key_by_clip:
                continue
            try:
                score = float(raw)
            except ValueError:
                continue
            if not (1.0 <= score <= 5.0):
                continue
            method = key_by_clip[clip_id]["hidden_method"]
            scores[method].append(score)
            rows.append({
                "clip_id": clip_id,
                "method": method,
                "score": score,
                "sample_name": key_by_clip[clip_id]["sample_name"],
            })

    if not scores:
        raise RuntimeError("No valid MOS scores found. Fill mos_score_1_to_5 first.")

    summary = []
    for method in sorted(scores):
        vals = scores[method]
        mos, std = mean_std(vals)
        ci95 = 1.96 * std / math.sqrt(len(vals)) if vals else 0.0
        summary.append({
            "method": method,
            "num_ratings": len(vals),
            "mos": mos,
            "mos_std": std,
            "mos_ci95": ci95,
        })

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("MOS Summary")
    print("=" * 72)
    print(f"{'Method':24s} {'N':>6s} {'MOS':>8s} {'STD':>8s} {'CI95':>8s}")
    for row in summary:
        print(
            f"{row['method']:24s} "
            f"{row['num_ratings']:6d} "
            f"{row['mos']:8.3f} "
            f"{row['mos_std']:8.3f} "
            f"{row['mos_ci95']:8.3f}"
        )
    print("\nSaved:", args.out_csv)


if __name__ == "__main__":
    main()
