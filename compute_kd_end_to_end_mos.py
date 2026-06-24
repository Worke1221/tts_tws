#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def read_answer_key(path):
    with path.open("r", encoding="utf-8") as f:
        return {row["clip_id"]: row for row in csv.DictReader(f)}


def read_listener_scores(paths):
    rows = []
    for path in paths:
        listener_id = path.stem
        with path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row = dict(row)
                row["listener_id"] = listener_id
                rows.append(row)
    return rows


def parse_score(raw):
    raw = str(raw).strip()
    if not raw:
        return None
    try:
        score = float(raw)
    except ValueError:
        return None
    if 1.0 <= score <= 5.0:
        return score
    return None


def mean_std(values):
    n = len(values)
    avg = sum(values) / max(n, 1)
    if n <= 1:
        return avg, 0.0
    var = sum((x - avg) ** 2 for x in values) / (n - 1)
    return avg, math.sqrt(var)


def ci95(mean, std, n):
    if n <= 1:
        return 0.0, mean, mean
    half_width = 1.96 * std / math.sqrt(n)
    return half_width, mean - half_width, mean + half_width


def main():
    parser = argparse.ArgumentParser(description="Compute MOS by hidden KD method.")
    parser.add_argument(
        "--answer_key",
        type=Path,
        default=Path("mos_int4_binary_ternary/mos_answer_key_blind.csv"),
    )
    parser.add_argument(
        "--listener_csv",
        type=Path,
        action="append",
        help="Filled listener CSV. Can be passed multiple times. If omitted, uses answer_key scores.",
    )
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=Path("mos_int4_binary_ternary/mos_summary.csv"),
    )
    args = parser.parse_args()

    answer = read_answer_key(args.answer_key)
    score_rows = read_listener_scores(args.listener_csv) if args.listener_csv else list(answer.values())

    scores_by_method = defaultdict(list)
    joined_rows = []
    skipped = 0

    for row in score_rows:
        clip_id = row.get("clip_id", "").strip()
        key = answer.get(clip_id)
        score = parse_score(row.get("mos_score_1_to_5", ""))
        if key is None or score is None:
            skipped += 1
            continue
        method = key["hidden_method"]
        scores_by_method[method].append(score)
        joined_rows.append({
            "clip_id": clip_id,
            "hidden_method": method,
            "sample_index": key.get("sample_index", ""),
            "listener_id": row.get("listener_id", ""),
            "mos_score_1_to_5": score,
            "listener_note": row.get("listener_note", ""),
        })

    summary_rows = []
    for method in sorted(scores_by_method):
        values = scores_by_method[method]
        avg, std = mean_std(values)
        ci, lower, upper = ci95(avg, std, len(values))
        summary_rows.append({
            "method": method,
            "num_ratings": len(values),
            "MOS": avg,
            "MOS_std": std,
            "MOS_ci95": ci,
            "MOS_lower95": lower,
            "MOS_upper95": upper,
        })

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "num_ratings",
                "MOS",
                "MOS_std",
                "MOS_ci95",
                "MOS_lower95",
                "MOS_upper95",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    joined_csv = args.out_csv.with_name(args.out_csv.stem + "_joined.csv")
    with joined_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id",
                "hidden_method",
                "sample_index",
                "listener_id",
                "mos_score_1_to_5",
                "listener_note",
            ],
        )
        writer.writeheader()
        writer.writerows(joined_rows)

    print("MOS Summary")
    print("=" * 64)
    print(f"{'Method':24s} {'N':>6s} {'MOS':>8s} {'STD':>8s} {'95% CI':>10s}")
    for row in summary_rows:
        print(
            f"{row['method']:24s} "
            f"{int(row['num_ratings']):6d} "
            f"{float(row['MOS']):8.3f} "
            f"{float(row['MOS_std']):8.3f} "
            f"+/-{float(row['MOS_ci95']):.3f}"
        )
    print("Skipped rows without valid score or answer key:", skipped)
    print("Saved:", args.out_csv)
    print("Saved:", joined_csv)


if __name__ == "__main__":
    main()
