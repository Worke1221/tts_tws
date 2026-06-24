#!/usr/bin/env python3
"""
04_summarize_tts_cim_reports.py

Summarize a TTS CIM mapping report into a short CSV table useful for
proposal/PPT/report figures.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def as_int(x) -> int:
    return int(float(str(x)))


def as_float(x) -> float:
    return float(str(x))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mapping_csv",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_mapping_128x128.csv"),
    )
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_layer_class_summary.csv"),
    )
    args = parser.parse_args()

    with args.mapping_csv.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError("Mapping CSV is empty.")

    agg = defaultdict(lambda: {
        "layers": 0,
        "arrays_total_tws": 0,
        "used_bits_tws": 0,
        "allocated_bits_tws": 0,
    })

    for row in rows:
        key = row.get("layer_type", "unknown")
        agg[key]["layers"] += 1
        agg[key]["arrays_total_tws"] += as_int(row["arrays_total_tws"])
        agg[key]["used_bits_tws"] += as_int(row["used_bits_tws"])
        agg[key]["allocated_bits_tws"] += as_int(row["allocated_bits_tws"])

    out_rows = []
    for key, v in agg.items():
        util = v["used_bits_tws"] / v["allocated_bits_tws"] if v["allocated_bits_tws"] else 0.0
        out_rows.append({
            "layer_type": key,
            "num_layers": v["layers"],
            "total_tws_cim_arrays": v["arrays_total_tws"],
            "used_binary_weight_bits": v["used_bits_tws"],
            "allocated_sram_bits": v["allocated_bits_tws"],
            "global_utilization": round(util, 8),
        })

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print("[DONE] CIM report summary created.")
    print("CSV:", args.out_csv)
    for row in out_rows:
        print(row)


if __name__ == "__main__":
    main()
