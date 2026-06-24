#!/usr/bin/env python3
"""
03_estimate_tws_cim_cycles.py

Estimate paper-inspired SRAM-CIM compute scheduling cost for a TWS manifest.

This script does NOT claim silicon performance.
It produces an analytical scheduler report using these assumptions:
- A dot product over N columns needs ceil(N/Tin) input frames.
- A row group over M outputs needs ceil(M/Tout) output frames.
- TWS needs two binary basis passes unless the ASIC stores/evaluates both
  bases in parallel.
- The paper's group-vector systolic dataflow uses Tin = Tout = 128 as a
  standard data-frame reference.

Two operating modes:
1) serial_basis: B1 then B2
2) parallel_basis: B1 and B2 evaluated in parallel hardware

Cycles here are frame-operation counts, not full clock-accurate RTL latency.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def parse_int(x) -> int:
    return int(float(str(x)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest_csv",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_manifest.csv"),
    )
    parser.add_argument("--Tin", type=int, default=128)
    parser.add_argument("--Tout", type=int, default=128)
    parser.add_argument("--basis_mode", choices=["serial_basis", "parallel_basis"], default="serial_basis")
    parser.add_argument("--out_dir", type=Path, default=Path("cim_tts_reports"))
    parser.add_argument("--prefix", default="hifigan")
    args = parser.parse_args()

    with args.manifest_csv.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError("Manifest CSV is empty.")

    out_rows = []
    total_frame_ops = 0
    total_basis_frame_ops = 0

    basis_factor = 2 if args.basis_mode == "serial_basis" else 1

    for row in rows:
        M = parse_int(row["matrix_rows_M"])
        N = parse_int(row["matrix_cols_N"])

        input_frames = math.ceil(N / args.Tin)
        output_frames = math.ceil(M / args.Tout)
        one_basis_frame_ops = input_frames * output_frames
        tws_frame_ops = one_basis_frame_ops * basis_factor

        total_frame_ops += tws_frame_ops
        total_basis_frame_ops += one_basis_frame_ops

        out = dict(row)
        out.update({
            "Tin": args.Tin,
            "Tout": args.Tout,
            "basis_mode": args.basis_mode,
            "input_frames": input_frames,
            "output_frames": output_frames,
            "one_basis_frame_ops": one_basis_frame_ops,
            "tws_frame_ops": tws_frame_ops,
        })
        out_rows.append(out)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"Tin{args.Tin}_Tout{args.Tout}_{args.basis_mode}"
    csv_path = args.out_dir / f"{args.prefix}_tws_cim_cycle_frames_{tag}.csv"
    summary_path = args.out_dir / f"{args.prefix}_tws_cim_cycle_frames_{tag}_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    summary = {
        "Tin": args.Tin,
        "Tout": args.Tout,
        "basis_mode": args.basis_mode,
        "num_layers": len(out_rows),
        "total_one_basis_frame_ops": total_basis_frame_ops,
        "total_tws_frame_ops": total_frame_ops,
        "note": "Frame-operation counts are analytical scheduling units, not post-layout cycle counts.",
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[DONE] TWS CIM frame-operation estimate complete.")
    print(json.dumps(summary, indent=2))
    print("CSV:", csv_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
