#!/usr/bin/env python3
"""
10_project_tts_cim_reference_energy.py

Reference energy projection for the final Binary/TWS TTS CIM mapping.

This script provides TWO energy views:

A) Symbolic parameterized model
--------------------------------
    E_total = E_compute + E_reconfig
    E_compute = number_of_binary_weight_ops * energy_per_binary_op_pj
    E_reconfig = reconfiguration_passes * energy_per_reconfig_pass_pj

B) Paper-normalized projection
------------------------------
Using the uploaded paper's reported normalized energy efficiencies:
    - BF16×1-b: 20.98 TOPS/W
    - INT8×1-b: 34.35 TOPS/W

Energy projection:
    Energy [J] = operations / (TOPS_per_W * 1e12)

Important:
- This is NOT a measured TTS ASIC energy result.
- This is a reference analytical projection based on the paper's reported
  efficiency and the user's mapped binary-weight operation count.
- The operation count used here corresponds to one structural weight-frame
  sweep over the mapped TTS Binary/TWS tiles, not a full utterance workload.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full_mapping_summary",
        type=Path,
        default=Path("cim_tts_reports/full_tts_tws_cim_mapping_128x128_summary.json"),
    )
    parser.add_argument(
        "--design_points_csv",
        type=Path,
        default=Path("cim_tts_asic_reports/tts_cim_design_points.csv"),
    )
    parser.add_argument("--bf16x1b_tops_per_w", type=float, default=20.98)
    parser.add_argument("--int8x1b_tops_per_w", type=float, default=34.35)
    parser.add_argument(
        "--energy_per_binary_op_pj",
        type=float,
        default=0.0,
        help="Optional symbolic compute energy per binary weight-op in pJ. 0 leaves symbolic column blank.",
    )
    parser.add_argument(
        "--energy_per_reconfig_pass_pj",
        type=float,
        default=0.0,
        help="Optional symbolic weight-reconfiguration energy per pass in pJ. 0 leaves symbolic column blank.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("cim_tts_asic_reports"),
    )
    args = parser.parse_args()

    full = load_json(args.full_mapping_summary)
    used_binary_weight_bits = int(full["full_tts_total_used_binary_weight_bits"])
    allocated_binary_weight_bits = int(full["full_tts_total_allocated_sram_bits"])

    # Interpret one binary-weight bit participating in a mapped dot-product as
    # one binary-weight activation operation for this structural frame sweep.
    useful_ops = used_binary_weight_bits
    allocated_ops_reference = allocated_binary_weight_bits

    bf16_useful_energy_j = useful_ops / (args.bf16x1b_tops_per_w * 1e12)
    int8_useful_energy_j = useful_ops / (args.int8x1b_tops_per_w * 1e12)

    bf16_alloc_energy_j = allocated_ops_reference / (args.bf16x1b_tops_per_w * 1e12)
    int8_alloc_energy_j = allocated_ops_reference / (args.int8x1b_tops_per_w * 1e12)

    design_rows = []
    if args.design_points_csv.exists():
        with args.design_points_csv.open("r", newline="", encoding="utf-8-sig") as f:
            design_rows = list(csv.DictReader(f))

    out_rows: List[Dict] = []
    if design_rows:
        for row in design_rows:
            reconfig_passes = int(float(row["reconfig_passes_total"]))
            symbolic_compute_pj = None
            symbolic_reconfig_pj = None
            symbolic_total_pj = None

            if args.energy_per_binary_op_pj > 0:
                symbolic_compute_pj = useful_ops * args.energy_per_binary_op_pj
            if args.energy_per_reconfig_pass_pj > 0:
                symbolic_reconfig_pj = reconfig_passes * args.energy_per_reconfig_pass_pj
            if symbolic_compute_pj is not None or symbolic_reconfig_pj is not None:
                symbolic_total_pj = (symbolic_compute_pj or 0.0) + (symbolic_reconfig_pj or 0.0)

            out_rows.append({
                "physical_pe_groups": row["physical_pe_groups"],
                "reconfig_passes_total": reconfig_passes,
                "useful_binary_weight_ops_one_structural_sweep": useful_ops,
                "allocated_tile_ops_reference": allocated_ops_reference,
                "bf16x1b_reference_energy_useful_pj": bf16_useful_energy_j * 1e12,
                "int8x1b_reference_energy_useful_pj": int8_useful_energy_j * 1e12,
                "bf16x1b_reference_energy_allocated_pj": bf16_alloc_energy_j * 1e12,
                "int8x1b_reference_energy_allocated_pj": int8_alloc_energy_j * 1e12,
                "symbolic_energy_per_binary_op_pj": args.energy_per_binary_op_pj if args.energy_per_binary_op_pj > 0 else "",
                "symbolic_energy_per_reconfig_pass_pj": args.energy_per_reconfig_pass_pj if args.energy_per_reconfig_pass_pj > 0 else "",
                "symbolic_compute_energy_pj": "" if symbolic_compute_pj is None else symbolic_compute_pj,
                "symbolic_reconfig_energy_pj": "" if symbolic_reconfig_pj is None else symbolic_reconfig_pj,
                "symbolic_total_energy_pj": "" if symbolic_total_pj is None else symbolic_total_pj,
            })
    else:
        out_rows.append({
            "physical_pe_groups": "",
            "reconfig_passes_total": "",
            "useful_binary_weight_ops_one_structural_sweep": useful_ops,
            "allocated_tile_ops_reference": allocated_ops_reference,
            "bf16x1b_reference_energy_useful_pj": bf16_useful_energy_j * 1e12,
            "int8x1b_reference_energy_useful_pj": int8_useful_energy_j * 1e12,
            "bf16x1b_reference_energy_allocated_pj": bf16_alloc_energy_j * 1e12,
            "int8x1b_reference_energy_allocated_pj": int8_alloc_energy_j * 1e12,
            "symbolic_energy_per_binary_op_pj": "",
            "symbolic_energy_per_reconfig_pass_pj": "",
            "symbolic_compute_energy_pj": "",
            "symbolic_reconfig_energy_pj": "",
            "symbolic_total_energy_pj": "",
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "tts_cim_reference_energy_projection.csv"
    json_path = args.out_dir / "tts_cim_reference_energy_projection.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    payload = {
        "interpretation": (
            "Reference analytical projection only. Not measured TTS silicon energy. "
            "Operation counts correspond to one structural mapped weight-frame sweep."
        ),
        "reported_efficiency_assumptions": {
            "bf16x1b_tops_per_w": args.bf16x1b_tops_per_w,
            "int8x1b_tops_per_w": args.int8x1b_tops_per_w,
        },
        "useful_binary_weight_ops_one_structural_sweep": useful_ops,
        "allocated_tile_ops_reference": allocated_ops_reference,
        "bf16x1b_reference_energy_useful_pj": bf16_useful_energy_j * 1e12,
        "int8x1b_reference_energy_useful_pj": int8_useful_energy_j * 1e12,
        "bf16x1b_reference_energy_allocated_pj": bf16_alloc_energy_j * 1e12,
        "int8x1b_reference_energy_allocated_pj": int8_alloc_energy_j * 1e12,
        "design_rows": out_rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("[DONE] Reference TTS CIM energy projection created.")
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
