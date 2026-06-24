#!/usr/bin/env python3
"""
02_map_tws_manifest_to_group_vector_cim.py

Map a TWS layer manifest onto paper-inspired 128x128 group-vector
systolic CIM tiles.

Paper-inspired assumptions
--------------------------
- Binary/TWS uses two 1-bit basis planes.
- Each basis plane is tiled independently.
- Default CIM tile = 128 rows x 128 columns.
- Tile count:
      row_tiles = ceil(M / tile_rows)
      col_tiles = ceil(N / tile_cols)
      arrays_total_tws = 2 * row_tiles * col_tiles
- Utilization is computed on the allocated SRAM bit capacity.

This is an analytical mapping report, not a post-layout ASIC result.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List


def parse_int(x) -> int:
    return int(float(str(x)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest_csv",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_manifest.csv"),
    )
    parser.add_argument("--tile_rows", type=int, default=128)
    parser.add_argument("--tile_cols", type=int, default=128)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("cim_tts_reports"),
    )
    parser.add_argument("--prefix", default="hifigan")
    args = parser.parse_args()

    if not args.manifest_csv.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest_csv}")

    with args.manifest_csv.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError("Manifest CSV is empty.")

    out_rows: List[Dict] = []
    total_arrays = 0
    total_allocated_bits = 0
    total_used_bits = 0

    for row in rows:
        M = parse_int(row["matrix_rows_M"])
        N = parse_int(row["matrix_cols_N"])
        bases = parse_int(row.get("tws_binary_bases", 2))

        row_tiles = math.ceil(M / args.tile_rows)
        col_tiles = math.ceil(N / args.tile_cols)
        arrays_per_basis = row_tiles * col_tiles
        arrays_total_tws = bases * arrays_per_basis

        used_bits_per_basis = M * N
        allocated_bits_per_basis = arrays_per_basis * args.tile_rows * args.tile_cols
        utilization_per_basis = used_bits_per_basis / allocated_bits_per_basis if allocated_bits_per_basis else 0.0

        used_bits_tws = bases * used_bits_per_basis
        allocated_bits_tws = bases * allocated_bits_per_basis
        utilization_tws = used_bits_tws / allocated_bits_tws if allocated_bits_tws else 0.0

        total_arrays += arrays_total_tws
        total_allocated_bits += allocated_bits_tws
        total_used_bits += used_bits_tws

        out = dict(row)
        out.update({
            "tile_rows": args.tile_rows,
            "tile_cols": args.tile_cols,
            "row_tiles": row_tiles,
            "col_tiles": col_tiles,
            "arrays_per_basis": arrays_per_basis,
            "arrays_total_tws": arrays_total_tws,
            "used_bits_per_basis": used_bits_per_basis,
            "allocated_bits_per_basis": allocated_bits_per_basis,
            "utilization_per_basis": round(utilization_per_basis, 8),
            "used_bits_tws": used_bits_tws,
            "allocated_bits_tws": allocated_bits_tws,
            "utilization_tws": round(utilization_tws, 8),
        })
        out_rows.append(out)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    size_tag = f"{args.tile_rows}x{args.tile_cols}"
    csv_path = args.out_dir / f"{args.prefix}_tws_cim_mapping_{size_tag}.csv"
    json_path = args.out_dir / f"{args.prefix}_tws_cim_mapping_{size_tag}.json"
    summary_path = args.out_dir / f"{args.prefix}_tws_cim_mapping_{size_tag}_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    json_path.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    summary = {
        "tile_rows": args.tile_rows,
        "tile_cols": args.tile_cols,
        "num_layers": len(out_rows),
        "total_tws_cim_arrays": total_arrays,
        "total_used_binary_weight_bits": total_used_bits,
        "total_allocated_sram_bits": total_allocated_bits,
        "global_weight_bit_utilization": total_used_bits / total_allocated_bits if total_allocated_bits else 0.0,
        "total_allocated_sram_bytes": total_allocated_bits / 8.0,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[DONE] TWS CIM tile mapping complete.")
    print(json.dumps(summary, indent=2))
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
