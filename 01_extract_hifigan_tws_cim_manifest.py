#!/usr/bin/env python3
"""
01_extract_hifigan_tws_cim_manifest.py

Convert the final HiFi-GAN Binary/TWS export summary into a CIM-oriented
layer manifest.

Expected input:
    deploy_hifigan_binary_tws_resblocks_final/export_summary.csv

Expected export-summary rows look like:
    layer_name,folder,layer_type,shape,num_weights,b1_bytes,b2_bytes,total_binary_bytes,...

Output:
    cim_tts_reports/hifigan_tws_cim_manifest.csv
    cim_tts_reports/hifigan_tws_cim_manifest.json

For Conv1d:
    original weight shape = Cout x Cin x K
    CIM matrix shape       = Cout x (Cin*K)

This is the correct matrix form for mapping a Conv1d dot product onto
128x128 SRAM-CIM tiles.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List


def first_present(row: Dict[str, str], keys: Iterable[str], default: str = "") -> str:
    for k in keys:
        if k in row and str(row[k]).strip() != "":
            return str(row[k]).strip()
    return default


def parse_shape(text: str) -> List[int]:
    clean = (
        text.replace("torch.Size", "")
        .replace("[", "")
        .replace("]", "")
        .replace("(", "")
        .replace(")", "")
        .replace(" ", "")
    )
    # Accept separators such as x, comma, or *
    for sep in ("x", "*"):
        clean = clean.replace(sep, ",")
    parts = [p for p in clean.split(",") if p]
    dims = []
    for p in parts:
        try:
            dims.append(int(p))
        except ValueError:
            pass
    if not dims:
        raise ValueError(f"Could not parse shape: {text!r}")
    return dims


def parse_int(text: str, default: int = 0) -> int:
    if text is None or str(text).strip() == "":
        return default
    try:
        return int(float(str(text).strip()))
    except ValueError:
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--export_csv",
        type=Path,
        default=Path("deploy_hifigan_binary_tws_resblocks_final/export_summary.csv"),
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("cim_tts_reports"),
    )
    args = parser.parse_args()

    if not args.export_csv.exists():
        raise FileNotFoundError(f"Export summary not found: {args.export_csv}")

    with args.export_csv.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
        fieldnames = f.readline if False else None

    if not rows:
        raise RuntimeError(f"No rows found in {args.export_csv}")

    out_rows = []
    for row in rows:
        layer_name = first_present(row, ["layer_name", "layer", "name"])
        folder = first_present(row, ["folder", "export_folder", "safe_name", "safe_dir"])
        layer_type = first_present(row, ["layer_type", "type"], "binary_tws_conv1d")
        shape_text = first_present(row, ["shape", "weight_shape", "original_shape"])
        dims = parse_shape(shape_text)

        if len(dims) == 3:
            cout, cin, kernel = dims
            matrix_rows = cout
            matrix_cols = cin * kernel
            op_kind = "Conv1d_as_GEMV"
        elif len(dims) == 2:
            cout, cin = dims
            kernel = 1
            matrix_rows = cout
            matrix_cols = cin
            op_kind = "Linear_GEMV"
        else:
            raise ValueError(f"Unsupported shape for {layer_name}: {dims}")

        num_weights = parse_int(first_present(row, ["num_weights", "weights", "n_weights"]), matrix_rows * matrix_cols)
        b1_bytes = parse_int(first_present(row, ["b1_bytes", "basis1_bytes", "packed_b1_bytes"]))
        b2_bytes = parse_int(first_present(row, ["b2_bytes", "basis2_bytes", "packed_b2_bytes"]))
        total_binary_bytes = parse_int(first_present(row, ["total_binary_bytes", "total_packed_bytes", "packed_bytes"]), b1_bytes + b2_bytes)

        out_rows.append({
            "component": "HiFiGAN_vocoder",
            "layer_name": layer_name,
            "folder": folder,
            "layer_type": layer_type,
            "op_kind": op_kind,
            "original_shape": "x".join(map(str, dims)),
            "cout": cout,
            "cin": cin,
            "kernel": kernel,
            "matrix_rows_M": matrix_rows,
            "matrix_cols_N": matrix_cols,
            "num_weights_per_basis": num_weights,
            "tws_binary_bases": 2,
            "b1_packed_bytes": b1_bytes,
            "b2_packed_bytes": b2_bytes,
            "binary_weight_bytes_total": total_binary_bytes,
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "hifigan_tws_cim_manifest.csv"
    json_path = args.out_dir / "hifigan_tws_cim_manifest.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    json_path.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    total_layers = len(out_rows)
    total_bytes = sum(int(r["binary_weight_bytes_total"]) for r in out_rows)
    total_basis_weights = sum(int(r["num_weights_per_basis"]) for r in out_rows)

    print("[DONE] HiFi-GAN Binary/TWS CIM manifest created.")
    print("Layers:", total_layers)
    print("Total Binary/TWS packed bytes:", total_bytes)
    print("Total weights per basis across layers:", total_basis_weights)
    print("CSV:", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
