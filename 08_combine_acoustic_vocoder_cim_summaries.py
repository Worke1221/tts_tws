#!/usr/bin/env python3
"""
08_combine_acoustic_vocoder_cim_summaries.py

Combine the final FastSpeech2 acoustic and HiFi-GAN vocoder 128x128 SRAM-CIM
mapping summaries into one end-to-end TTS summary.

Inputs
------
    cim_tts_reports/acoustic_tws_cim_mapping_128x128_summary.json
    cim_tts_reports/hifigan_tws_cim_mapping_128x128_summary.json

Output
------
    cim_tts_reports/full_tts_tws_cim_mapping_128x128_summary.json
    cim_tts_reports/full_tts_tws_cim_mapping_128x128_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--acoustic_summary",
        type=Path,
        default=Path("cim_tts_reports/acoustic_tws_cim_mapping_128x128_summary.json"),
    )
    parser.add_argument(
        "--vocoder_summary",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_mapping_128x128_summary.json"),
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("cim_tts_reports"),
    )
    args = parser.parse_args()

    acoustic = load_json(args.acoustic_summary)
    vocoder = load_json(args.vocoder_summary)

    used_bits = acoustic["total_used_binary_weight_bits"] + vocoder["total_used_binary_weight_bits"]
    alloc_bits = acoustic["total_allocated_sram_bits"] + vocoder["total_allocated_sram_bits"]
    arrays = acoustic["total_tws_cim_arrays"] + vocoder["total_tws_cim_arrays"]
    layers = acoustic["num_layers"] + vocoder["num_layers"]

    combined = {
        "tile_rows": acoustic["tile_rows"],
        "tile_cols": acoustic["tile_cols"],
        "full_tts_num_layers": layers,
        "full_tts_total_tws_cim_arrays": arrays,
        "full_tts_total_used_binary_weight_bits": used_bits,
        "full_tts_total_allocated_sram_bits": alloc_bits,
        "full_tts_global_weight_bit_utilization": used_bits / alloc_bits if alloc_bits else 0.0,
        "full_tts_total_allocated_sram_bytes": alloc_bits / 8.0,
        "components": {
            "FastSpeech2_acoustic": acoustic,
            "HiFiGAN_vocoder": vocoder,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "full_tts_tws_cim_mapping_128x128_summary.json"
    csv_path = args.out_dir / "full_tts_tws_cim_mapping_128x128_summary.csv"

    json_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    rows = [
        {
            "component": "FastSpeech2_acoustic",
            "num_layers": acoustic["num_layers"],
            "total_tws_cim_arrays": acoustic["total_tws_cim_arrays"],
            "used_binary_weight_bits": acoustic["total_used_binary_weight_bits"],
            "allocated_sram_bits": acoustic["total_allocated_sram_bits"],
            "weight_bit_utilization": acoustic["global_weight_bit_utilization"],
            "allocated_sram_bytes": acoustic["total_allocated_sram_bytes"],
        },
        {
            "component": "HiFiGAN_vocoder",
            "num_layers": vocoder["num_layers"],
            "total_tws_cim_arrays": vocoder["total_tws_cim_arrays"],
            "used_binary_weight_bits": vocoder["total_used_binary_weight_bits"],
            "allocated_sram_bits": vocoder["total_allocated_sram_bits"],
            "weight_bit_utilization": vocoder["global_weight_bit_utilization"],
            "allocated_sram_bytes": vocoder["total_allocated_sram_bytes"],
        },
        {
            "component": "Full_TTS",
            "num_layers": layers,
            "total_tws_cim_arrays": arrays,
            "used_binary_weight_bits": used_bits,
            "allocated_sram_bits": alloc_bits,
            "weight_bit_utilization": combined["full_tts_global_weight_bit_utilization"],
            "allocated_sram_bytes": combined["full_tts_total_allocated_sram_bytes"],
        },
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("[DONE] Combined full TTS SRAM-CIM mapping summary created.")
    print(json.dumps(combined, indent=2))
    print("JSON:", json_path)
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
