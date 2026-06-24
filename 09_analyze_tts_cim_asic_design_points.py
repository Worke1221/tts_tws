#!/usr/bin/env python3
"""
09_analyze_tts_cim_asic_design_points.py

Paper-inspired ASIC accelerator analysis for the final Binary/TWS TTS mapping.

This script evaluates physical PE-group design points:
    1, 2, 8, 32 PE groups

Inputs are the user's already-generated SRAM-CIM mapping/scheduling summaries:
    - full TTS 128x128 mapping summary
    - acoustic serial/parallel frame-op summaries
    - HiFi-GAN serial/parallel frame-op summaries

Important interpretation
------------------------
1. The "logical CIM arrays" from the mapping report are equivalent 128x128
   binary-basis tiles needed to store all Binary/TWS weights simultaneously.
2. A physical ASIC can instantiate fewer PE groups and reload weights.
3. The reference paper states that PE groups store 128x128 binary weights and
   describes 2-cycle weight updating. This script uses `weight_update_cycles=2`
   as a configurable reference design point, not a measured TTS silicon result.
4. The current frame-op counts are analytical scheduling units, not full
   utterance inference cycles. They quantify one structural mapped pass through
   the logical TWS tile schedule.

Outputs
-------
    cim_tts_asic_reports/tts_cim_design_points.csv
    cim_tts_asic_reports/tts_cim_design_points.json
    cim_tts_asic_reports/tts_cim_design_points_summary.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def safe_div(n: float, d: float) -> float:
    return n / d if d else float("inf")


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full_mapping_summary",
        type=Path,
        default=Path("cim_tts_reports/full_tts_tws_cim_mapping_128x128_summary.json"),
    )
    parser.add_argument(
        "--acoustic_serial_summary",
        type=Path,
        default=Path("cim_tts_reports/acoustic_tws_cim_cycle_frames_Tin128_Tout128_serial_basis_summary.json"),
    )
    parser.add_argument(
        "--acoustic_parallel_summary",
        type=Path,
        default=Path("cim_tts_reports/acoustic_tws_cim_cycle_frames_Tin128_Tout128_parallel_basis_summary.json"),
    )
    parser.add_argument(
        "--vocoder_serial_summary",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_cycle_frames_Tin128_Tout128_serial_basis_summary.json"),
    )
    parser.add_argument(
        "--vocoder_parallel_summary",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_cycle_frames_Tin128_Tout128_parallel_basis_summary.json"),
    )
    parser.add_argument(
        "--pe_groups",
        default="1,2,8,32",
        help="Comma-separated physical PE-group counts.",
    )
    parser.add_argument(
        "--frequency_mhz",
        type=float,
        default=400.0,
        help="Reference clock only; the paper reports up to 400 MHz.",
    )
    parser.add_argument(
        "--cycles_per_frame",
        type=int,
        default=1,
        help="Reference scheduling assumption for one analytical frame op.",
    )
    parser.add_argument(
        "--weight_update_cycles",
        type=int,
        default=2,
        help="Configurable reference weight-update cycles per reconfiguration pass.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("cim_tts_asic_reports"),
    )
    args = parser.parse_args()

    full = load_json(args.full_mapping_summary)
    acoustic_serial = load_json(args.acoustic_serial_summary)
    acoustic_parallel = load_json(args.acoustic_parallel_summary)
    vocoder_serial = load_json(args.vocoder_serial_summary)
    vocoder_parallel = load_json(args.vocoder_parallel_summary)

    logical_tiles_total = int(full["full_tts_total_tws_cim_arrays"])
    logical_tiles_acoustic = int(full["components"]["FastSpeech2_acoustic"]["total_tws_cim_arrays"])
    logical_tiles_vocoder = int(full["components"]["HiFiGAN_vocoder"]["total_tws_cim_arrays"])

    serial_ops_acoustic = int(acoustic_serial["total_tws_frame_ops"])
    serial_ops_vocoder = int(vocoder_serial["total_tws_frame_ops"])
    parallel_ops_acoustic = int(acoustic_parallel["total_tws_frame_ops"])
    parallel_ops_vocoder = int(vocoder_parallel["total_tws_frame_ops"])

    serial_ops_total = serial_ops_acoustic + serial_ops_vocoder
    parallel_ops_total = parallel_ops_acoustic + parallel_ops_vocoder

    pe_groups = [int(x.strip()) for x in args.pe_groups.split(",") if x.strip()]
    freq_hz = args.frequency_mhz * 1e6

    rows: List[Dict] = []

    for G in pe_groups:
        # Weight-loading passes for storing all logical basis tiles using G physical PE groups.
        reconfig_passes_total = ceil_div(logical_tiles_total, G)
        reconfig_passes_acoustic = ceil_div(logical_tiles_acoustic, G)
        reconfig_passes_vocoder = ceil_div(logical_tiles_vocoder, G)
        reconfig_cycles_total = reconfig_passes_total * args.weight_update_cycles

        # Serial basis: each physical PE group handles one binary-basis frame op at a time.
        serial_compute_rounds = ceil_div(serial_ops_total, G)
        serial_compute_cycles = serial_compute_rounds * args.cycles_per_frame
        serial_total_cycles = serial_compute_cycles + reconfig_cycles_total
        serial_total_time_us = serial_total_cycles / freq_hz * 1e6

        # Parallel basis: one TWS paired computation consumes two PE groups.
        # If G < 2, true parallel-basis execution is not physically available.
        pair_units = G // 2
        if pair_units >= 1:
            parallel_compute_rounds = ceil_div(parallel_ops_total, pair_units)
            parallel_compute_cycles = parallel_compute_rounds * args.cycles_per_frame
            parallel_total_cycles = parallel_compute_cycles + reconfig_cycles_total
            parallel_total_time_us = parallel_total_cycles / freq_hz * 1e6
            parallel_available = True
        else:
            parallel_compute_rounds = None
            parallel_compute_cycles = None
            parallel_total_cycles = None
            parallel_total_time_us = None
            parallel_available = False

        rows.append({
            "physical_pe_groups": G,
            "logical_tws_tiles_total": logical_tiles_total,
            "reconfig_passes_total": reconfig_passes_total,
            "reconfig_passes_acoustic": reconfig_passes_acoustic,
            "reconfig_passes_vocoder": reconfig_passes_vocoder,
            "weight_update_cycles_per_pass_ref": args.weight_update_cycles,
            "reconfig_cycles_total_ref": reconfig_cycles_total,
            "serial_basis_total_frame_ops": serial_ops_total,
            "serial_compute_rounds_ref": serial_compute_rounds,
            "serial_compute_cycles_ref": serial_compute_cycles,
            "serial_total_cycles_ref": serial_total_cycles,
            "serial_total_time_us_at_ref_clock": round(serial_total_time_us, 9),
            "parallel_basis_available": parallel_available,
            "parallel_basis_compute_units": pair_units,
            "parallel_basis_total_pair_frame_ops": parallel_ops_total,
            "parallel_compute_rounds_ref": parallel_compute_rounds,
            "parallel_compute_cycles_ref": parallel_compute_cycles,
            "parallel_total_cycles_ref": parallel_total_cycles,
            "parallel_total_time_us_at_ref_clock": None if parallel_total_time_us is None else round(parallel_total_time_us, 9),
            "reference_frequency_mhz": args.frequency_mhz,
            "cycles_per_frame_ref": args.cycles_per_frame,
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "tts_cim_design_points.csv"
    json_path = args.out_dir / "tts_cim_design_points.json"
    txt_path = args.out_dir / "tts_cim_design_points_summary.txt"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = []
    lines.append("TTS Binary/TWS SRAM-CIM ASIC Design-Point Analysis")
    lines.append("=" * 60)
    lines.append(f"Reference clock: {args.frequency_mhz} MHz")
    lines.append(f"Cycles per analytical frame op: {args.cycles_per_frame}")
    lines.append(f"Weight-update cycles per reconfiguration pass: {args.weight_update_cycles}")
    lines.append("")
    lines.append(f"Full TTS logical TWS tile count: {logical_tiles_total}")
    lines.append(f"Full TTS serial-basis frame ops: {serial_ops_total}")
    lines.append(f"Full TTS parallel-basis pair frame ops: {parallel_ops_total}")
    lines.append("")
    for r in rows:
        lines.append(
            f"G={r['physical_pe_groups']:>2} PE groups | "
            f"reconfig passes={r['reconfig_passes_total']:>4} | "
            f"serial cycles={r['serial_total_cycles_ref']:>5} | "
            f"serial time={r['serial_total_time_us_at_ref_clock']:.6f} us | "
            f"parallel available={r['parallel_basis_available']} | "
            f"parallel cycles={r['parallel_total_cycles_ref']}"
        )
    lines.append("")
    lines.append("Interpretation note:")
    lines.append(
        "These are analytical architectural scheduling estimates. They are not full utterance TTS latency, "
        "nor post-layout ASIC timing. Full inference latency needs temporal/token invocation counts."
    )
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    print("[DONE] ASIC design-point analysis created.")
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("Summary:", txt_path)
    print()
    print(txt_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
