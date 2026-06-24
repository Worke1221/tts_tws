#!/usr/bin/env python3
"""
13_estimate_full_utterance_tts_asic_latency_energy.py

Combine:
- full temporal invocation trace,
- acoustic 128x128 mapping CSV,
- vocoder 128x128 mapping CSV,

to estimate FULL HELD-OUT TESTSET / AVERAGE-UTTERANCE ASIC:
- compute cycles,
- weight reconfiguration cycles,
- reference latency at 400 MHz,
- useful/allocated binary operation counts,
- reference projected energy using paper TOPS/W values,
- optional symbolic reconfiguration energy.

This is a more realistic analytical model than the earlier one structural
sweep report because it multiplies per-layer tile work by actual temporal
positions observed during full Binary/TWS TTS inference.

Still not post-layout silicon:
- It is an analytical schedule/energy projection.
- Non-CIM operators, buffer effects, overlap, and exact RTL microarchitecture
  are not fully modeled.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Any


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"CSV empty: {path}")
    return rows


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def as_int(x) -> int:
    return int(float(str(x)))


def as_float(x) -> float:
    return float(str(x))


def build_mapping_index(rows: List[Dict[str, str]], component: str) -> Dict[Tuple[str, str], Dict[str, str]]:
    out = {}
    for row in rows:
        out[(component, row["layer_name"])] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trace_layer_summary_csv",
        type=Path,
        default=Path("cim_tts_asic_reports/temporal_trace/tws_tts_temporal_trace_layer_summary.csv"),
    )
    parser.add_argument(
        "--trace_global_summary_json",
        type=Path,
        default=Path("cim_tts_asic_reports/temporal_trace/tws_tts_temporal_trace_global_summary.json"),
    )
    parser.add_argument(
        "--acoustic_mapping_csv",
        type=Path,
        default=Path("cim_tts_reports/acoustic_tws_cim_mapping_128x128.csv"),
    )
    parser.add_argument(
        "--vocoder_mapping_csv",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_mapping_128x128.csv"),
    )
    parser.add_argument("--pe_groups", default="1,2,8,32")
    parser.add_argument("--frequency_mhz", type=float, default=400.0)
    parser.add_argument("--cycles_per_frame", type=int, default=1)
    parser.add_argument("--weight_update_cycles", type=int, default=2)
    parser.add_argument("--bf16x1b_tops_per_w", type=float, default=20.98)
    parser.add_argument("--int8x1b_tops_per_w", type=float, default=34.35)
    parser.add_argument("--energy_per_reconfig_pass_pj", type=float, default=0.0)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("cim_tts_asic_reports/full_utterance_latency_energy"),
    )
    args = parser.parse_args()

    trace_rows = read_csv(args.trace_layer_summary_csv)
    acoustic_map = read_csv(args.acoustic_mapping_csv)
    vocoder_map = read_csv(args.vocoder_mapping_csv)
    trace_global = json.loads(args.trace_global_summary_json.read_text(encoding="utf-8"))
    num_samples = int(trace_global["num_samples_traced"])

    mapping = {}
    mapping.update(build_mapping_index(acoustic_map, "FastSpeech2_acoustic"))
    mapping.update(build_mapping_index(vocoder_map, "HiFiGAN_vocoder"))

    pe_groups = [int(x.strip()) for x in args.pe_groups.split(",") if x.strip()]
    freq_hz = args.frequency_mhz * 1e6

    detail_rows = []
    summary_rows = []

    for G in pe_groups:
        for basis_mode in ["serial_basis", "parallel_basis"]:
            if basis_mode == "parallel_basis" and G < 2:
                continue

            pair_units = max(1, G // 2)
            total_compute_cycles = 0
            total_reconfig_cycles = 0
            total_reconfig_passes = 0
            total_useful_ops = 0
            total_allocated_ops = 0
            component_cycles = defaultdict(int)
            component_ops = defaultdict(int)

            for tr in trace_rows:
                comp = tr["component"]
                layer = tr["layer_name"]
                key = (comp, layer)
                if key not in mapping:
                    raise KeyError(f"Trace layer missing from mapping: {key}")
                mp = mapping[key]

                positions_total = as_int(tr["positions_total"])
                arrays_total_tws = as_int(mp["arrays_total_tws"])
                arrays_per_basis = as_int(mp["arrays_per_basis"])
                used_bits_tws = as_int(mp["used_bits_tws"])
                allocated_bits_tws = as_int(mp["allocated_bits_tws"])

                if basis_mode == "serial_basis":
                    frame_ops_per_position = arrays_total_tws
                    compute_parallel_units = G
                else:
                    frame_ops_per_position = arrays_per_basis
                    compute_parallel_units = pair_units

                compute_rounds_per_position = ceil_div(frame_ops_per_position, compute_parallel_units)
                compute_cycles_layer = positions_total * compute_rounds_per_position * args.cycles_per_frame

                # Load all binary TWS basis tiles for this layer once per traced sweep.
                reconfig_passes_layer = ceil_div(arrays_total_tws, G)
                reconfig_cycles_layer = reconfig_passes_layer * args.weight_update_cycles

                useful_ops_layer = positions_total * used_bits_tws
                allocated_ops_layer = positions_total * allocated_bits_tws

                total_compute_cycles += compute_cycles_layer
                total_reconfig_cycles += reconfig_cycles_layer
                total_reconfig_passes += reconfig_passes_layer
                total_useful_ops += useful_ops_layer
                total_allocated_ops += allocated_ops_layer
                component_cycles[comp] += compute_cycles_layer + reconfig_cycles_layer
                component_ops[comp] += useful_ops_layer

                detail_rows.append({
                    "physical_pe_groups": G,
                    "basis_mode": basis_mode,
                    "component": comp,
                    "layer_name": layer,
                    "positions_total": positions_total,
                    "arrays_total_tws": arrays_total_tws,
                    "arrays_per_basis": arrays_per_basis,
                    "compute_parallel_units": compute_parallel_units,
                    "compute_rounds_per_position": compute_rounds_per_position,
                    "compute_cycles_layer": compute_cycles_layer,
                    "reconfig_passes_layer": reconfig_passes_layer,
                    "reconfig_cycles_layer": reconfig_cycles_layer,
                    "useful_binary_ops_layer": useful_ops_layer,
                    "allocated_tile_ops_layer": allocated_ops_layer,
                })

            total_cycles = total_compute_cycles + total_reconfig_cycles
            total_time_s = total_cycles / freq_hz
            mean_cycles_per_utt = total_cycles / max(1, num_samples)
            mean_time_ms_per_utt = total_time_s * 1e3 / max(1, num_samples)

            useful_bf16_energy_j = total_useful_ops / (args.bf16x1b_tops_per_w * 1e12)
            useful_int8_energy_j = total_useful_ops / (args.int8x1b_tops_per_w * 1e12)
            alloc_bf16_energy_j = total_allocated_ops / (args.bf16x1b_tops_per_w * 1e12)
            alloc_int8_energy_j = total_allocated_ops / (args.int8x1b_tops_per_w * 1e12)

            symbolic_reconfig_energy_pj = (
                total_reconfig_passes * args.energy_per_reconfig_pass_pj
                if args.energy_per_reconfig_pass_pj > 0 else None
            )

            summary_rows.append({
                "physical_pe_groups": G,
                "basis_mode": basis_mode,
                "num_samples_traced": num_samples,
                "total_compute_cycles": total_compute_cycles,
                "total_reconfig_passes": total_reconfig_passes,
                "total_reconfig_cycles": total_reconfig_cycles,
                "total_cycles": total_cycles,
                "total_time_ms_at_ref_clock": total_time_s * 1e3,
                "mean_cycles_per_utterance": mean_cycles_per_utt,
                "mean_time_ms_per_utterance_at_ref_clock": mean_time_ms_per_utt,
                "total_useful_binary_ops": total_useful_ops,
                "total_allocated_tile_ops": total_allocated_ops,
                "useful_bf16x1b_reference_energy_mj": useful_bf16_energy_j * 1e3,
                "useful_int8x1b_reference_energy_mj": useful_int8_energy_j * 1e3,
                "allocated_bf16x1b_reference_energy_mj": alloc_bf16_energy_j * 1e3,
                "allocated_int8x1b_reference_energy_mj": alloc_int8_energy_j * 1e3,
                "mean_useful_bf16x1b_reference_energy_uj_per_utterance": useful_bf16_energy_j * 1e6 / max(1, num_samples),
                "mean_useful_int8x1b_reference_energy_uj_per_utterance": useful_int8_energy_j * 1e6 / max(1, num_samples),
                "symbolic_reconfig_energy_pj": "" if symbolic_reconfig_energy_pj is None else symbolic_reconfig_energy_pj,
                "reference_frequency_mhz": args.frequency_mhz,
                "cycles_per_frame_ref": args.cycles_per_frame,
                "weight_update_cycles_ref": args.weight_update_cycles,
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)

    detail_csv = args.out_dir / "full_utterance_tts_asic_latency_energy_layer_detail.csv"
    with detail_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    summary_csv = args.out_dir / "full_utterance_tts_asic_latency_energy_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_json = args.out_dir / "full_utterance_tts_asic_latency_energy_summary.json"
    payload = {
        "interpretation": (
            "Analytical full held-out-testset ASIC latency/energy projection. "
            "Temporal positions are measured from Binary/TWS TTS inference traces; "
            "timing/energy are reference analytical estimates, not post-layout silicon."
        ),
        "num_samples_traced": num_samples,
        "summary_rows": summary_rows,
        "outputs": {
            "detail_csv": str(detail_csv),
            "summary_csv": str(summary_csv),
        },
    }
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("[DONE] Full utterance-level TTS ASIC latency/energy estimate created.")
    print("Summary CSV:", summary_csv)
    print("Summary JSON:", summary_json)
    print("Layer detail CSV:", detail_csv)
    print()
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
