#!/usr/bin/env python3
"""
12_trace_tts_binary_tws_temporal_invocations.py

Trace temporal invocation counts for the final Binary/TWS end-to-end TTS
pipeline:
    Binary/TWS FastSpeech2 acoustic model
        -> mel
    Binary/TWS HiFi-GAN vocoder
        -> waveform

Why this script is needed
-------------------------
Earlier SRAM-CIM reports estimated one structural mapped sweep:
- logical tile count,
- frame operations for one vector/window,
- architecture-level PE-group design points.

A true utterance-level ASIC latency/energy estimate must multiply each
mapped layer's per-position CIM work by actual temporal positions:
- acoustic token/frame positions,
- vocoder convolution output positions.

This script measures those positions by registering forward hooks on every
Binary/TWS module listed in the existing acoustic/vocoder CIM manifests.

Inputs
------
- Acoustic CIM manifest:
    cim_tts_reports/acoustic_tws_cim_manifest.csv
- Vocoder CIM manifest:
    cim_tts_reports/hifigan_tws_cim_manifest.csv
- Final Binary/TWS acoustic checkpoint:
    kd_results/checkpoints/fastspeech2_binary_tws_kd.pth
- Final Binary/TWS vocoder checkpoint:
    checkpoints_vocoder_tws_resblocks_final/hifigan_binary_tws_kd_best.pth
- Held-out test selection:
    vocoder_mel_exports/fp32_mfa_pe_test297

Outputs
-------
cim_tts_asic_reports/temporal_trace/
  tws_tts_temporal_trace_detail.csv
  tws_tts_temporal_trace_layer_summary.csv
  tws_tts_temporal_trace_global_summary.json

Duration mode
-------------
--duration_mode gt:
    matches the user's controlled TTS pipeline and previous RTF benchmark.
--duration_mode pred:
    free model duration path, optional later.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any

import torch

from config_tts import Config
from data_libritts_mfa_pitch_energy import LibriTTSMFAPitchEnergyDataset

from benchmark_end_to_end_rtf_abcd import (
    build_binary_tws_acoustic,
    extract_utt_ids_from_bundle_dir,
    build_selected_batches,
    to_device,
    acoustic_forward,
    ensure_mel_b80t,
)
from evaluate_joint_binary_tws_tts_vocoder import load_quant_generator


def read_manifest(path: Path, component: str) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Manifest is empty: {path}")
    out = {}
    for row in rows:
        name = row["layer_name"]
        row["_component"] = component
        row["_family"] = row.get("layer_family") or row.get("layer_type") or "unknown"
        out[name] = row
    return out


def unwrap_tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for x in output:
            if torch.is_tensor(x):
                return x
    if isinstance(output, dict):
        for x in output.values():
            if torch.is_tensor(x):
                return x
    return None


def positions_from_output(tensor: torch.Tensor, family: str) -> Dict[str, int | str]:
    shape = tuple(int(x) for x in tensor.shape)
    fam = (family or "").lower()

    if len(shape) == 3:
        B = shape[0]
        if "conv" in fam:
            temporal = shape[2]   # [B, C, T]
            channel_dim = shape[1]
            layout = "BCT"
        else:
            temporal = shape[1]   # [B, T, C]
            channel_dim = shape[2]
            layout = "BTC"
        positions = B * temporal
    elif len(shape) == 2:
        B = 1
        if "conv" in fam:
            temporal = shape[1]   # [C, T]
            channel_dim = shape[0]
            layout = "CT"
        else:
            temporal = shape[0]   # [T, C]
            channel_dim = shape[1]
            layout = "TC"
        positions = temporal
    elif len(shape) == 1:
        B = 1
        temporal = 1
        channel_dim = shape[0]
        positions = 1
        layout = "C"
    else:
        B = shape[0] if shape else 1
        temporal = 1
        channel_dim = shape[-1] if shape else 1
        positions = B
        layout = f"rank{len(shape)}_fallback"

    return {
        "output_shape": "x".join(map(str, shape)),
        "layout_guess": layout,
        "batch": B,
        "temporal_positions": temporal,
        "channel_dim_seen": channel_dim,
        "positions_for_cim": positions,
    }


class TraceCollector:
    def __init__(self):
        self.current_sample_index = None
        self.current_utt_id = None
        self.records: List[Dict[str, Any]] = []

    def set_sample(self, sample_index: int, utt_id: str):
        self.current_sample_index = sample_index
        self.current_utt_id = utt_id

    def hook(self, layer_name: str, meta: Dict[str, str]):
        def _fn(module, inputs, output):
            tensor = unwrap_tensor(output)
            if tensor is None:
                rec = {
                    "sample_index": self.current_sample_index,
                    "utt_id": self.current_utt_id,
                    "component": meta["_component"],
                    "layer_name": layer_name,
                    "layer_family": meta["_family"],
                    "output_shape": "non_tensor",
                    "layout_guess": "",
                    "batch": "",
                    "temporal_positions": "",
                    "channel_dim_seen": "",
                    "positions_for_cim": 0,
                }
            else:
                pos = positions_from_output(tensor, meta["_family"])
                rec = {
                    "sample_index": self.current_sample_index,
                    "utt_id": self.current_utt_id,
                    "component": meta["_component"],
                    "layer_name": layer_name,
                    "layer_family": meta["_family"],
                    **pos,
                }
            self.records.append(rec)
        return _fn


def register_hooks(model: torch.nn.Module, manifest: Dict[str, Dict[str, str]], collector: TraceCollector):
    modules = dict(model.named_modules())
    handles = []
    missing = []
    for name, meta in manifest.items():
        if name not in modules:
            missing.append(name)
            continue
        handles.append(modules[name].register_forward_hook(collector.hook(name, meta)))
    if missing:
        print("[WARN] Missing manifest layers in model.named_modules():", len(missing))
        print("[WARN] First missing:", missing[:10])
    print("[INFO] Hooks registered:", len(handles))
    return handles


def aggregate_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    agg = {}
    for r in records:
        key = (r["component"], r["layer_name"], r["layer_family"])
        if key not in agg:
            agg[key] = {
                "component": r["component"],
                "layer_name": r["layer_name"],
                "layer_family": r["layer_family"],
                "num_forward_calls": 0,
                "positions_total": 0,
                "positions_min": None,
                "positions_max": None,
                "temporal_positions_total": 0,
                "temporal_positions_min": None,
                "temporal_positions_max": None,
                "output_shape_examples": set(),
            }
        a = agg[key]
        p = int(r.get("positions_for_cim") or 0)
        t = int(r.get("temporal_positions") or 0)
        a["num_forward_calls"] += 1
        a["positions_total"] += p
        a["temporal_positions_total"] += t
        a["positions_min"] = p if a["positions_min"] is None else min(a["positions_min"], p)
        a["positions_max"] = p if a["positions_max"] is None else max(a["positions_max"], p)
        a["temporal_positions_min"] = t if a["temporal_positions_min"] is None else min(a["temporal_positions_min"], t)
        a["temporal_positions_max"] = t if a["temporal_positions_max"] is None else max(a["temporal_positions_max"], t)
        if len(a["output_shape_examples"]) < 5:
            a["output_shape_examples"].add(r.get("output_shape", ""))

    out = []
    for a in agg.values():
        n = max(1, a["num_forward_calls"])
        out.append({
            "component": a["component"],
            "layer_name": a["layer_name"],
            "layer_family": a["layer_family"],
            "num_forward_calls": a["num_forward_calls"],
            "positions_total": a["positions_total"],
            "positions_mean_per_call": a["positions_total"] / n,
            "positions_min": a["positions_min"],
            "positions_max": a["positions_max"],
            "temporal_positions_total": a["temporal_positions_total"],
            "temporal_positions_mean_per_call": a["temporal_positions_total"] / n,
            "temporal_positions_min": a["temporal_positions_min"],
            "temporal_positions_max": a["temporal_positions_max"],
            "output_shape_examples": ";".join(sorted(a["output_shape_examples"])),
        })
    out.sort(key=lambda x: (x["component"], x["layer_name"]))
    return out


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tws_acoustic_ckpt", default="kd_results/checkpoints/fastspeech2_binary_tws_kd.pth")
    parser.add_argument("--tws_vocoder_ckpt", default="checkpoints_vocoder_tws_resblocks_final/hifigan_binary_tws_kd_best.pth")
    parser.add_argument("--hifigan_config_json", default="/home/worke/FastSpeech2/hifigan/config.json")
    parser.add_argument("--replace_mode", default="resblocks")
    parser.add_argument("--alpha_init", default="mean_abs_half")
    parser.add_argument(
        "--heldout_bundle_dir",
        type=Path,
        default=Path("vocoder_mel_exports/fp32_mfa_pe_test297"),
    )
    parser.add_argument(
        "--acoustic_manifest_csv",
        type=Path,
        default=Path("cim_tts_reports/acoustic_tws_cim_manifest.csv"),
    )
    parser.add_argument(
        "--vocoder_manifest_csv",
        type=Path,
        default=Path("cim_tts_reports/hifigan_tws_cim_manifest.csv"),
    )
    parser.add_argument("--max_samples", type=int, default=297)
    parser.add_argument("--duration_mode", choices=["gt", "pred"], default="gt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("cim_tts_asic_reports/temporal_trace"),
    )
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Duration mode:", args.duration_mode)

    acoustic_manifest = read_manifest(args.acoustic_manifest_csv, "FastSpeech2_acoustic")
    vocoder_manifest = read_manifest(args.vocoder_manifest_csv, "HiFiGAN_vocoder")

    print("[1/5] Loading Binary/TWS acoustic model...")
    acoustic, acoustic_config = build_binary_tws_acoustic(args.tws_acoustic_ckpt, device)

    print("[2/5] Loading Binary/TWS vocoder...")
    vocoder = load_quant_generator(
        args.tws_vocoder_ckpt,
        args.hifigan_config_json,
        args.replace_mode,
        args.alpha_init,
        device,
    )

    print("[3/5] Building held-out batches...")
    dataset = LibriTTSMFAPitchEnergyDataset(config=acoustic_config, max_utts=None)
    utt_ids = extract_utt_ids_from_bundle_dir(args.heldout_bundle_dir)
    batches_cpu = build_selected_batches(dataset, utt_ids, args.max_samples)
    batches = [to_device(b, device) for b in batches_cpu]
    print("Held-out batches:", len(batches))

    collector = TraceCollector()
    handles = []
    handles += register_hooks(acoustic, acoustic_manifest, collector)
    handles += register_hooks(vocoder, vocoder_manifest, collector)

    print("[4/5] Tracing Binary/TWS full TTS temporal positions...")
    for sample_index, batch in enumerate(batches):
        utt_id = str(batch.get("_utt_id", sample_index))
        collector.set_sample(sample_index, utt_id)
        mel = acoustic_forward(acoustic, batch, duration_mode=args.duration_mode)
        mel_b80t = ensure_mel_b80t(mel)
        _wav = vocoder(mel_b80t)

    for h in handles:
        h.remove()

    print("[5/5] Writing reports...")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    detail_csv = args.out_dir / "tws_tts_temporal_trace_detail.csv"
    if not collector.records:
        raise RuntimeError("No trace records collected.")
    with detail_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(collector.records[0].keys()))
        writer.writeheader()
        writer.writerows(collector.records)

    layer_summary = aggregate_records(collector.records)
    layer_csv = args.out_dir / "tws_tts_temporal_trace_layer_summary.csv"
    with layer_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(layer_summary[0].keys()))
        writer.writeheader()
        writer.writerows(layer_summary)

    total_positions_by_component = defaultdict(int)
    total_calls_by_component = defaultdict(int)
    for row in layer_summary:
        total_positions_by_component[row["component"]] += int(row["positions_total"])
        total_calls_by_component[row["component"]] += int(row["num_forward_calls"])

    global_summary = {
        "num_samples_traced": len(batches),
        "duration_mode": args.duration_mode,
        "num_acoustic_manifest_layers": len(acoustic_manifest),
        "num_vocoder_manifest_layers": len(vocoder_manifest),
        "num_hook_records": len(collector.records),
        "num_layer_summary_rows": len(layer_summary),
        "total_positions_by_component": dict(total_positions_by_component),
        "total_forward_calls_by_component": dict(total_calls_by_component),
        "detail_csv": str(detail_csv),
        "layer_summary_csv": str(layer_csv),
    }
    global_json = args.out_dir / "tws_tts_temporal_trace_global_summary.json"
    global_json.write_text(json.dumps(global_summary, indent=2), encoding="utf-8")

    print("[DONE] Temporal invocation trace complete.")
    print(json.dumps(global_summary, indent=2))
    print("Detail CSV:", detail_csv)
    print("Layer summary CSV:", layer_csv)
    print("Global summary JSON:", global_json)


if __name__ == "__main__":
    main()
