#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from activation_quant_real_common import TensorCalibrator, target_modules
from data_libritts_mfa_pitch_energy import LibriTTSMFAPitchEnergyDataset, collate_fn
from fastspeech2_ternary_int8act_common import build_ternary_fastspeech2, fs2_layer_filter_excludes


def main():
    p = argparse.ArgumentParser(description="Calibrate FastSpeech2 ternary-weight INT8 activation scales.")
    p.add_argument("--ckpt", default="kd_results/checkpoints/fastspeech2_ternary_kd.pth")
    p.add_argument("--mode", default="int8", choices=["int8"])
    p.add_argument("--max_files", type=int, default=100)
    p.add_argument("--percentile", type=float, default=99.9)
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, replaced, quant_info = build_ternary_fastspeech2(args.ckpt, device)

    calibrators = {}
    hooks = []
    excludes = fs2_layer_filter_excludes()
    for name, module in target_modules(model, ["ternary_qat"], include=None, exclude_prefixes=excludes):
        calibrators[name] = TensorCalibrator()

        def make_hook(layer_name):
            def hook(_module, inputs):
                if inputs and torch.is_tensor(inputs[0]):
                    calibrators[layer_name].add(inputs[0])
            return hook

        hooks.append(module.register_forward_pre_hook(make_hook(name)))

    if not calibrators:
        raise RuntimeError("No FastSpeech2 ternary QAT target modules found.")

    dataset = LibriTTSMFAPitchEnergyDataset(config=config, max_utts=max(args.max_files, 1))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)

    print("[INFO] Device:", device)
    print("[INFO] Checkpoint:", args.ckpt)
    print("[INFO] Ternary replaced modules:", len(replaced))
    print("[INFO] Activation target layers:", len(calibrators))
    print("[INFO] Calibration files:", min(args.max_files, len(dataset)))

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= args.max_files:
                break
            text_ids = batch["text_ids"].to(device)
            duration = batch["duration"].to(device)
            pitch = batch["pitch"].to(device)
            energy = batch["energy"].to(device)
            text_mask = batch["text_mask"].to(device)
            text_pad_mask = batch["text_pad_mask"].to(device)
            mel = batch["mel"].to(device)
            _ = model(
                text_ids=text_ids,
                duration=duration,
                pitch_target=pitch,
                energy_target=energy,
                mel_max_len=mel.size(1),
                text_mask=text_mask,
                text_pad_mask=text_pad_mask,
            )
            print(f"[CALIB] {i + 1:04d}/{args.max_files:04d} {batch['utt_ids'][0]}")

    for hook in hooks:
        hook.remove()

    layers = {}
    for name, calib in calibrators.items():
        cfg = calib.symmetric_scale(mode="int8", percentile=args.percentile)
        layers[name] = {
            "mode": cfg.mode,
            "bits": cfg.bits,
            "scale": cfg.scale,
            "clip": cfg.clip,
            "threshold": cfg.threshold,
            "num_seen": calib.num_seen,
        }

    out = {
        "model": "fastspeech2_ternary",
        "checkpoint": args.ckpt,
        "mode": args.mode,
        "percentile": args.percentile,
        "num_layers": len(layers),
        "quantization": quant_info,
        "excluded_prefixes": excludes,
        "layers": layers,
        "note": "FastSpeech2 ternary-weight model with fixed INT8 activation scales. MHA out_proj is excluded because PyTorch MultiheadAttention reads its weight directly.",
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("[DONE] saved:", args.out_json)
    print("[DONE] calibrated layers:", len(layers))


if __name__ == "__main__":
    main()
