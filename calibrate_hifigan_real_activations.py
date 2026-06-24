#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from activation_quant_real_common import TensorCalibrator, target_modules
from mel_to_wav import CONFIG, CHECKPOINT, HIFIGAN_DIR, load_hifigan, load_mel


def parse_kinds(text: str):
    return [x.strip().lower() for x in text.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser(description="Calibrate fixed HiFi-GAN activation quantization scales.")
    p.add_argument("--mel_dir", required=True, help="Directory with sample_*.pt mel files.")
    p.add_argument("--mel_key", default="mel_pred", choices=["mel_gt", "mel_pred"])
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--hifigan_dir", default=HIFIGAN_DIR)
    p.add_argument("--mode", required=True, choices=["int8", "int4", "binary", "ternary"])
    p.add_argument("--max_files", type=int, default=100)
    p.add_argument("--percentile", type=float, default=99.9)
    p.add_argument("--threshold_factor", type=float, default=0.7)
    p.add_argument("--kinds", default="conv1d", help="Comma list: conv1d,convtranspose1d")
    p.add_argument("--include", default="", help="Only layer names containing this string. Example: resblocks")
    p.add_argument(
        "--exclude_prefixes",
        default="",
        help="Comma list of layer prefixes to skip. Example: conv_pre,ups,conv_post",
    )
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator, h = load_hifigan(device, checkpoint=args.checkpoint, config=args.config, hifigan_dir=args.hifigan_dir)
    generator.eval()

    kinds = parse_kinds(args.kinds)
    excludes = parse_kinds(args.exclude_prefixes)
    include = args.include or None
    calibrators = {}
    hooks = []

    for name, module in target_modules(generator, kinds, include, excludes):
        calibrators[name] = TensorCalibrator()

        def make_hook(layer_name):
            def hook(_module, inputs):
                if inputs and torch.is_tensor(inputs[0]):
                    calibrators[layer_name].add(inputs[0])
            return hook

        hooks.append(module.register_forward_pre_hook(make_hook(name)))

    if not calibrators:
        raise RuntimeError("No target modules found. Check --kinds, --include, and --exclude_prefixes.")

    mel_files = sorted(Path(args.mel_dir).glob("sample_*.pt"))[: args.max_files]
    if not mel_files:
        raise FileNotFoundError(f"No sample_*.pt files found in {args.mel_dir}")

    print("[INFO] Device:", device)
    print("[INFO] Mode:", args.mode)
    print("[INFO] Target layers:", len(calibrators))
    print("[INFO] Mel files:", len(mel_files))

    with torch.no_grad():
        for i, mel_file in enumerate(mel_files):
            mel = load_mel(str(mel_file), mel_key=args.mel_key).to(device)
            _ = generator(mel)
            print(f"[CALIB] {i + 1:04d}/{len(mel_files):04d} {mel_file}")

    for hook in hooks:
        hook.remove()

    layers = {}
    for name, calib in calibrators.items():
        cfg = calib.symmetric_scale(
            mode=args.mode,
            percentile=args.percentile,
            threshold_factor=args.threshold_factor,
        )
        layers[name] = {
            "mode": cfg.mode,
            "bits": cfg.bits,
            "scale": cfg.scale,
            "clip": cfg.clip,
            "threshold": cfg.threshold,
            "num_seen": calib.num_seen,
        }

    out = {
        "model": "hifigan",
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "sampling_rate": getattr(h, "sampling_rate", None),
        "mel_dir": str(args.mel_dir),
        "mel_key": args.mel_key,
        "mode": args.mode,
        "percentile": args.percentile,
        "threshold_factor": args.threshold_factor,
        "kinds": kinds,
        "include": include,
        "exclude_prefixes": excludes,
        "num_layers": len(layers),
        "layers": layers,
        "note": "These are fixed activation scales. Evaluation stores activations as integer q and dequantizes at PyTorch module boundaries.",
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("[DONE] saved:", args.out_json)
    print("[DONE] calibrated layers:", len(layers))


if __name__ == "__main__":
    main()
