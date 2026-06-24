#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from activation_quant_real_common import collect_wrapper_summaries, install_activation_wrappers
from data_libritts_mfa_pitch_energy import LibriTTSMFAPitchEnergyDataset, collate_fn
from fastspeech2_ternary_int8act_common import build_ternary_fastspeech2, fs2_layer_filter_excludes


def main():
    p = argparse.ArgumentParser(description="Export FastSpeech2 ternary-weight mels with calibrated INT8 activations.")
    p.add_argument("--ckpt", default="kd_results/checkpoints/fastspeech2_ternary_kd.pth")
    p.add_argument("--activation_scales", required=True)
    p.add_argument("--num_batches", type=int, default=50)
    p.add_argument("--out_dir", default="/tmp/worke/vocoder_mel_exports/ternary_fs2_int8act_50")
    p.add_argument("--summary_json", default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, replaced, quant_info = build_ternary_fastspeech2(args.ckpt, device)

    with open(args.activation_scales, "r", encoding="utf-8") as f:
        scale_doc = json.load(f)
    installed = install_activation_wrappers(
        model,
        scales=scale_doc["layers"],
        kinds=["ternary_qat"],
        include=None,
        exclude_prefixes=fs2_layer_filter_excludes(),
    )
    if not installed:
        raise RuntimeError("No FastSpeech2 activation wrappers installed.")

    dataset = LibriTTSMFAPitchEnergyDataset(config=config, max_utts=max(args.num_batches, 1))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
    os.makedirs(args.out_dir, exist_ok=True)

    print("[INFO] Device:", device)
    print("[INFO] Checkpoint:", args.ckpt)
    print("[INFO] Ternary replaced modules:", len(replaced))
    print("[INFO] INT8 activation wrappers:", len(installed))
    print("[INFO] Output dir:", args.out_dir)

    saved = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= args.num_batches:
                break
            text_ids = batch["text_ids"].to(device)
            duration = batch["duration"].to(device)
            pitch = batch["pitch"].to(device)
            energy = batch["energy"].to(device)
            text_mask = batch["text_mask"].to(device)
            text_pad_mask = batch["text_pad_mask"].to(device)
            mel = batch["mel"].to(device)
            mel_mask = batch["mel_mask"].to(device)

            mel_pred, dur_pred, pitch_pred, energy_pred = model(
                text_ids=text_ids,
                duration=duration,
                pitch_target=pitch,
                energy_target=energy,
                mel_max_len=mel.size(1),
                text_mask=text_mask,
                text_pad_mask=text_pad_mask,
            )

            save_path = Path(args.out_dir) / f"sample_{i:03d}.pt"
            torch.save(
                {
                    "utt_id": batch["utt_ids"][0],
                    "text": batch["texts"][0],
                    "phones": batch["phones"][0],
                    "wav_path": batch["wav_paths"][0],
                    "mel_pred": mel_pred[0].detach().cpu(),
                    "mel_gt": mel[0].detach().cpu(),
                    "mel_mask": mel_mask[0].detach().cpu(),
                    "duration_pred": dur_pred[0].detach().cpu(),
                    "duration_gt": duration[0].detach().cpu(),
                    "pitch_pred": pitch_pred[0].detach().cpu(),
                    "pitch_gt": pitch[0].detach().cpu(),
                    "energy_pred": energy_pred[0].detach().cpu(),
                    "energy_gt": energy[0].detach().cpu(),
                    "checkpoint": args.ckpt,
                    "activation_scales": args.activation_scales,
                    "note": "Ternary FastSpeech2 with calibrated INT8 activation-boundary quantization.",
                },
                save_path,
            )
            saved += 1
            print(f"[SAVE] {save_path} mel_pred={tuple(mel_pred[0].shape)} utt_id={batch['utt_ids'][0]}")

    summary = {
        "checkpoint": args.ckpt,
        "activation_scales": args.activation_scales,
        "out_dir": args.out_dir,
        "num_saved": saved,
        "num_wrapped_layers": len(installed),
        "wrapped_layers": installed,
        "activation_layer_summary": collect_wrapper_summaries(model),
        "quantization": quant_info,
    }
    summary_path = args.summary_json or str(Path(args.out_dir) / "ternary_fs2_int8act_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[DONE] saved mel files:", saved)
    print("[DONE] summary:", summary_path)


if __name__ == "__main__":
    main()
