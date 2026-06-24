# export_mel_mfa_pitch_energy.py

import os
import argparse
import torch
from torch.utils.data import DataLoader

from config_tts import Config
from data_libritts_mfa_pitch_energy import (
    LibriTTSMFAPitchEnergyDataset,
    collate_fn,
    vocab_size,
)
from fastspeech2_model_variance import FastSpeech2Variance


def build_model(config, device, name="fp32"):
    if name != "fp32":
        raise NotImplementedError("Only FP32 supported in this script.")

    path = "fastspeech2_teacher_fp32.pth"

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train first."
        )

    ckpt = torch.load(path, map_location=device)
    ckpt_vocab_size = ckpt.get("vocab_size", config.vocab_size)

    print(f"Using checkpoint vocab size: {ckpt_vocab_size}")

    model = FastSpeech2Variance(
        config,
        vocab_size=ckpt_vocab_size,
    ).to(device)

    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="fp32")
    parser.add_argument("--num_batches", type=int, default=5)
    parser.add_argument("--out_dir", default="vocoder_mel_exports/fp32")
    args = parser.parse_args()

    config = Config()
    config.vocab_size = vocab_size()
    device = config.device

    print("=" * 70)
    print("Export mel predictions: MFA + pitch + energy")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Output dir: {args.out_dir}")

    dataset = LibriTTSMFAPitchEnergyDataset(
        config=config,
        max_utts=config.MAX_UTTS,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
    )

    model = build_model(config, device, args.model)

    os.makedirs(args.out_dir, exist_ok=True)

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

            mel_max_len = mel.size(1)

            mel_pred, dur_pred, pitch_pred, energy_pred = model(
                text_ids=text_ids,
                duration=duration,
                pitch_target=pitch,
                energy_target=energy,
                mel_max_len=mel_max_len,
                text_mask=text_mask,
                text_pad_mask=text_pad_mask,
            )

            save_path = os.path.join(args.out_dir, f"sample_{i:03d}.pt")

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

                    "note": (
                        "MFA + pitch/energy export. "
                        "mel tensors are [T, 80]. "
                        "mel_to_wav.py converts to [1, 80, T]."
                    ),
                },
                save_path,
            )

            print(f"Saved: {save_path}")
            print(f"  utt_id: {batch['utt_ids'][0]}")
            print(f"  text:   {batch['texts'][0][:120]}")
            print(f"  mel_pred shape: {tuple(mel_pred[0].shape)}")
            print(f"  mel_gt shape:   {tuple(mel[0].shape)}")

    print(f"Saved mel files to: {args.out_dir}")


if __name__ == "__main__":
    main()
