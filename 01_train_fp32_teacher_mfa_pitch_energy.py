# 01_train_fp32_teacher_mfa_pitch_energy.py

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from config_tts import Config
from data_libritts_mfa_pitch_energy import (
    LibriTTSMFAPitchEnergyDataset,
    collate_fn,
    vocab_size,
)
from fastspeech2_model_variance import FastSpeech2Variance
from losses_tts import masked_mse


def train():
    config = Config()
    config.vocab_size = vocab_size()
    device = config.device

    print("=" * 70)
    print("Train FP32 FastSpeech2 with MFA duration + pitch + energy")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Vocab size: {config.vocab_size}")

    dataset = LibriTTSMFAPitchEnergyDataset(
        config=config,
        max_utts=config.MAX_UTTS,
    )

    if len(dataset) == 0:
        raise RuntimeError("Dataset is empty.")

    if len(dataset) == 1:
        train_set = dataset
        val_set = dataset
        print("Overfit mode: one sample used for train and val.")
    else:
        val_size = max(1, int(0.1 * len(dataset)))
        train_size = len(dataset) - val_size

        train_set, val_set = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(1234),
        )

    print(f"Train size: {len(train_set)}")
    print(f"Val size:   {len(val_set)}")

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    model = FastSpeech2Variance(
        config,
        vocab_size=config.vocab_size,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=1e-6,
    )

    best_loss = float("inf")
    no_improve = 0

    for epoch in range(1, config.teacher_epochs + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

        for batch in pbar:
            text_ids = batch["text_ids"].to(device)
            duration = batch["duration"].to(device)
            pitch = batch["pitch"].to(device)
            energy = batch["energy"].to(device)
            text_mask = batch["text_mask"].to(device)
            text_pad_mask = batch["text_pad_mask"].to(device)
            mel = batch["mel"].to(device)
            mel_mask = batch["mel_mask"].to(device)

            mel_max_len = mel.size(1)

            optimizer.zero_grad(set_to_none=True)

            mel_pred, dur_pred, pitch_pred, energy_pred = model(
                text_ids=text_ids,
                duration=duration,
                pitch_target=pitch,
                energy_target=energy,
                mel_max_len=mel_max_len,
                text_mask=text_mask,
                text_pad_mask=text_pad_mask,
            )

            mel_loss = masked_mse(mel_pred, mel, mel_mask)

            dur_target = torch.log(duration.float().clamp(min=1.0))
            dur_loss = masked_mse(dur_pred, dur_target, text_mask)

            pitch_loss = masked_mse(pitch_pred, pitch, text_mask)
            energy_loss = masked_mse(energy_pred, energy, text_mask)

            loss = (
                mel_loss
                + 0.01 * dur_loss
                + 0.1 * pitch_loss
                + 0.1 * energy_loss
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.grad_clip_thresh,
            )
            optimizer.step()

            total_loss += loss.item()

            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "mel": f"{mel_loss.item():.4f}",
                    "dur": f"{dur_loss.item():.4f}",
                    "pit": f"{pitch_loss.item():.4f}",
                    "ene": f"{energy_loss.item():.4f}",
                }
            )

        avg_train = total_loss / max(1, len(train_loader))

        model.eval()
        val_total = 0.0
        val_mel_total = 0.0
        val_dur_total = 0.0
        val_pitch_total = 0.0
        val_energy_total = 0.0

        with torch.no_grad():
            for batch in val_loader:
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

                mel_loss = masked_mse(mel_pred, mel, mel_mask)

                dur_target = torch.log(duration.float().clamp(min=1.0))
                dur_loss = masked_mse(dur_pred, dur_target, text_mask)

                pitch_loss = masked_mse(pitch_pred, pitch, text_mask)
                energy_loss = masked_mse(energy_pred, energy, text_mask)

                loss = (
                    mel_loss
                    + 0.01 * dur_loss
                    + 0.1 * pitch_loss
                    + 0.1 * energy_loss
                )

                val_total += loss.item()
                val_mel_total += mel_loss.item()
                val_dur_total += dur_loss.item()
                val_pitch_total += pitch_loss.item()
                val_energy_total += energy_loss.item()

        val_avg = val_total / max(1, len(val_loader))
        val_mel = val_mel_total / max(1, len(val_loader))
        val_dur = val_dur_total / max(1, len(val_loader))
        val_pitch = val_pitch_total / max(1, len(val_loader))
        val_energy = val_energy_total / max(1, len(val_loader))

        print()
        print(f"Epoch {epoch}")
        print(f"Train Loss: {avg_train:.5f}")
        print(f"Val Loss:   {val_avg:.5f}")
        print(f"Val Mel:    {val_mel:.5f}")
        print(f"Val Dur:    {val_dur:.5f}")
        print(f"Val Pitch:  {val_pitch:.5f}")
        print(f"Val Energy: {val_energy:.5f}")

        if val_avg < best_loss:
            best_loss = val_avg
            no_improve = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "config": vars(config),
                    "vocab_size": config.vocab_size,
                    "epoch": epoch,
                    "loss": val_avg,
                },
                "fastspeech2_teacher_fp32.pth",
            )

            print("Saved best model: fastspeech2_teacher_fp32.pth")

        else:
            no_improve += 1
            print(f"No improvement: {no_improve}/{config.patience}")

            if no_improve >= config.patience:
                print("Early stopping triggered.")
                break

    print("Training done.")


if __name__ == "__main__":
    train()
