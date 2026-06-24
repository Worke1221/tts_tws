# 01_train_sparse_ternary_qat_mfa_pe.py
#
# Entropy-Aware Sparse Ternary QAT.
#
# Goal:
#   Increase zero ratio in ternary weights while preserving meaningful TTS.
#
# Recommended first runs:
#   threshold_mult=0.7, sparsity_lambda=1e-5
#   threshold_mult=1.0, sparsity_lambda=1e-5
#   threshold_mult=1.2, sparsity_lambda=5e-6

import json
import argparse
from pathlib import Path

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
from quant_layers_sparse_ternary_qat import (
    replace_linear_conv_with_sparse_ternary_qat,
    count_sparse_ternary_modules,
    sparse_ternary_state_report,
    sparse_regularization_loss,
)


def apply_saved_config(config, ckpt_config):
    if not isinstance(ckpt_config, dict):
        return config

    for k, v in ckpt_config.items():
        if hasattr(config, k):
            try:
                setattr(config, k, v)
            except Exception:
                pass

    return config


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_ckpt", default="fastspeech2_teacher_fp32_mfa_sil_norm_pe_best.pth")
    parser.add_argument("--out_ckpt", default="fastspeech2_sparse_ternary_qat.pth")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--threshold_mult", type=float, default=0.7)
    parser.add_argument("--sparsity_lambda", type=float, default=1e-5)
    parser.add_argument("--target_zero_ratio", type=float, default=0.70)

    parser.add_argument("--quantize_mel_proj", action="store_true")
    args = parser.parse_args()

    if not Path(args.fp32_ckpt).exists():
        raise FileNotFoundError(f"Missing checkpoint: {args.fp32_ckpt}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 90)
    print("Entropy-Aware Sparse Ternary QAT")
    print("=" * 90)
    print("Device:", device)
    print("FP32 checkpoint:", args.fp32_ckpt)
    print("Output checkpoint:", args.out_ckpt)
    print("LR:", args.lr)
    print("Batch size:", args.batch_size)
    print("threshold_mult:", args.threshold_mult)
    print("sparsity_lambda:", args.sparsity_lambda)
    print("target_zero_ratio:", args.target_zero_ratio)
    print("Quantize mel_proj:", args.quantize_mel_proj)

    ckpt = torch.load(args.fp32_ckpt, map_location="cpu", weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = ckpt.get("vocab_size", vocab_size())
    config.batch_size = args.batch_size
    config.NUM_WORKERS = args.num_workers

    print("Vocab size:", config.vocab_size)

    dataset = LibriTTSMFAPitchEnergyDataset(config=config, max_utts=config.MAX_UTTS)

    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size

    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(1234),
    )

    print("Train size:", len(train_set))
    print("Val size:", len(val_set))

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

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)
    model.load_state_dict(ckpt["model"], strict=False)

    model, replaced = replace_linear_conv_with_sparse_ternary_qat(
        model,
        quantize_mel_proj=args.quantize_mel_proj,
        per_channel=True,
        threshold_mult=args.threshold_mult,
    )

    n_linear, n_conv = count_sparse_ternary_modules(model)

    print("SparseTernary Linear modules:", n_linear)
    print("SparseTernary Conv1d modules:", n_conv)
    print("Total replaced:", len(replaced))
    print("First 20 replaced modules:")
    for r in replaced[:20]:
        print(" ", r)

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-6,
    )

    best_loss = float("inf")
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_total = 0.0

        pbar = tqdm(train_loader, desc=f"Sparse Ternary QAT Epoch {epoch}")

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

            sparse_loss = sparse_regularization_loss(
                model,
                target_zero_ratio=args.target_zero_ratio,
            ).to(device)

            loss = (
                mel_loss
                + 0.01 * dur_loss
                + 0.1 * pitch_loss
                + 0.1 * energy_loss
                + args.sparsity_lambda * sparse_loss
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_thresh)
            optimizer.step()

            train_total += loss.item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "mel": f"{mel_loss.item():.4f}",
                "sparse": f"{sparse_loss.item():.4f}",
            })

        train_avg = train_total / max(1, len(train_loader))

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

        summary, rows = sparse_ternary_state_report(model)

        print()
        print(f"Epoch {epoch}")
        print(f"Train Loss: {train_avg:.5f}")
        print(f"Val Loss:   {val_avg:.5f}")
        print(f"Val Mel:    {val_mel:.5f}")
        print(f"Val Dur:    {val_dur:.5f}")
        print(f"Val Pitch:  {val_pitch:.5f}")
        print(f"Val Energy: {val_energy:.5f}")
        print("Sparse ternary summary:", summary)

        if val_avg < best_loss:
            best_loss = val_avg
            no_improve = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "config": vars(config),
                    "vocab_size": config.vocab_size,
                    "source_fp32_ckpt": args.fp32_ckpt,
                    "quantization": {
                        "type": "entropy-aware sparse ternary QAT",
                        "weights": "{-1, 0, +1} with threshold ternarization",
                        "threshold_mult": args.threshold_mult,
                        "sparsity_lambda": args.sparsity_lambda,
                        "target_zero_ratio": args.target_zero_ratio,
                        "activations": "FP32",
                        "vocoder_quantized": False,
                        "mel_proj_quantized": args.quantize_mel_proj,
                    },
                    "epoch": epoch,
                    "loss": val_avg,
                    "sparse_ternary_summary": summary,
                    "replaced_modules": replaced,
                },
                args.out_ckpt,
            )

            with open("sparse_ternary_qat_report.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "best_epoch": epoch,
                        "best_loss": val_avg,
                        "summary": summary,
                        "layers": rows,
                        "replaced_modules": replaced,
                    },
                    f,
                    indent=2,
                )

            print("Saved best sparse ternary QAT checkpoint:", args.out_ckpt)

        else:
            no_improve += 1
            print(f"No improvement: {no_improve}/{args.patience}")

            if no_improve >= args.patience:
                print("Early stopping triggered.")
                break

    print("Sparse ternary QAT training done.")


if __name__ == "__main__":
    train()
