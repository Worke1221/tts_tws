# 04_finetune_binary.py

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from config_tts import Config
from data_libritts import preprocess_libritts, LibriTTSDataset, collate_fn, vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_layers import (
    replace_linear_with_ternary,
    replace_ternary_with_binary_tws,
    freeze_binary_weights_train_scales,
)
from losses_tts import TTSDistillationLoss


def build_binary_model(config, checkpoint_path, device):
    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    model = replace_linear_with_ternary(model, config).to(device)
    model = replace_ternary_with_binary_tws(model, config).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def train():
    config = Config()
    config.vocab_size = vocab_size()
    device = config.device

    print("=" * 70)
    print("STEP 4: Fine-tune TWS binary model")
    print("=" * 70)

    metadata = preprocess_libritts(config, split=config.SPLIT, max_utts=config.MAX_UTTS)
    dataset = LibriTTSDataset(metadata)

    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_set, _ = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    teacher_ckpt = torch.load("fastspeech2_teacher_fp32.pth", map_location=device)
    teacher = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    teacher.load_state_dict(teacher_ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    binary_model = build_binary_model(config, "fastspeech2_binary_tws_init.pth", device)
    freeze_binary_weights_train_scales(binary_model)

    trainable = [p for p in binary_model.parameters() if p.requires_grad]
    print(f"Trainable parameters after freezing: {sum(p.numel() for p in trainable):,}")

    optimizer = torch.optim.AdamW(trainable, lr=config.binary_lr, weight_decay=0.0)
    criterion = TTSDistillationLoss(alpha_teacher=0.7, hidden_weight=0.02)

    best_loss = float("inf")

    for epoch in range(1, config.binary_epochs + 1):
        binary_model.train()
        total = 0.0
        pbar = tqdm(train_loader, desc=f"Binary epoch {epoch}")

        for batch in pbar:
            text_ids = batch["text_ids"].to(device)
            duration = batch["duration"].to(device)
            text_mask = batch["text_mask"].to(device)
            mel = batch["mel"].to(device)
            mel_mask = batch["mel_mask"].to(device)
            mel_max_len = mel.size(1)

            with torch.no_grad():
                teacher_out = teacher(text_ids, duration, mel_max_len, text_mask, return_hidden=True)

            student_out = binary_model(text_ids, duration, mel_max_len, text_mask, return_hidden=True)
            loss_dict = criterion(student_out, teacher_out, mel, duration, mel_mask, text_mask)
            loss = loss_dict["loss"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip_thresh)
            optimizer.step()

            total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", hard=f"{loss_dict['hard_mel'].item():.4f}",
                             soft=f"{loss_dict['soft_mel'].item():.4f}", dur=f"{loss_dict['dur_loss'].item():.4f}")

        avg = total / max(len(train_loader), 1)
        print(f"Epoch {epoch}: avg_loss={avg:.5f}")

        if avg < best_loss:
            best_loss = avg
            torch.save({
                "model": binary_model.state_dict(),
                "config": vars(config),
                "vocab_size": config.vocab_size,
                "epoch": epoch,
                "loss": avg,
            }, "fastspeech2_binary_final.pth")
            print("Saved best: fastspeech2_binary_final.pth")

    print("Done.")


if __name__ == "__main__":
    train()
