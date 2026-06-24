# 02_train_ternary_distill.py

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from config_tts import Config
from data_libritts import preprocess_libritts, LibriTTSDataset, collate_fn, vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_layers import replace_linear_with_ternary
from losses_tts import TTSDistillationLoss


def train():
    config = Config()
    config.vocab_size = vocab_size()
    device = config.device

    print("=" * 70)
    print("STEP 2: Train ternary student with FP32 teacher distillation")
    print("=" * 70)
    print(f"Device: {device}")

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

    ckpt = torch.load("fastspeech2_teacher_fp32.pth", map_location=device)

    teacher = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    student.load_state_dict(ckpt["model"])
    student = replace_linear_with_ternary(student, config).to(device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=config.ternary_lr, weight_decay=1e-6)
    criterion = TTSDistillationLoss(alpha_teacher=0.5, hidden_weight=0.05)

    best_loss = float("inf")

    for epoch in range(1, config.ternary_epochs + 1):
        student.train()
        total = 0.0
        pbar = tqdm(train_loader, desc=f"Ternary epoch {epoch}")

        for batch in pbar:
            text_ids = batch["text_ids"].to(device)
            duration = batch["duration"].to(device)
            text_mask = batch["text_mask"].to(device)
            mel = batch["mel"].to(device)
            mel_mask = batch["mel_mask"].to(device)
            mel_max_len = mel.size(1)

            with torch.no_grad():
                teacher_out = teacher(text_ids, duration, mel_max_len, text_mask, return_hidden=True)

            student_out = student(text_ids, duration, mel_max_len, text_mask, return_hidden=True)
            loss_dict = criterion(student_out, teacher_out, mel, duration, mel_mask, text_mask)
            loss = loss_dict["loss"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), config.grad_clip_thresh)
            optimizer.step()

            total += loss.item()
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                hard=f"{loss_dict['hard_mel'].item():.4f}",
                soft=f"{loss_dict['soft_mel'].item():.4f}",
                dur=f"{loss_dict['dur_loss'].item():.4f}",
            )

        avg = total / max(len(train_loader), 1)
        print(f"Epoch {epoch}: avg_loss={avg:.5f}")

        if avg < best_loss:
            best_loss = avg
            torch.save({
                "model": student.state_dict(),
                "config": vars(config),
                "vocab_size": config.vocab_size,
                "epoch": epoch,
                "loss": avg,
            }, "student_ternary_distilled.pth")
            print("Saved best: student_ternary_distilled.pth")

    print("Done.")


if __name__ == "__main__":
    train()
