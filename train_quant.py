# 09_train_int_qat.py
import argparse, torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from config_tts import Config
from data_libritts import preprocess_libritts, LibriTTSDataset, collate_fn, vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_int import replace_linear_with_qat, convert_qat_to_ptq
from losses_tts import TTSDistillationLoss


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--bits", type=int, choices=[8,4], required=True); parser.add_argument("--epochs", type=int, default=None); args = parser.parse_args()
    config = Config(); config.vocab_size = vocab_size(); device = config.device
    epochs = args.epochs if args.epochs is not None else (config.ternary_epochs if args.bits == 4 else config.binary_epochs)
    metadata = preprocess_libritts(config, split=config.SPLIT, max_utts=config.MAX_UTTS); dataset = LibriTTSDataset(metadata)
    val_size = max(1, int(0.1*len(dataset))); train_size = len(dataset) - val_size
    train_set, _ = random_split(dataset, [train_size, val_size])
    loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=config.NUM_WORKERS, pin_memory=torch.cuda.is_available())
    teacher_ckpt = torch.load("fastspeech2_teacher_fp32.pth", map_location=device)
    teacher = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device); teacher.load_state_dict(teacher_ckpt["model"], strict=True); teacher.eval()
    for p in teacher.parameters(): p.requires_grad = False
    student = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device); student.load_state_dict(teacher_ckpt["model"], strict=True)
    student = replace_linear_with_qat(student, config, num_bits=args.bits).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.ternary_lr, weight_decay=1e-6)
    criterion = TTSDistillationLoss(alpha_teacher=0.6 if args.bits == 8 else 0.75, hidden_weight=0.03)
    best = float("inf"); best_path = f"fastspeech2_int{args.bits}_qat_fakequant_best.pth"
    for epoch in range(1, epochs+1):
        student.train(); total = 0.0; pbar = tqdm(loader, desc=f"INT{args.bits} QAT epoch {epoch}")
        for batch in pbar:
            text_ids=batch["text_ids"].to(device); duration=batch["duration"].to(device); text_mask=batch["text_mask"].to(device); mel=batch["mel"].to(device); mel_mask=batch["mel_mask"].to(device); mel_max_len=mel.size(1)
            with torch.no_grad(): teacher_out = teacher(text_ids, duration, mel_max_len, text_mask, return_hidden=True)
            student_out = student(text_ids, duration, mel_max_len, text_mask, return_hidden=True)
            loss_dict = criterion(student_out, teacher_out, mel, duration, mel_mask, text_mask); loss = loss_dict["loss"]
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), config.grad_clip_thresh); optimizer.step()
            total += loss.item(); pbar.set_postfix(loss=f"{loss.item():.4f}", hard=f"{loss_dict['hard_mel'].item():.4f}", soft=f"{loss_dict['soft_mel'].item():.4f}", dur=f"{loss_dict['dur_loss'].item():.4f}")
        avg = total/max(len(loader),1); print(f"Epoch {epoch}: avg_loss={avg:.5f}")
        if avg < best:
            best = avg; torch.save({"model": student.state_dict(), "config": vars(config), "vocab_size": config.vocab_size, "quant_type": f"INT{args.bits}_QAT_fakequant", "epoch": epoch, "loss": avg}, best_path); print(f"Saved: {best_path}")
    qat_ckpt = torch.load(best_path, map_location=device)
    final_model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device); final_model.load_state_dict(teacher_ckpt["model"], strict=True)
    final_model = replace_linear_with_qat(final_model, config, num_bits=args.bits).to(device); final_model.load_state_dict(qat_ckpt["model"], strict=True)
    final_model = convert_qat_to_ptq(final_model).to(device)
    out_path = f"fastspeech2_int{args.bits}_qat.pth"
    torch.save({"model": final_model.state_dict(), "config": vars(config), "vocab_size": config.vocab_size, "quant_type": f"INT{args.bits}_QAT_converted_weight_only", "source_fakequant": best_path}, out_path)
    print(f"Saved final converted QAT model: {out_path}")

if __name__ == "__main__": main()
