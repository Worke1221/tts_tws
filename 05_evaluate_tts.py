# 05_evaluate_tts.py

import os
import time
import csv
import torch
from torch.utils.data import DataLoader

from config_tts import Config
from data_libritts import preprocess_libritts, LibriTTSDataset, collate_fn, vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_layers import replace_linear_with_ternary, replace_ternary_with_binary_tws
from losses_tts import masked_mse


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def estimated_model_size_mb(model, mode: str):
    """
    Rough model size estimate:
    - FP32 parameters: 4 bytes
    - TernaryLinear latent weights still stored as FP32 in PyTorch; theoretical ternary uses 2 bits/weight.
    - BinaryLinear buffers use 2 binary matrices: 2 bits/weight total, plus FP32 scales/bias.
    This function reports actual PyTorch state_dict size and theoretical low-bit size approximately.
    """
    path = f"_tmp_{mode}.pth"
    torch.save(model.state_dict(), path)
    actual = os.path.getsize(path) / (1024 * 1024)
    os.remove(path)
    return actual


def evaluate_model(model, loader, device, name):
    model.eval()
    total_mel = 0.0
    total_dur = 0.0
    total_time = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            text_ids = batch["text_ids"].to(device)
            duration = batch["duration"].to(device)
            text_mask = batch["text_mask"].to(device)
            mel = batch["mel"].to(device)
            mel_mask = batch["mel_mask"].to(device)
            mel_max_len = mel.size(1)

            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            mel_pred, dur_pred = model(text_ids, duration, mel_max_len, text_mask)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.time()

            mel_loss = masked_mse(mel_pred, mel, mel_mask)
            dur_loss = masked_mse(dur_pred, duration, text_mask)

            total_mel += mel_loss.item()
            total_dur += dur_loss.item()
            total_time += (t1 - t0)
            n_batches += 1

    return {
        "model": name,
        "mel_mse": total_mel / max(n_batches, 1),
        "duration_mse": total_dur / max(n_batches, 1),
        "sec_per_batch": total_time / max(n_batches, 1),
    }


def build_fp32(config, ckpt_path, device):
    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def build_ternary(config, ckpt_path, device):
    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    model = replace_linear_with_ternary(model, config).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def build_binary(config, ckpt_path, device):
    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    model = replace_linear_with_ternary(model, config).to(device)
    model = replace_ternary_with_binary_tws(model, config).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def main():
    config = Config()
    config.vocab_size = vocab_size()
    device = config.device

    print("=" * 70)
    print("STEP 5: Evaluate FP32, ternary, and TWS binary TTS models")
    print("=" * 70)

    metadata = preprocess_libritts(config, split=config.SPLIT, max_utts=config.MAX_UTTS)
    dataset = LibriTTSDataset(metadata)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn,
                        num_workers=config.NUM_WORKERS)

    models = []

    if os.path.exists("fastspeech2_teacher_fp32.pth"):
        models.append(("FP32 teacher", build_fp32(config, "fastspeech2_teacher_fp32.pth", device)))
    if os.path.exists("student_ternary_distilled.pth"):
        models.append(("Ternary student", build_ternary(config, "student_ternary_distilled.pth", device)))
    if os.path.exists("fastspeech2_binary_final.pth"):
        models.append(("Binary TWS", build_binary(config, "fastspeech2_binary_final.pth", device)))

    results = []
    for name, model in models:
        r = evaluate_model(model, loader, device, name)
        r["params"] = count_params(model)
        r["pytorch_state_mb"] = estimated_model_size_mb(model, name.replace(" ", "_"))
        results.append(r)
        print(r)

    with open("tts_quant_eval_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "mel_mse", "duration_mse", "sec_per_batch", "params", "pytorch_state_mb"])
        writer.writeheader()
        writer.writerows(results)

    print("Saved: tts_quant_eval_results.csv")


if __name__ == "__main__":
    main()
