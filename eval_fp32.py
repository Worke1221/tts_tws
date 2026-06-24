# 07_evaluate_fp32_quality.py
import os, csv, time, torch
from torch.utils.data import DataLoader
from config_tts import Config
from data_libritts import preprocess_libritts, LibriTTSDataset, collate_fn, vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from losses_tts import masked_mse


def main():
    config = Config(); config.vocab_size = vocab_size(); device = config.device
    metadata = preprocess_libritts(config, split=config.SPLIT, max_utts=config.MAX_UTTS)
    dataset = LibriTTSDataset(metadata)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=config.NUM_WORKERS)
    ckpt = torch.load("fastspeech2_teacher_fp32.pth", map_location=device)
    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    model.load_state_dict(ckpt["model"], strict=True); model.eval()
    total_mel = total_dur = total_time = 0.0; n = 0
    os.makedirs("eval_outputs_fp32", exist_ok=True)
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            text_ids = batch["text_ids"].to(device); duration = batch["duration"].to(device)
            text_mask = batch["text_mask"].to(device); mel = batch["mel"].to(device)
            mel_mask = batch["mel_mask"].to(device); mel_max_len = mel.size(1)
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.time(); mel_pred, dur_pred = model(text_ids, duration, mel_max_len, text_mask)
            if device == "cuda": torch.cuda.synchronize()
            total_time += time.time() - t0
            total_mel += masked_mse(mel_pred, mel, mel_mask).item(); total_dur += masked_mse(dur_pred, duration, text_mask).item(); n += 1
            if batch_idx < 5:
                torch.save({"utt_ids": batch["utt_ids"], "mel_pred": mel_pred.detach().cpu(), "mel_gt": mel.detach().cpu(), "mel_mask": mel_mask.detach().cpu()}, f"eval_outputs_fp32/batch_{batch_idx}.pt")
    results = {"model":"FP32 teacher", "mel_mse": total_mel/max(n,1), "duration_mse": total_dur/max(n,1), "sec_per_batch": total_time/max(n,1), "checkpoint":"fastspeech2_teacher_fp32.pth", "vocoder":"keep FP16/FP32 external vocoder"}
    with open("fp32_quality_results.csv","w",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(results.keys())); w.writeheader(); w.writerow(results)
    print(results); print("Saved: fp32_quality_results.csv and eval_outputs_fp32/")

if __name__ == "__main__": main()
