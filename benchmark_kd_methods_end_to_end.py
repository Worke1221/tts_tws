#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
import time
import wave
from pathlib import Path
from statistics import mean, median

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

import torch
from torch.utils.data import DataLoader

from data_libritts_mfa_pitch_energy import LibriTTSMFAPitchEnergyDataset, collate_fn
from evaluate_joint_binary_tws_tts_vocoder import load_fp32_generator
from measure_full_text_to_wav_rtf import build_acoustic_model, run_full_tts_one

METHODS = {
    "INT4_PTQ": {
        "acoustic_ckpt": "fastspeech2_int4_ptq_dequant.pth",
        "vocoder_ckpt": "hifigan_int4_qat_kd/hifigan_int4_qat_kd_best_dequant.pth.tar",
    },
    "INT4_KD": {
        "acoustic_ckpt": "kd_results/checkpoints/fastspeech2_int4_kd.pth",
        "vocoder_ckpt": "hifigan_int4_qat_kd/hifigan_int4_qat_kd_best_dequant.pth.tar",
    },
    "TERNARY_KD": {
        "acoustic_ckpt": "kd_results/checkpoints/fastspeech2_ternary_kd.pth",
        "vocoder_ckpt": "hifigan_ternary_kd/hifigan_ternary_kd_best_dequant.pth.tar",
    },
    "BINARY_TWS_KD": {
        "acoustic_ckpt": "kd_results/checkpoints/fastspeech2_binary_tws_kd.pth",
        "vocoder_ckpt": "hifigan_binary_tws_kd/hifigan_binary_tws_kd_best_dequant.pth.tar",
    },
}


def wav_duration_sec(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def save_wav(path, audio, sr):
    import numpy as np

    audio = audio.detach().cpu().float().view(-1)
    audio = torch.clamp(audio, -1.0, 1.0)
    audio_np = (audio.numpy() * 32767.0).astype("int16")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(audio_np.tobytes())


def load_vocoder(ckpt_path, config_json, device):
    hifigan_dir = Path(config_json).resolve().parent
    sys.path.append(str(hifigan_dir))
    sys.path.append(str(hifigan_dir.parent))

    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing vocoder checkpoint: {ckpt_path}")
    return load_fp32_generator(str(ckpt_path), str(config_json), device)


def build_batches(config, max_files, warmup):
    dataset = LibriTTSMFAPitchEnergyDataset(
        config=config,
        max_utts=max(max_files + warmup, max_files),
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) >= max_files + warmup:
            break
    if len(batches) <= warmup:
        raise RuntimeError(f"Only {len(batches)} batches found; warmup={warmup}.")
    return batches


def to_device(batch, device):
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def run_method(method, acoustic_ckpt, vocoder_ckpt, hifigan_config, batches, device, out_dir, warmup):
    print("=" * 90)
    print("End-to-end KD method:", method)
    print("Acoustic checkpoint:", acoustic_ckpt)
    print("Vocoder checkpoint:", vocoder_ckpt)

    acoustic_model, _ = build_acoustic_model(method, acoustic_ckpt, device)
    vocoder = load_vocoder(vocoder_ckpt, hifigan_config, torch.device(device))

    with open(hifigan_config, "r", encoding="utf-8") as f:
        sr = int(json.load(f)["sampling_rate"])

    wav_dir = out_dir / "wavs" / method
    wav_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with torch.no_grad():
        for idx, batch_cpu in enumerate(batches):
            batch = to_device(batch_cpu, device)
            utt_id = batch["utt_ids"][0]
            text = batch["texts"][0]

            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            wav, mel_pred = run_full_tts_one(acoustic_model, vocoder, batch, device)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            if idx < warmup:
                continue

            sample_idx = idx - warmup
            wav_path = wav_dir / f"{sample_idx:03d}_{utt_id}.wav"
            save_wav(wav_path, wav, sr)
            audio_sec = wav_duration_sec(wav_path)
            rtf = elapsed / max(audio_sec, 1e-12)

            row = {
                "method": method,
                "sample_index": sample_idx,
                "utt_id": utt_id,
                "text": text,
                "wav_path": str(wav_path),
                "synthesis_time_sec": elapsed,
                "audio_duration_sec": audio_sec,
                "rtf": rtf,
                "mel_shape": json.dumps(list(mel_pred.shape)),
                "acoustic_ckpt": str(acoustic_ckpt),
                "vocoder_ckpt": str(vocoder_ckpt),
            }
            rows.append(row)
            print(f"{method:24s} {sample_idx:03d} RTF={rtf:.5f} dur={audio_sec:.3f}s {utt_id}")

    return rows


def summarize(rows):
    by_method = {}
    for method in sorted({r["method"] for r in rows}):
        mrows = [r for r in rows if r["method"] == method]
        rtfs = [float(r["rtf"]) for r in mrows]
        total_time = sum(float(r["synthesis_time_sec"]) for r in mrows)
        total_audio = sum(float(r["audio_duration_sec"]) for r in mrows)
        by_method[method] = {
            "num_files": len(mrows),
            "avg_synthesis_time_sec": total_time / max(len(mrows), 1),
            "avg_audio_duration_sec": total_audio / max(len(mrows), 1),
            "avg_rtf": mean(rtfs),
            "median_rtf": median(rtfs),
            "global_rtf": total_time / max(total_audio, 1e-12),
            "vocoder_ckpt": mrows[0]["vocoder_ckpt"] if mrows else "",
        }
    return by_method


def main():
    parser = argparse.ArgumentParser(description="End-to-end RTF for KD acoustic/vocoder methods.")
    parser.add_argument("--max_files", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out_dir", type=Path, default=Path("end_to_end_kd_methods"))
    parser.add_argument("--hifigan_config_json", default="/home/worke/FastSpeech2/hifigan/config.json")
    parser.add_argument(
        "--fp32_vocoder_for_all",
        action="store_true",
        help="Use FP32 HiFi-GAN for every method instead of available KD/dequant vocoders.",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available.")

    device = args.device
    args.out_dir.mkdir(parents=True, exist_ok=True)

    first_method = "TERNARY_KD"
    _, config = build_acoustic_model(first_method, METHODS[first_method]["acoustic_ckpt"], device)
    batches = build_batches(config, args.max_files, args.warmup)

    fp32_vocoder = "/home/worke/FastSpeech2/hifigan/generator_universal.pth.tar"
    all_rows = []
    for method, info in METHODS.items():
        vocoder_ckpt = fp32_vocoder if args.fp32_vocoder_for_all else info["vocoder_ckpt"]
        rows = run_method(
            method=method,
            acoustic_ckpt=info["acoustic_ckpt"],
            vocoder_ckpt=vocoder_ckpt,
            hifigan_config=args.hifigan_config_json,
            batches=batches,
            device=device,
            out_dir=args.out_dir,
            warmup=args.warmup,
        )
        all_rows.extend(rows)

    detail_csv = args.out_dir / "kd_end_to_end_rtf_detail.csv"
    with detail_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    summary = summarize(all_rows)
    summary_json = args.out_dir / "kd_end_to_end_rtf_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_csv = args.out_dir / "kd_end_to_end_rtf_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["method", "num_files", "avg_synthesis_time_sec", "avg_audio_duration_sec", "avg_rtf", "median_rtf", "global_rtf", "vocoder_ckpt"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, metrics in summary.items():
            writer.writerow({"method": method, **metrics})

    print("[DONE] KD end-to-end RTF complete")
    print("Detail CSV:", detail_csv)
    print("Summary CSV:", summary_csv)
    print("Summary JSON:", summary_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
