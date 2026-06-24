import argparse
import json
import os
import time
import wave
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

import torch
from torch.utils.data import DataLoader

from config_tts import Config
from data_libritts_mfa_pitch_energy import (
    LibriTTSMFAPitchEnergyDataset,
    collate_fn,
    vocab_size,
)
from fastspeech2_model_variance import FastSpeech2Variance

from quant_layers_ternary_qat import replace_linear_conv_with_ternary_qat
from quant_layers_binary_tws import replace_linear_conv_with_binary_tws
from quant_layers_sparse_ternary_qat import replace_linear_conv_with_sparse_ternary_qat
from quant_layers_int4_qat import replace_linear_conv_with_int4_qat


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


def build_acoustic_model(method, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = ckpt.get("vocab_size", vocab_size())

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)

    qinfo = ckpt.get("quantization", {})
    method_lower = method.lower()

    if "ternary" in method_lower and "sparse" not in method_lower:
        model, _ = replace_linear_conv_with_ternary_qat(
            model,
            quantize_mel_proj=bool(qinfo.get("mel_proj_quantized", False)),
            per_channel=True,
        )

    elif "sparse" in method_lower:
        model, _ = replace_linear_conv_with_sparse_ternary_qat(
            model,
            quantize_mel_proj=bool(qinfo.get("mel_proj_quantized", False)),
            per_channel=True,
            threshold_mult=float(qinfo.get("threshold_mult", 0.9)),
        )

    elif "binary" in method_lower or "tws" in method_lower:
        model, _ = replace_linear_conv_with_binary_tws(
            model,
            quantize_mel_proj=bool(qinfo.get("mel_proj_quantized", False)),
            per_channel=True,
        )

    elif "int4" in method_lower and "kd" in method_lower:
        model, _ = replace_linear_conv_with_int4_qat(
            model,
            quantize_mel_proj=bool(qinfo.get("mel_proj_quantized", False)),
            per_channel=True,
        )

    # INT8/INT4 PTQ dequant checkpoints and FP32 checkpoint use normal model structure.
    model.load_state_dict(ckpt["model"], strict=False)
    model.to(device)
    model.eval()

    return model, config


def load_hifigan(device):
    import sys

    from evaluate_joint_binary_tws_tts_vocoder import load_fp32_generator

    hifigan_dir = Path("/home/worke/FastSpeech2/hifigan")
    sys.path.append(str(hifigan_dir))
    sys.path.append(str(hifigan_dir.parent))

    config_path = hifigan_dir / "config.json"
    ckpt_path = hifigan_dir / "generator_universal.pth.tar"

    if not config_path.exists():
        raise FileNotFoundError(f"Missing HiFi-GAN config: {config_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing HiFi-GAN checkpoint: {ckpt_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        h = json.load(f)

    generator = load_fp32_generator(str(ckpt_path), str(config_path), torch.device(device))
    sampling_rate = int(h["sampling_rate"])
    return generator, sampling_rate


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


def wav_duration_sec(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def run_full_tts_one(model, generator, batch, device):
    text_ids = batch["text_ids"].to(device)
    duration = batch["duration"].to(device)
    pitch = batch["pitch"].to(device)
    energy = batch["energy"].to(device)
    text_mask = batch["text_mask"].to(device)
    text_pad_mask = batch["text_pad_mask"].to(device)
    mel = batch["mel"].to(device)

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

    # mel_pred shape: [B, T, 80]
    # HiFi-GAN expects [B, 80, T]
    mel_for_vocoder = mel_pred.transpose(1, 2)

    wav = generator(mel_for_vocoder)

    return wav, mel_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out_dir", default="full_rtf_wavs")
    parser.add_argument("--max_files", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--out_json", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 90)
    print("Full text/phones-to-WAV RTF")
    print("=" * 90)
    print("Method:", args.method)
    print("Checkpoint:", args.ckpt)
    print("Device:", device)
    print("This measures: dataset phones/features -> acoustic model -> mel -> HiFi-GAN -> WAV")

    acoustic_model, config = build_acoustic_model(args.method, args.ckpt, device)
    generator, sr = load_hifigan(device)

    dataset = LibriTTSMFAPitchEnergyDataset(
        config=config,
        max_utts=max(args.max_files + args.warmup, args.max_files),
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    out_dir = Path(args.out_dir) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    seen = 0

    with torch.no_grad():
        for batch in loader:
            utt_id = batch["utt_ids"][0]
            text = batch["texts"][0]

            if device == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()

            wav, mel_pred = run_full_tts_one(acoustic_model, generator, batch, device)

            if device == "cuda":
                torch.cuda.synchronize()

            t1 = time.perf_counter()

            if seen < args.warmup:
                seen += 1
                continue

            wav_path = out_dir / f"{seen - args.warmup:03d}_{utt_id}.wav"
            save_wav(wav_path, wav, sr)

            synth_time = t1 - t0
            audio_duration = wav_duration_sec(wav_path)
            rtf = synth_time / max(audio_duration, 1e-8)

            row = {
                "method": args.method,
                "utt_id": utt_id,
                "text": text,
                "wav_path": str(wav_path),
                "synthesis_time_sec": synth_time,
                "audio_duration_sec": audio_duration,
                "rtf": rtf,
                "mel_shape": list(mel_pred.shape),
            }
            rows.append(row)

            print(
                f"{utt_id:25s} "
                f"time={synth_time:.4f}s "
                f"duration={audio_duration:.4f}s "
                f"RTF={rtf:.4f} "
                f"text={text[:60]}"
            )

            seen += 1

            if len(rows) >= args.max_files:
                break

    avg_time = sum(r["synthesis_time_sec"] for r in rows) / len(rows)
    avg_dur = sum(r["audio_duration_sec"] for r in rows) / len(rows)
    avg_rtf = sum(r["rtf"] for r in rows) / len(rows)

    summary = {
        "method": args.method,
        "checkpoint": args.ckpt,
        "device": device,
        "num_files": len(rows),
        "avg_synthesis_time_sec": avg_time,
        "avg_audio_duration_sec": avg_dur,
        "avg_rtf": avg_rtf,
        "note": "Full pipeline timing: acoustic model mel prediction + FP32 HiFi-GAN vocoder.",
    }

    output = {
        "summary": summary,
        "rows": rows,
    }

    out_json = args.out_json
    if out_json is None:
        out_json = f"full_rtf_{args.method}.json"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\nSummary")
    print("Average synthesis time:", avg_time)
    print("Average audio duration:", avg_dur)
    print("Average full RTF:", avg_rtf)
    print("Saved:", out_json)


if __name__ == "__main__":
    main()
