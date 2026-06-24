import argparse
import json
import subprocess
import tempfile
import time
import wave
from pathlib import Path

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


def build_model(method, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = ckpt.get("vocab_size", vocab_size())

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)
    qinfo = ckpt.get("quantization", {})
    method_lower = method.lower()

    if "sparse" in method_lower:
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
    elif "ternary" in method_lower:
        model, _ = replace_linear_conv_with_ternary_qat(
            model,
            quantize_mel_proj=bool(qinfo.get("mel_proj_quantized", False)),
            per_channel=True,
        )

    model.load_state_dict(ckpt["model"], strict=False)
    model.to(device)
    model.eval()

    return model, config


def wav_duration_sec(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out_dir", default="full_rtf_wavs")
    parser.add_argument("--out_json", default=None)
    parser.add_argument("--max_files", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 90)
    print("FULL text/phones-to-WAV RTF using existing mel_to_wav.py")
    print("=" * 90)
    print("Method:", args.method)
    print("Checkpoint:", args.ckpt)
    print("Device:", device)
    print("Pipeline: phones/features -> acoustic model -> temp mel.pt -> mel_to_wav.py -> WAV")

    model, config = build_model(args.method, args.ckpt, device)

    dataset = LibriTTSMFAPitchEnergyDataset(
        config=config,
        max_utts=args.max_files + args.warmup,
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

    tmp_dir = Path("full_rtf_tmp_mels") / args.method
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    seen = 0

    for batch in loader:
        utt_id = batch["utt_ids"][0]
        text = batch["texts"][0]

        text_ids = batch["text_ids"].to(device)
        duration = batch["duration"].to(device)
        pitch = batch["pitch"].to(device)
        energy = batch["energy"].to(device)
        text_mask = batch["text_mask"].to(device)
        text_pad_mask = batch["text_pad_mask"].to(device)
        mel = batch["mel"].to(device)
        mel_max_len = mel.size(1)

        if device == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()

        with torch.no_grad():
            mel_pred, dur_pred, pitch_pred, energy_pred = model(
                text_ids=text_ids,
                duration=duration,
                pitch_target=pitch,
                energy_target=energy,
                mel_max_len=mel_max_len,
                text_mask=text_mask,
                text_pad_mask=text_pad_mask,
            )

        temp_mel_path = tmp_dir / f"{seen:03d}_{utt_id}.pt"
        wav_path = out_dir / f"{seen:03d}_{utt_id}.wav"

        torch.save(
            {
                "utt_id": utt_id,
                "text": text,
                "mel_pred": mel_pred[0].detach().cpu(),
                "mel_gt": mel[0].detach().cpu(),
            },
            temp_mel_path,
        )

        cmd = [
            "python",
            "mel_to_wav.py",
            "--mel_file",
            str(temp_mel_path),
            "--mel_key",
            "mel_pred",
            "--output",
            str(wav_path),
        ]

        subprocess.run(cmd, check=True)

        if device == "cuda":
            torch.cuda.synchronize()

        t1 = time.perf_counter()

        if seen < args.warmup:
            seen += 1
            continue

        synth_time = t1 - t0
        audio_duration = wav_duration_sec(wav_path)
        rtf = synth_time / max(audio_duration, 1e-8)

        row = {
            "method": args.method,
            "utt_id": utt_id,
            "text": text,
            "temp_mel_path": str(temp_mel_path),
            "wav_path": str(wav_path),
            "synthesis_time_sec": synth_time,
            "audio_duration_sec": audio_duration,
            "rtf": rtf,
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
        "num_files": len(rows),
        "avg_synthesis_time_sec": avg_time,
        "avg_audio_duration_sec": avg_dur,
        "avg_rtf": avg_rtf,
        "note": "Full timing includes acoustic model mel prediction plus mel_to_wav.py HiFi-GAN waveform generation.",
    }

    out_json = args.out_json or f"full_rtf_{args.method}.json"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)

    print("\nSummary")
    print("Average synthesis time:", avg_time)
    print("Average audio duration:", avg_dur)
    print("Average full RTF:", avg_rtf)
    print("Saved:", out_json)


if __name__ == "__main__":
    main()
