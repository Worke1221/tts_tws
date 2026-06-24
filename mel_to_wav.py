# mel_to_wav.py

import os
import sys
import json
import argparse
import torch
import numpy as np
from scipy.io.wavfile import write

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------
ROOT = "/data/disk0/Home/worke/FastSpeech2"
HIFIGAN_DIR = os.path.join(ROOT, "hifigan")
CHECKPOINT = os.path.join(HIFIGAN_DIR, "generator_universal.pth.tar")
CONFIG = os.path.join(HIFIGAN_DIR, "config.json")

sys.path.insert(0, HIFIGAN_DIR)

from models import Generator


class AttrDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

def load_torch_file(filepath, map_location):
    try:
        return torch.load(filepath, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(filepath, map_location=map_location)


MAX_WAV_VALUE = 32768.0


# =========================================================
# HiFi-GAN Loader
# =========================================================

def load_hifigan(device, checkpoint=CHECKPOINT, config=CONFIG, hifigan_dir=HIFIGAN_DIR):
    """
    Load HiFi-GAN generator using its matching config.json.
    """
    if hifigan_dir not in sys.path:
        sys.path.insert(0, hifigan_dir)

    if not os.path.exists(config):
        raise FileNotFoundError(f"Missing config: {config}")

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    with open(config, "r", encoding="utf-8") as f:
        h = AttrDict(json.load(f))

    generator = Generator(h).to(device)
    state_dict_g = load_torch_file(checkpoint, map_location=device)

    if "generator" in state_dict_g:
        generator.load_state_dict(state_dict_g["generator"])
    else:
        generator.load_state_dict(state_dict_g)

    generator.eval()
    generator.remove_weight_norm()

    return generator, h


# =========================================================
# Mel Loader
# =========================================================

def load_mel(mel_file, mel_key="mel_gt"):
    """
    Load mel from .pt file.

    Expected saved mel shape:
        [T, 80]

    Converted for HiFi-GAN:
        [1, 80, T]

    Important:
        Do NOT standardize mel here.
        Do NOT do (mel - mean) / std.
        Do NOT apply dB conversion here.
        Mel must already be in HiFi-GAN-compatible log-mel scale.
    """
    x = load_torch_file(mel_file, map_location="cpu")

    if isinstance(x, dict):
        if mel_key not in x:
            print("Available keys:", list(x.keys()))
            raise KeyError(f"Key '{mel_key}' not found in {mel_file}")
        mel = x[mel_key]
    else:
        mel = x

    mel = mel.float()

    # ---------------- Shape conversion ----------------
    # [T, 80] -> [1, 80, T]
    if mel.ndim == 2:
        if mel.shape[1] == 80:
            mel = mel.transpose(0, 1).unsqueeze(0)
        elif mel.shape[0] == 80:
            mel = mel.unsqueeze(0)
        else:
            raise ValueError(f"Unexpected 2D mel shape: {mel.shape}")

    # [B, T, 80] -> [B, 80, T]
    elif mel.ndim == 3:
        if mel.shape[-1] == 80:
            mel = mel.transpose(1, 2)
        elif mel.shape[1] == 80:
            pass
        else:
            raise ValueError(f"Unexpected 3D mel shape: {mel.shape}")

    else:
        raise ValueError(f"Unexpected mel ndim: {mel.ndim}, shape={mel.shape}")

    # Safety only: remove NaN/Inf, but do not normalize
    mel = torch.nan_to_num(mel, nan=0.0, posinf=10.0, neginf=-10.0)

    return mel.contiguous()


# =========================================================
# Mel to WAV
# =========================================================

def mel_to_wav(
    mel_file,
    output,
    mel_key="mel_gt",
    checkpoint=CHECKPOINT,
    config=CONFIG,
    hifigan_dir=HIFIGAN_DIR,
    stats_json=None,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    generator, h = load_hifigan(
        device,
        checkpoint=checkpoint,
        config=config,
        hifigan_dir=hifigan_dir,
    )
    mel = load_mel(mel_file, mel_key=mel_key).to(device)

    print(f"Mel file: {mel_file}")
    print(f"Mel key: {mel_key}")
    print(f"Mel shape: {tuple(mel.shape)}")
    print(
        f"Mel min/max/mean/std: "
        f"{mel.min().item():.4f} / "
        f"{mel.max().item():.4f} / "
        f"{mel.mean().item():.4f} / "
        f"{mel.std().item():.4f}"
    )

    with torch.no_grad():
        audio = generator(mel).squeeze().cpu().numpy()

    bad_count = int(np.isnan(audio).sum() + np.isinf(audio).sum())
    finite_audio = audio[np.isfinite(audio)]
    if finite_audio.size:
        raw_min = float(finite_audio.min())
        raw_max = float(finite_audio.max())
        raw_mean = float(finite_audio.mean())
        raw_std = float(finite_audio.std())
    else:
        raw_min = 0.0
        raw_max = 0.0
        raw_mean = 0.0
        raw_std = 0.0

    if bad_count:
        print(f"Warning: audio contains {bad_count} NaN/Inf values; replacing with 0 before saving.")
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

    audio = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio * MAX_WAV_VALUE).astype(np.int16)

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    write(output, h.sampling_rate, audio_int16)

    print(f"Saved WAV: {output}")
    print(f"Sample rate: {h.sampling_rate}")
    print(f"Samples: {audio_int16.shape[0]}")
    print(f"Duration (sec): {audio_int16.shape[0] / h.sampling_rate:.3f}")

    if stats_json:
        stats = {
            "mel_file": mel_file,
            "output": output,
            "checkpoint": checkpoint,
            "bad_audio_values": bad_count,
            "raw_audio_min": raw_min,
            "raw_audio_max": raw_max,
            "raw_audio_mean": raw_mean,
            "raw_audio_std": raw_std,
            "saved_audio_min": float(audio.min()) if audio.size else 0.0,
            "saved_audio_max": float(audio.max()) if audio.size else 0.0,
            "saved_audio_mean": float(audio.mean()) if audio.size else 0.0,
            "saved_audio_std": float(audio.std()) if audio.size else 0.0,
        }
        with open(stats_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)


# =========================================================
# Main
# =========================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mel_file", required=True, help="Input mel .pt file")
    parser.add_argument("--output", required=True, help="Output WAV file path")
    parser.add_argument(
        "--mel_key",
        default="mel_gt",
        choices=["mel_gt", "mel_pred"],
        help="Use mel_gt or mel_pred"
    )
    parser.add_argument("--checkpoint", default=CHECKPOINT, help="HiFi-GAN checkpoint path")
    parser.add_argument("--config", default=CONFIG, help="HiFi-GAN config.json path")
    parser.add_argument("--hifigan_dir", default=HIFIGAN_DIR, help="HiFi-GAN source directory")
    parser.add_argument("--stats_json", help="Optional path to write audio diagnostics JSON")

    args = parser.parse_args()

    mel_to_wav(
        mel_file=args.mel_file,
        output=args.output,
        mel_key=args.mel_key,
        checkpoint=args.checkpoint,
        config=args.config,
        hifigan_dir=args.hifigan_dir,
        stats_json=args.stats_json,
    )


if __name__ == "__main__":
    main()
