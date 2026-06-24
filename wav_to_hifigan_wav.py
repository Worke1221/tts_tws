import os
import sys
import json
import argparse
import torch
import torchaudio
import numpy as np
from scipy.io.wavfile import read, write

ROOT = "/tmp/worke/tts"
HIFIGAN_DIR = os.path.join(ROOT, "hifi_gan")
CHECKPOINT = os.path.join(ROOT, "checkpoints", "generator_universal.pth.tar")
CONFIG = os.path.join(ROOT, "checkpoints", "config.json")

sys.path.insert(0, HIFIGAN_DIR)

from env import AttrDict
from models import Generator
from utils import load_checkpoint
from meldataset import mel_spectrogram, MAX_WAV_VALUE


def load_generator(device):
    with open(CONFIG, "r") as f:
        h = AttrDict(json.load(f))

    generator = Generator(h).to(device)
    state_dict_g = load_checkpoint(CHECKPOINT, device)
    generator.load_state_dict(state_dict_g["generator"])
    generator.eval()
    generator.remove_weight_norm()

    return generator, h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    generator, h = load_generator(device)

    sr, wav = read(args.wav)
    print("Input wav sr:", sr)
    print("HiFi-GAN expected sr:", h.sampling_rate)

    wav = wav.astype(np.float32)

    # HiFi-GAN official normalization
    wav = wav / MAX_WAV_VALUE
wav = torch.FloatTensor(wav).unsqueeze(0)

if sr != h.sampling_rate:
    wav = torchaudio.functional.resample(wav, sr, h.sampling_rate)
    print(f"Resampled wav: {sr} -> {h.sampling_rate}")

wav = wav.to(device)

    with torch.no_grad():
        mel = mel_spectrogram(
            wav,
            h.n_fft,
            h.num_mels,
            h.sampling_rate,
            h.hop_size,
            h.win_size,
            h.fmin,
            h.fmax,
        )

        print("mel shape:", mel.shape)
        print("mel min/max/mean:", mel.min().item(), mel.max().item(), mel.mean().item())

        y = generator(mel).squeeze().cpu().numpy()

    y = np.clip(y, -1.0, 1.0)
    y = (y * MAX_WAV_VALUE).astype(np.int16)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    write(args.output, h.sampling_rate, y)

    print("Saved:", args.output)
    print("samples:", len(y))
    print("duration:", len(y) / h.sampling_rate)


if __name__ == "__main__":
    main()