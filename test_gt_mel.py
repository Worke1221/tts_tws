import torch
import torchaudio
import soundfile as sf
import librosa
import numpy as np
import os

from config_tts import Config

config = Config()

wav_path = "/tmp/LibriTTS_subset/train-clean-100/1926/143879/1926_143879_000005_000000.wav"
out_path = "debug_gt_logmel.pt"

def load_wav(wav_path, target_sr):
    wav, sr = sf.read(wav_path)

    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    wav = wav.astype(np.float32)

    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)

    wav = torch.from_numpy(wav).float()
    wav = wav.clamp(-1.0, 1.0)
    return wav

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=config.sample_rate,
    n_fft=config.n_fft,
    win_length=config.win_length,
    hop_length=config.hop_length,
    f_min=config.f_min,
    f_max=config.f_max,
    n_mels=config.n_mels,
    power=2.0,
    normalized=False
)

wav = load_wav(wav_path, config.sample_rate)

mel = mel_transform(wav)
mel = torch.clamp(mel, min=1e-5)
mel = torch.log(mel)
mel = mel.transpose(0, 1).contiguous()  # [T, 80]

print("mel shape:", mel.shape)
print("mel min/max/mean/std:", mel.min().item(), mel.max().item(), mel.mean().item(), mel.std().item())

torch.save({
    "mel_gt": mel,
    "utt_id": "debug",
    "text": "debug"
}, out_path)

print("saved:", out_path)