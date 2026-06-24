# data_libritts_mfa_pitch_energy.py

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import librosa
import soundfile as sf
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from config_tts import Config


MFA_METADATA = "/tmp/worke/preprocessed_libritts_clean/metadata_mfa_sil_train_clean_100.json"
PHONE_VOCAB = "/tmp/worke/preprocessed_libritts_clean/phone_vocab_mfa_sil.json"
PE_STATS = "/tmp/worke/preprocessed_libritts_clean/pitch_energy_stats.pt"


# ============================================================
# Phone vocab
# ============================================================

def load_phone_vocab(path=PHONE_VOCAB):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def vocab_size():
    return len(load_phone_vocab())


# ============================================================
# Audio loading
# ============================================================

def load_wav(wav_path: str, target_sr: int):
    wav, sr = sf.read(wav_path)

    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    wav = wav.astype(np.float32)

    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)

    wav = np.clip(wav, -1.0, 1.0)
    return torch.from_numpy(wav).float(), wav


# ============================================================
# HiFi-GAN-style mel extraction
# ============================================================

_mel_basis = {}
_hann_window = {}


def dynamic_range_compression_torch(x, C=1.0, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def hifigan_mel_spectrogram(
    y: torch.Tensor,
    n_fft: int,
    num_mels: int,
    sampling_rate: int,
    hop_size: int,
    win_size: int,
    fmin: int,
    fmax: int,
    center: bool = False,
):
    """
    Input:
        y: [T] or [B, T]

    Output:
        mel: [B, 80, T_mel]
    """
    global _mel_basis, _hann_window

    if y.dim() == 1:
        y = y.unsqueeze(0)

    device = y.device
    key = f"{device}_{fmax}_{num_mels}_{n_fft}_{sampling_rate}"

    if key not in _mel_basis:
        mel = librosa.filters.mel(
            sr=sampling_rate,
            n_fft=n_fft,
            n_mels=num_mels,
            fmin=fmin,
            fmax=fmax,
        )
        _mel_basis[key] = torch.from_numpy(mel).float().to(device)
        _hann_window[str(device)] = torch.hann_window(win_size).to(device)

    y = F.pad(
        y.unsqueeze(1),
        (
            int((n_fft - hop_size) / 2),
            int((n_fft - hop_size) / 2),
        ),
        mode="reflect",
    )

    y = y.squeeze(1)

    spec = torch.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=_hann_window[str(device)],
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )

    spec = torch.sqrt(torch.abs(spec) ** 2 + 1e-9)
    mel = torch.matmul(_mel_basis[key], spec)
    mel = dynamic_range_compression_torch(mel)

    return mel


# ============================================================
# Pitch / energy extraction
# ============================================================

def fix_1d_length(x: np.ndarray, target_len: int):
    x = np.asarray(x, dtype=np.float32)

    if len(x) == target_len:
        return x

    if len(x) > target_len:
        return x[:target_len]

    pad = np.zeros(target_len - len(x), dtype=np.float32)
    return np.concatenate([x, pad], axis=0)


def extract_frame_pitch_energy(
    wav_np: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    mel_len: int,
):
    """
    Returns:
        pitch_frame: [T_mel], log-f0
        energy_frame: [T_mel], log-energy

    Pitch uses librosa.yin.
    Energy uses STFT magnitude RMS.
    """
    # Pitch / F0
    try:
        f0 = librosa.yin(
            wav_np,
            fmin=50,
            fmax=500,
            sr=sr,
            frame_length=win_length,
            hop_length=hop_length,
            center=False,
        )
        f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
        f0 = np.maximum(f0, 0.0)
    except Exception:
        f0 = np.zeros(mel_len, dtype=np.float32)

    f0 = fix_1d_length(f0, mel_len)
    pitch = np.log1p(f0).astype(np.float32)

    # Energy
    try:
        stft = librosa.stft(
            wav_np,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            center=False,
        )
        mag = np.abs(stft)
        energy = np.sqrt(np.mean(mag ** 2, axis=0))
    except Exception:
        energy = np.zeros(mel_len, dtype=np.float32)

    energy = fix_1d_length(energy, mel_len)
    energy = np.log1p(energy).astype(np.float32)

    return pitch, energy


def fix_duration_to_mel_len(duration: torch.LongTensor, mel_len: int):
    """
    Make sure sum(duration) == mel_len.
    """
    duration = duration.clone().long()
    duration = torch.clamp(duration, min=1)

    diff = int(duration.sum().item()) - int(mel_len)

    if diff == 0:
        return duration

    if diff < 0:
        duration[-1] += abs(diff)
        return duration

    remaining = diff
    for i in reversed(range(duration.numel())):
        if remaining <= 0:
            break
        removable = min(remaining, int(duration[i].item()) - 1)
        if removable > 0:
            duration[i] -= removable
            remaining -= removable

    return duration


def frame_to_phone_average(frame_values: np.ndarray, durations: torch.LongTensor):
    """
    Converts frame-level pitch/energy to phone-level by averaging over MFA duration spans.

    frame_values: [T_mel]
    durations: [T_phone], sum == T_mel

    return: [T_phone]
    """
    values = []
    start = 0

    for d in durations.tolist():
        end = start + int(d)
        segment = frame_values[start:end]

        if len(segment) == 0:
            values.append(0.0)
        else:
            nonzero = segment[segment > 0]
            if len(nonzero) > 0:
                values.append(float(nonzero.mean()))
            else:
                values.append(float(segment.mean()))

        start = end

    return torch.tensor(values, dtype=torch.float32)


# ============================================================
# Dataset
# ============================================================

class LibriTTSMFAPitchEnergyDataset(Dataset):
    def __init__(
        self,
        metadata_path: str = MFA_METADATA,
        vocab_path: str = PHONE_VOCAB,
        config: Optional[Config] = None,
        max_utts=None,
    ):
        self.config = config or Config()

        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        data = meta["data"]
        if max_utts is not None:
            data = data[:max_utts]

        self.data = data
        self.phone2idx = load_phone_vocab(vocab_path)

        self.pe_stats = None
        stats_path = Path(PE_STATS)
        if stats_path.exists():
            self.pe_stats = torch.load(str(stats_path), map_location="cpu", weights_only=False)
            print("Loaded pitch/energy stats:", self.pe_stats)

        print(f"Loaded MFA metadata: {metadata_path}")
        print(f"Dataset size: {len(self.data)}")
        print(f"Phone vocab size: {len(self.phone2idx)}")

    def __len__(self):
        return len(self.data)

    def phones_to_ids(self, phones):
        unk = self.phone2idx.get("<unk>", 1)
        return torch.LongTensor([self.phone2idx.get(p, unk) for p in phones])

    def __getitem__(self, idx):
        item = self.data[idx]

        wav_path = item["wav_path"]
        phones = item["phones"]
        durations = torch.LongTensor(item["durations"])

        waveform, wav_np = load_wav(wav_path, self.config.sample_rate)

        mel = hifigan_mel_spectrogram(
            y=waveform,
            n_fft=self.config.n_fft,
            num_mels=self.config.n_mels,
            sampling_rate=self.config.sample_rate,
            hop_size=self.config.hop_length,
            win_size=self.config.win_length,
            fmin=self.config.f_min,
            fmax=self.config.f_max,
            center=False,
        )

        mel = mel.squeeze(0).transpose(0, 1).contiguous()  # [T_mel, 80]

        if mel.size(0) > self.config.max_mel_len:
            mel = mel[: self.config.max_mel_len]

        phone_ids = self.phones_to_ids(phones)

        n = min(phone_ids.numel(), durations.numel())
        phone_ids = phone_ids[:n]
        durations = durations[:n]
        phones = phones[:n]

        if phone_ids.numel() == 0:
            phone_ids = torch.LongTensor([1])
            durations = torch.LongTensor([mel.size(0)])
            phones = ["<unk>"]

        durations = fix_duration_to_mel_len(durations, mel.size(0))

        pitch_frame, energy_frame = extract_frame_pitch_energy(
            wav_np=wav_np,
            sr=self.config.sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            mel_len=mel.size(0),
        )

        pitch_phone = frame_to_phone_average(pitch_frame, durations)
        energy_phone = frame_to_phone_average(energy_frame, durations)

        if self.pe_stats is not None:
            pitch_phone = (pitch_phone - self.pe_stats["pitch_mean"]) / self.pe_stats["pitch_std"]
            energy_phone = (energy_phone - self.pe_stats["energy_mean"]) / self.pe_stats["energy_std"]

        return {
            "utt_id": item["utt_id"],
            "text": item.get("text", ""),
            "phones": phones,
            "text_ids": phone_ids,
            "duration": durations,
            "pitch": pitch_phone,
            "energy": energy_phone,
            "mel": mel.float(),
            "speaker_id": item.get("speaker_id", "0"),
            "wav_path": wav_path,
        }


# ============================================================
# Collate
# ============================================================

def collate_fn(batch):
    text_ids = [b["text_ids"] for b in batch]
    durations = [b["duration"] for b in batch]
    pitch = [b["pitch"] for b in batch]
    energy = [b["energy"] for b in batch]
    mels = [b["mel"] for b in batch]

    utt_ids = [b["utt_id"] for b in batch]
    texts = [b["text"] for b in batch]
    wav_paths = [b["wav_path"] for b in batch]
    phones = [b["phones"] for b in batch]

    text_ids_padded = pad_sequence(text_ids, batch_first=True, padding_value=0)
    duration_padded = pad_sequence(durations, batch_first=True, padding_value=0)
    pitch_padded = pad_sequence(pitch, batch_first=True, padding_value=0.0)
    energy_padded = pad_sequence(energy, batch_first=True, padding_value=0.0)

    text_valid_mask = text_ids_padded != 0
    text_pad_mask = text_ids_padded == 0

    mel_lens = [m.size(0) for m in mels]
    max_mel_len = max(mel_lens)
    n_mels = mels[0].size(1)

    mel_padded = torch.zeros(len(batch), max_mel_len, n_mels, dtype=torch.float32)
    mel_mask = torch.zeros(len(batch), max_mel_len, dtype=torch.bool)

    for i, mel in enumerate(mels):
        t = mel.size(0)
        mel_padded[i, :t, :] = mel
        mel_mask[i, :t] = True

    return {
        "utt_ids": utt_ids,
        "texts": texts,
        "phones": phones,
        "wav_paths": wav_paths,

        "text_ids": text_ids_padded.long(),
        "duration": duration_padded.long(),
        "pitch": pitch_padded.float(),
        "energy": energy_padded.float(),

        "text_mask": text_valid_mask,
        "text_pad_mask": text_pad_mask,

        "mel": mel_padded.float(),
        "mel_mask": mel_mask,
    }
