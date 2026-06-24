# data_libritts_mfa.py

import json
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
import librosa
import soundfile as sf
import numpy as np
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from config_tts import Config


# ============================================================
# Paths
# ============================================================

MFA_METADATA = "/tmp/worke/preprocessed_libritts_clean/metadata_mfa_train_clean_100.json"
PHONE_VOCAB = "/tmp/worke/preprocessed_libritts_clean/phone_vocab_mfa.json"


# ============================================================
# Phone vocab
# ============================================================

def load_phone_vocab(path=PHONE_VOCAB):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def vocab_size():
    vocab = load_phone_vocab()
    return len(vocab)


# ============================================================
# Audio loading
# ============================================================

def load_wav(wav_path: str, target_sr: int) -> torch.Tensor:
    wav, sr = sf.read(wav_path)

    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    wav = wav.astype(np.float32)

    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)

    waveform = torch.from_numpy(wav).float()
    waveform = waveform.clamp(-1.0, 1.0)

    return waveform


# ============================================================
# HiFi-GAN-style mel extraction
# ============================================================

_mel_basis = {}
_hann_window = {}


def dynamic_range_compression_torch(x, C=1.0, clip_val=1e-5):
    return torch.log(torch.clamp(x, min=clip_val) * C)


def spectral_normalize_torch(magnitudes):
    return dynamic_range_compression_torch(magnitudes)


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
) -> torch.Tensor:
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
    mel = spectral_normalize_torch(mel)

    return mel


# ============================================================
# Duration correction
# ============================================================

def fix_duration_to_mel_len(duration: torch.LongTensor, mel_len: int) -> torch.LongTensor:
    """
    MFA phone durations may not include leading/trailing silence.
    FastSpeech2 needs sum(duration) == mel_len.

    This function adjusts duration by adding/removing frames at the end.
    """
    duration = duration.clone().long()
    duration = torch.clamp(duration, min=1)

    diff = int(duration.sum().item()) - int(mel_len)

    if diff == 0:
        return duration

    if diff < 0:
        # Need more frames: add to final phone
        duration[-1] += abs(diff)
        return duration

    # Need fewer frames: remove from phones with duration > 1
    remaining = diff
    for i in reversed(range(duration.numel())):
        if remaining <= 0:
            break
        removable = min(remaining, int(duration[i].item()) - 1)
        if removable > 0:
            duration[i] -= removable
            remaining -= removable

    # If still remaining, trim mel later is safer, but normally this should not happen.
    return duration


# ============================================================
# Dataset
# ============================================================

class LibriTTSMFADataset(Dataset):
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

        waveform = load_wav(wav_path, self.config.sample_rate)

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

        # Match phone and duration lengths
        n = min(phone_ids.numel(), durations.numel())
        phone_ids = phone_ids[:n]
        durations = durations[:n]

        if phone_ids.numel() == 0:
            phone_ids = torch.LongTensor([1])
            durations = torch.LongTensor([mel.size(0)])

        durations = fix_duration_to_mel_len(durations, mel.size(0))

        return {
            "utt_id": item["utt_id"],
            "text": item.get("text", ""),
            "phones": phones,
            "text_ids": phone_ids,
            "duration": durations,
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
    mels = [b["mel"] for b in batch]

    utt_ids = [b["utt_id"] for b in batch]
    texts = [b["text"] for b in batch]
    wav_paths = [b["wav_path"] for b in batch]
    phones = [b["phones"] for b in batch]

    text_ids_padded = pad_sequence(text_ids, batch_first=True, padding_value=0)
    duration_padded = pad_sequence(durations, batch_first=True, padding_value=0)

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

        "text_mask": text_valid_mask,
        "text_pad_mask": text_pad_mask,

        "mel": mel_padded.float(),
        "mel_mask": mel_mask,
    }
