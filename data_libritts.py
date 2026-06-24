# data_libritts.py

import os
import json
from typing import List, Dict, Optional

import torch
import torch.nn.functional as F
import torchaudio
import librosa
import soundfile as sf
import numpy as np

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from config_tts import Config


# ============================================================
# Character-level tokenizer
# ============================================================

class CharTokenizer:
    def __init__(self):
        chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!'(),-.:;? ")

        self.char2idx = {
            "<pad>": 0,
            "<unk>": 1
        }

        for c in chars:
            if c not in self.char2idx:
                self.char2idx[c] = len(self.char2idx)

        self.idx2char = {i: c for c, i in self.char2idx.items()}

    def encode(self, text: str) -> List[int]:
        text = text.strip()
        ids = [self.char2idx.get(c, self.char2idx["<unk>"]) for c in text]

        if len(ids) == 0:
            ids = [self.char2idx["<unk>"]]

        return ids

    def decode(self, ids: List[int]) -> str:
        chars = []

        for i in ids:
            i = int(i)
            if i == 0:
                continue
            chars.append(self.idx2char.get(i, ""))

        return "".join(chars)


tokenizer = CharTokenizer()


def vocab_size() -> int:
    return len(tokenizer.char2idx)


# ============================================================
# LibriTTS metadata helpers
# ============================================================

def safe_split_name(split: str) -> str:
    return split.replace("/", "_").replace("\\", "_").replace(".", "root")


def find_text_for_wav(wav_path: str) -> Optional[str]:
    """
    LibriTTS usually has one of:
        xxx.normalized.txt
        xxx.original.txt
        xxx.txt
    """
    base = os.path.splitext(wav_path)[0]

    candidates = [
        base + ".normalized.txt",
        base + ".original.txt",
        base + ".txt",
    ]

    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()

            if len(text) > 0:
                return text

    return None


def load_wav(wav_path: str, target_sr: int) -> torch.Tensor:
    """
    Load wav using soundfile/librosa instead of torchaudio.load.
    This avoids TorchCodec / FFmpeg issues.
    """
    wav, sr = sf.read(wav_path)

    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    wav = wav.astype(np.float32)

    if sr != target_sr:
        wav = librosa.resample(
            wav,
            orig_sr=sr,
            target_sr=target_sr
        )

    waveform = torch.from_numpy(wav).float()
    waveform = waveform.clamp(-1.0, 1.0)

    return waveform


def make_duration_target(text_len: int, mel_len: int) -> torch.LongTensor:
    """
    Fallback duration target.

    This distributes mel frames over text tokens so that:
        sum(duration) == mel_len

    This is only for debugging.
    For final FastSpeech2 quality, replace with MFA phone durations.
    """
    if text_len <= 0:
        return torch.LongTensor([mel_len])

    base = mel_len // text_len
    rem = mel_len % text_len

    duration = torch.full(
        size=(text_len,),
        fill_value=base,
        dtype=torch.long
    )

    if rem > 0:
        duration[:rem] += 1

    duration = torch.clamp(duration, min=1)

    # Adjust exactly to mel_len
    diff = int(duration.sum().item()) - mel_len

    if diff > 0:
        for i in reversed(range(text_len)):
            if diff <= 0:
                break

            removable = min(diff, int(duration[i].item()) - 1)

            if removable > 0:
                duration[i] -= removable
                diff -= removable

    elif diff < 0:
        duration[-1] += abs(diff)

    return duration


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
    HiFi-GAN-style mel extraction.

    Input:
        y: [T] or [B, T]

    Output:
        mel: [B, 80, T_mel]
    """
    global _mel_basis, _hann_window

    if y.dim() == 1:
        y = y.unsqueeze(0)

    if y.dim() != 2:
        raise ValueError(f"Expected waveform [T] or [B, T], got {y.shape}")

    device = y.device
    key = f"{device}_{fmax}_{num_mels}_{n_fft}_{sampling_rate}"

    if key not in _mel_basis:
        mel = librosa.filters.mel(
            sr=sampling_rate,
            n_fft=n_fft,
            n_mels=num_mels,
            fmin=fmin,
            fmax=fmax
        )

        _mel_basis[key] = torch.from_numpy(mel).float().to(device)
        _hann_window[str(device)] = torch.hann_window(win_size).to(device)

    # HiFi-GAN uses reflect padding when center=False
    y = F.pad(
        y.unsqueeze(1),
        (
            int((n_fft - hop_size) / 2),
            int((n_fft - hop_size) / 2)
        ),
        mode="reflect"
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
        return_complex=True
    )

    spec = torch.sqrt(torch.abs(spec) ** 2 + 1e-9)

    mel = torch.matmul(_mel_basis[key], spec)
    mel = spectral_normalize_torch(mel)

    return mel


# ============================================================
# Preprocessing
# ============================================================

def preprocess_libritts(
    config: Config,
    split: str = "train-clean-100",
    max_utts=None,
    force_rebuild: bool = False
) -> Dict:
    """
    Discover LibriTTS wav files and matching transcripts.

    Expected structure:
        config.LIBRITTS_ROOT / split / speaker / chapter / *.wav
    """
    os.makedirs(config.PREPROCESSED_DIR, exist_ok=True)

    split_safe = safe_split_name(split)

    metadata_path = os.path.join(
        config.PREPROCESSED_DIR,
        f"metadata_{split_safe}_max{max_utts}.json"
    )

    if os.path.exists(metadata_path) and not force_rebuild:
        print(f"Loading cached metadata: {metadata_path}")
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)

    root_dir = os.path.join(config.LIBRITTS_ROOT, split)

    if not os.path.exists(root_dir):
        raise FileNotFoundError(
            f"LibriTTS split folder not found:\n{root_dir}\n\n"
            f"Check config.LIBRITTS_ROOT and config.SPLIT."
        )

    data_entries = []

    print(f"Scanning LibriTTS folder: {root_dir}")

    for speaker in sorted(os.listdir(root_dir)):
        speaker_dir = os.path.join(root_dir, speaker)

        if not os.path.isdir(speaker_dir):
            continue

        for chapter in sorted(os.listdir(speaker_dir)):
            chapter_dir = os.path.join(speaker_dir, chapter)

            if not os.path.isdir(chapter_dir):
                continue

            for file in sorted(os.listdir(chapter_dir)):
                if not file.endswith(".wav"):
                    continue

                wav_path = os.path.join(chapter_dir, file)
                text = find_text_for_wav(wav_path)

                if text is None:
                    print(f"Skipping because transcript missing: {wav_path}")
                    continue

                try:
                    speaker_id = int(speaker)
                except Exception:
                    speaker_id = 0

                utt_id = os.path.splitext(file)[0]

                data_entries.append({
                    "utt_id": utt_id,
                    "wav_path": wav_path,
                    "text": text,
                    "speaker_id": speaker_id
                })

                if max_utts is not None and len(data_entries) >= max_utts:
                    break

            if max_utts is not None and len(data_entries) >= max_utts:
                break

        if max_utts is not None and len(data_entries) >= max_utts:
            break

    metadata = {"data": data_entries}

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Saved metadata: {metadata_path}")
    print(f"Number of utterances: {len(data_entries)}")

    return metadata


# ============================================================
# Dataset
# ============================================================

class LibriTTSDataset(Dataset):
    def __init__(self, metadata: Dict, config: Optional[Config] = None):
        self.data = metadata["data"]
        self.config = config or Config()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        wav_path = item["wav_path"]
        text = item["text"]
        utt_id = item.get(
            "utt_id",
            os.path.splitext(os.path.basename(wav_path))[0]
        )

        waveform = load_wav(
            wav_path=wav_path,
            target_sr=self.config.sample_rate
        )

        # ----------------------------------------------------
        # HiFi-GAN-compatible mel
        # waveform: [T]
        # mel: [1, 80, T_mel]
        # then save/use as [T_mel, 80]
        # ----------------------------------------------------
        mel = hifigan_mel_spectrogram(
            y=waveform,
            n_fft=self.config.n_fft,
            num_mels=self.config.n_mels,
            sampling_rate=self.config.sample_rate,
            hop_size=self.config.hop_length,
            win_size=self.config.win_length,
            fmin=self.config.f_min,
            fmax=self.config.f_max,
            center=False
        )

        mel = mel.squeeze(0).transpose(0, 1).contiguous()  # [T_mel, 80]

        if mel.size(0) > self.config.max_mel_len:
            mel = mel[:self.config.max_mel_len]

        text_ids = torch.LongTensor(tokenizer.encode(text))

        if text_ids.numel() > self.config.max_text_len:
            text_ids = text_ids[:self.config.max_text_len]

        if text_ids.numel() == 0:
            text_ids = torch.LongTensor([tokenizer.char2idx["<unk>"]])

        duration = make_duration_target(
            text_len=text_ids.numel(),
            mel_len=mel.size(0)
        )

        return {
            "utt_id": utt_id,
            "text": text,
            "text_ids": text_ids,
            "duration": duration,
            "mel": mel.float(),
            "speaker_id": item.get("speaker_id", 0),
            "wav_path": wav_path
        }


# ============================================================
# Collate function
# ============================================================

def collate_fn(batch):
    text_ids = [b["text_ids"] for b in batch]
    durations = [b["duration"] for b in batch]
    mels = [b["mel"] for b in batch]

    utt_ids = [b["utt_id"] for b in batch]
    texts = [b["text"] for b in batch]
    wav_paths = [b["wav_path"] for b in batch]

    # ---------------- Text padding ----------------
    text_ids_padded = pad_sequence(
        text_ids,
        batch_first=True,
        padding_value=0
    )

    duration_padded = pad_sequence(
        durations,
        batch_first=True,
        padding_value=0
    )

    # True = valid token
    text_valid_mask = text_ids_padded != 0

    # True = padding token, for MultiheadAttention
    text_pad_mask = text_ids_padded == 0

    # ---------------- Mel padding ----------------
    mel_lens = [m.size(0) for m in mels]
    max_mel_len = max(mel_lens)
    n_mels = mels[0].size(1)

    mel_padded = torch.zeros(
        len(batch),
        max_mel_len,
        n_mels,
        dtype=torch.float32
    )

    mel_mask = torch.zeros(
        len(batch),
        max_mel_len,
        dtype=torch.bool
    )

    for i, mel in enumerate(mels):
        t = mel.size(0)
        mel_padded[i, :t, :] = mel
        mel_mask[i, :t] = True

    return {
        "utt_ids": utt_ids,
        "texts": texts,
        "wav_paths": wav_paths,

        "text_ids": text_ids_padded.long(),
        "duration": duration_padded.long(),

        # True = valid token
        "text_mask": text_valid_mask,

        # True = padding token
        "text_pad_mask": text_pad_mask,

        # [B, T_mel, 80]
        "mel": mel_padded.float(),

        # True = valid mel frame
        "mel_mask": mel_mask
    }