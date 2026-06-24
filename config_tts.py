"""
Configuration for FastSpeech2 FP32 teacher training on LibriTTS train-clean-100.
"""

import torch


class Config:
    # ---------------- Dataset ----------------
    # Recommended structure:
    # /tmp/LibriTTS_subset/train-clean-100/speaker/chapter/*.wav
    LIBRITTS_ROOT = "/data/disk0/Home/worke/miniconda3/envs/whisper/ternary/LibriTTS"
    SPLIT = "train-clean-100"

    PREPROCESSED_DIR = "/tmp/worke/preprocessed_libritts_clean"

    # Use None for all utterances, or small number for debugging
    MAX_UTTS = None

    NUM_WORKERS = 4

    # ---------------- Audio / Mel ----------------
    sample_rate = 22050
    n_fft = 1024
    hop_length = 256
    win_length = 1024
    n_mels = 80
    f_min = 0
    f_max = 8000

    # ---------------- Model ----------------
    vocab_size = 80
    d_model = 384
    n_heads = 4
    enc_layers = 6
    dec_layers = 6
    ffn_dim = 1536
    dropout = 0.1

    max_text_len = 300
    max_mel_len = 8192

    # ---------------- Training ----------------
    batch_size = 2
    teacher_epochs = 300
    learning_rate = 1e-4
    grad_clip_thresh = 1.0

    # Early stopping
    patience = 50

    # ---------------- Device ----------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
