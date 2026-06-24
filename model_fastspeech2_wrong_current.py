import math
import copy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config_tts import Config


# =========================
# Positional Encoding
# =========================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("pe", self._build_pe(max_len), persistent=False)

    def _build_pe(self, max_len: int) -> torch.Tensor:
        pe = torch.zeros(max_len, self.d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model))

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def forward(self, x):
        seq_len = x.size(1)

        if seq_len > self.pe.size(1):
            self.pe = self._build_pe(seq_len + 512).to(x.device)

        return x + self.pe[:, :seq_len]


# =========================
# Multi-head Attention
# =========================
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, D)

        return self.out_proj(out)


# =========================
# FFT Block
# =========================
class FFTBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout):
        super().__init__()

        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.ff1 = nn.Linear(d_model, ffn_dim)
        self.ff2 = nn.Linear(ffn_dim, d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.dropout(self.attn(x, mask)))
        x = self.norm2(x + self.dropout(self.ff2(F.relu(self.ff1(x)))))
        return x


class FFTStack(nn.Module):
    def __init__(self, layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return x


# =========================
# Duration Predictor
# =========================
class DurationPredictor(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.l1 = nn.Linear(d_model, 256)
        self.l2 = nn.Linear(256, 256)
        self.out = nn.Linear(256, 1)

    def forward(self, x, mask=None):
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        x = self.out(x).squeeze(-1)

        if mask is not None:
            x = x * mask.float()

        return x


# =========================
# Length Regulator
# =========================
class LengthRegulator(nn.Module):
    def forward(self, x, duration):
        outputs = []

        for b in range(x.size(0)):
            expanded = torch.repeat_interleave(x[b], duration[b], dim=0)
            outputs.append(expanded)

        max_len = max(o.size(0) for o in outputs)

        padded = []
        for o in outputs:
            if o.size(0) < max_len:
                pad = x.new_zeros(max_len - o.size(0), x.size(2))
                o = torch.cat([o, pad], dim=0)
            padded.append(o)

        return torch.stack(padded)


# =========================
# FastSpeech2
# =========================
class FastSpeech2Acoustic(nn.Module):
    def __init__(self, config: Config, vocab_size=None):
        super().__init__()

        vocab_size = vocab_size or config.vocab_size

        self.emb = nn.Embedding(vocab_size, config.d_model, padding_idx=0)
        self.pos = PositionalEncoding(config.d_model)

        enc = FFTBlock(config.d_model, config.n_heads, config.ffn_dim, config.dropout)
        dec = FFTBlock(config.d_model, config.n_heads, config.ffn_dim, config.dropout)

        self.encoder = FFTStack(enc, config.enc_layers)
        self.decoder = FFTStack(dec, config.dec_layers)

        self.duration = DurationPredictor(config.d_model)
        self.lr = LengthRegulator()

        self.mel = nn.Linear(config.d_model, config.n_mels)

    # =========================
    # TRAINING
    # =========================
    def forward(self, text_ids, duration_target=None, text_mask=None):
        if text_mask is None:
            text_mask = text_ids != 0

        x = self.pos(self.emb(text_ids))
        enc = self.encoder(x, text_mask)

        log_dur = self.duration(enc, text_mask)

        dur = duration_target if duration_target is not None else log_dur
        dur = torch.clamp(torch.round(torch.exp(dur) - 1), min=1).long()

        dec_in = self.lr(enc, dur)
        dec_in = self.pos(dec_in)

        dec = self.decoder(dec_in)
        mel = self.mel(dec)

        return mel, log_dur

    # =========================
    # INFERENCE (FIXED)
    # =========================
    def inference(self, text_ids, text_mask=None, alpha=1.0):
        if text_mask is None:
            text_mask = text_ids != 0

        x = self.pos(self.emb(text_ids))
        enc = self.encoder(x, text_mask)

        log_dur = self.duration(enc, text_mask)

        dur = torch.exp(log_dur) - 1
        dur = dur * alpha
        dur = torch.clamp(torch.round(dur), min=1, max=80).long()

        dec_in = self.lr(enc, dur)
        dec_in = self.pos(dec_in)

        dec = self.decoder(dec_in)
        mel = self.mel(dec)

        return mel, log_dur