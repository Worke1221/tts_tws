# model_fastspeech2.py
"""
A clean FastSpeech2-style acoustic model for low-bit TTS experiments.

This is intentionally compact and research-friendly:
- character/phoneme embedding
- Transformer encoder
- duration predictor
- length regulator
- Transformer decoder
- mel projection

It uses explicit Linear layers for Q/K/V/O and FFN, so they can be replaced
by TernaryLinear or BinaryLinear.
"""

import math
import copy
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from config_tts import Config


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("pe", self._build_pe(max_len), persistent=False)

    def _build_pe(self, max_len: int) -> torch.Tensor:
        pe = torch.zeros(max_len, self.d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, self.d_model, 2).float()
            * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)

        if seq_len > self.pe.size(1):
            self.pe = self._build_pe(seq_len + 512).to(x.device)

        return x + self.pe[:, :seq_len]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if key_padding_mask is not None:
            # key_padding_mask: True for valid positions.
            invalid = ~key_padding_mask
            scores = scores.masked_fill(invalid[:, None, None, :], float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class FFTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.ffn_linear1 = nn.Linear(d_model, ffn_dim)
        self.ffn_linear2 = nn.Linear(ffn_dim, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out = self.self_attn(x, key_padding_mask=mask)
        x = self.norm1(x + self.dropout1(attn_out))

        ff = self.ffn_linear2(self.dropout2(F.relu(self.ffn_linear1(x))))
        x = self.norm2(x + self.dropout2(ff))
        return x


class FFTStack(nn.Module):
    def __init__(self, layer: FFTBlock, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                return_hidden: bool = False, durations=None):
        hiddens = []
        for layer in self.layers:
            x = layer(x, mask)
            if return_hidden:
                hiddens.append(x)
        return (x, hiddens) if return_hidden else x


class DurationPredictor(nn.Module):
    def __init__(self, d_model: int, hidden: int = 256, dropout: float = 0.5):
        super().__init__()
        self.linear1 = nn.Linear(d_model, hidden)
        self.linear2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.dropout(F.relu(self.linear1(x)))
        y = self.norm1(y)
        y = self.dropout(F.relu(self.linear2(y)))
        y = self.norm2(y)
        y = self.out(y).squeeze(-1)
        if mask is not None:
            y = y * mask.float()
        return y



class VariancePredictor(nn.Module):
    def __init__(self, d_model: int, hidden: int = 256, dropout: float = 0.5):
        super().__init__()
        self.linear1 = nn.Linear(d_model, hidden)
        self.linear2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

    def forward(self, x, mask=None):
        y = self.dropout(F.relu(self.linear1(x)))
        y = self.norm1(y)
        y = self.dropout(F.relu(self.linear2(y)))
        y = self.norm2(y)
        y = self.out(y).squeeze(-1)
        if mask is not None:
            y = y * mask.float()
        return y

class LengthRegulator(nn.Module):
    def forward(self, x: torch.Tensor, log_duration: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
        # Convert log(duration + 1) to integer duration.
        duration = torch.clamp(torch.round(torch.exp(log_duration) - 1.0), min=1, max=80).long()

        outputs = []
        bsz, _, dim = x.shape

        for b in range(bsz):
            expanded = torch.repeat_interleave(x[b], duration[b], dim=0)
            if max_len is not None:
                if expanded.size(0) < max_len:
                    pad = x.new_zeros(max_len - expanded.size(0), dim)
                    expanded = torch.cat([expanded, pad], dim=0)
                else:
                    expanded = expanded[:max_len]
            outputs.append(expanded)

        if max_len is None:
            max_out = max(o.size(0) for o in outputs)
            padded = []
            for o in outputs:
                if o.size(0) < max_out:
                    o = torch.cat([o, x.new_zeros(max_out - o.size(0), dim)], dim=0)
                padded.append(o)
            outputs = padded

        return torch.stack(outputs, dim=0)




class PostNet(nn.Module):
    def __init__(self, n_mels):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(n_mels, 512, kernel_size=5, padding=2),
                nn.BatchNorm1d(512),
                nn.Tanh(),
                nn.Dropout(0.5),
            ),
            nn.Sequential(
                nn.Conv1d(512, 512, kernel_size=5, padding=2),
                nn.BatchNorm1d(512),
                nn.Tanh(),
                nn.Dropout(0.5),
            ),
            nn.Sequential(
                nn.Conv1d(512, 512, kernel_size=5, padding=2),
                nn.BatchNorm1d(512),
                nn.Tanh(),
                nn.Dropout(0.5),
            ),
            nn.Sequential(
                nn.Conv1d(512, 512, kernel_size=5, padding=2),
                nn.BatchNorm1d(512),
                nn.Tanh(),
                nn.Dropout(0.5),
            ),
            nn.Sequential(
                nn.Conv1d(512, n_mels, kernel_size=5, padding=2),
                nn.BatchNorm1d(n_mels),
                nn.Dropout(0.5),
            ),
        ])

    def forward(self, x):
        x = x.transpose(1, 2)
        for conv in self.convs:
            x = conv(x)
        return x.transpose(1, 2)

class FastSpeech2Acoustic(nn.Module):
    def __init__(self, config: Config, vocab_size: Optional[int] = None):
        super().__init__()
        self.config = config
        self.n_mels = config.n_mels
        vocab_size = vocab_size or config.vocab_size

        self.phoneme_emb = nn.Embedding(vocab_size, config.d_model, padding_idx=0)
        self.pos_enc = PositionalEncoding(config.d_model, max_len=max(config.max_text_len, config.max_mel_len) + 10)

        enc_layer = FFTBlock(config.d_model, config.n_heads, config.ffn_dim, config.dropout)
        dec_layer = FFTBlock(config.d_model, config.n_heads, config.ffn_dim, config.dropout)

        self.encoder = FFTStack(enc_layer, config.enc_layers)
        self.duration_predictor = DurationPredictor(config.d_model, hidden=256, dropout=0.5)
        self.pitch_predictor = VariancePredictor(config.d_model, hidden=256, dropout=0.5)
        self.energy_predictor = VariancePredictor(config.d_model, hidden=256, dropout=0.5)

        self.pitch_embed = nn.Linear(1, config.d_model)
        self.energy_embed = nn.Linear(1, config.d_model)
        self.length_regulator = LengthRegulator()
        self.decoder = FFTStack(dec_layer, config.dec_layers)
        self.mel_linear = nn.Linear(config.d_model, config.n_mels)
        self.postnet = PostNet(config.n_mels)

    def forward(self, text_ids: torch.Tensor, duration_target: Optional[torch.Tensor] = None,
                mel_max_len: Optional[int] = None, text_mask: Optional[torch.Tensor] = None,
                return_hidden: bool = False,
                pitch_target: Optional[torch.Tensor] = None,
                energy_target: Optional[torch.Tensor] = None):
        if text_mask is None:
            text_mask = text_ids != 0

        x = self.phoneme_emb(text_ids)
        x = self.pos_enc(x)

        if return_hidden:
            enc_out, enc_hiddens = self.encoder(x, text_mask, return_hidden=True)
        else:
            enc_out = self.encoder(x, text_mask, return_hidden=False)
            enc_hiddens = None

        log_duration_pred = self.duration_predictor(enc_out, text_mask)
        pitch_pred = self.pitch_predictor(enc_out, text_mask)
        energy_pred = self.energy_predictor(enc_out, text_mask)

        # Use ground-truth pitch/energy when provided; otherwise use predictions.
        # This is useful for teacher-forced export/debugging.
        pitch_used = pitch_target if pitch_target is not None else pitch_pred
        energy_used = energy_target if energy_target is not None else energy_pred

        # If pitch/energy are frame-level [B, T_mel], compress to token-level [B, T_text]
        # because conditioning here is applied before length regulation.
        if pitch_used.dim() == 2 and pitch_used.size(1) != enc_out.size(1):
            pitch_used = torch.zeros_like(pitch_pred)
        if energy_used.dim() == 2 and energy_used.size(1) != enc_out.size(1):
            energy_used = torch.zeros_like(energy_pred)

        # DEBUG: pitch/energy conditioning disabled.
        # Reason: dataset pitch/energy are frame-level [B, T_mel],
        # but enc_out is token-level [B, T_text].
        # enc_out = enc_out + self.pitch_embed(pitch_used.unsqueeze(-1))
        # enc_out = enc_out + self.energy_embed(energy_used.unsqueeze(-1))

        duration_for_lr = duration_target if duration_target is not None else log_duration_pred

        dec_in = self.length_regulator(enc_out, duration_for_lr, max_len=mel_max_len)
        dec_in = self.pos_enc(dec_in)

        # Mel mask is handled by loss, so decoder mask is omitted here.
        if return_hidden:
            dec_out, dec_hiddens = self.decoder(dec_in, None, return_hidden=True)
        else:
            dec_out = self.decoder(dec_in, None, return_hidden=False)
            dec_hiddens = None

        mel_before = self.mel_linear(dec_out)
        mel_after = mel_before + self.postnet(mel_before)

        if return_hidden:
            return {
                "mel": mel,
                "log_duration": log_duration_pred,
                "pitch": pitch_pred,
                "energy": energy_pred,
                "encoder_hidden": enc_hiddens,
                "decoder_hidden": dec_hiddens,
            }

        return mel_before, mel_after, log_duration_pred, pitch_pred, energy_pred
