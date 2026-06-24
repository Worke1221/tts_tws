# fastspeech2_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=8192):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)

        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        seq_len = x.size(1)

        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds positional encoding size {self.pe.size(1)}"
            )

        return x + self.pe[:, :seq_len, :]


class FFTBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model)
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        """
        x: [B, T, D]
        key_padding_mask: [B, T], True for padded positions
        """
        attn_out, _ = self.attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )

        x = x + self.dropout(attn_out)
        x = self.norm1(x)

        ffn_out = self.ffn(x)
        x = x + self.dropout(ffn_out)
        x = self.norm2(x)

        return x


class DurationPredictor(nn.Module):
    def __init__(self, d_model, kernel_size=3, dropout=0.1):
        super().__init__()

        self.conv1 = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=kernel_size // 2
        )

        self.conv2 = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=kernel_size // 2
        )

        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(d_model, 1)

    def forward(self, x, valid_mask=None):
        """
        x: [B, T, D]
        valid_mask: [B, T], True for real tokens
        """
        x = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        x = self.layer_norm1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = self.layer_norm2(x)
        x = F.relu(x)
        x = self.dropout(x)

        out = self.linear(x).squeeze(-1)

        if valid_mask is not None:
            out = out.masked_fill(~valid_mask, 0.0)

        return out


class FastSpeech2Acoustic(nn.Module):
    def __init__(self, config, vocab_size=None):
        super().__init__()

        self.d_model = config.d_model
        self.n_mels = config.n_mels
        self.max_mel_len = config.max_mel_len

        self.phoneme_emb = nn.Embedding(
            vocab_size or config.vocab_size,
            config.d_model,
            padding_idx=0
        )

        self.pos_enc_text = PositionalEncoding(
            config.d_model,
            max_len=config.max_text_len + 10
        )

        self.pos_enc_mel = PositionalEncoding(
            config.d_model,
            max_len=config.max_mel_len + 10
        )

        self.encoder_layers = nn.ModuleList([
            FFTBlock(
                config.d_model,
                config.n_heads,
                config.ffn_dim,
                config.dropout
            )
            for _ in range(config.enc_layers)
        ])

        self.decoder_layers = nn.ModuleList([
            FFTBlock(
                config.d_model,
                config.n_heads,
                config.ffn_dim,
                config.dropout
            )
            for _ in range(config.dec_layers)
        ])

        self.duration_predictor = DurationPredictor(
            config.d_model,
            dropout=config.dropout
        )

        # Present for future FS2 extension
        self.pitch_proj = nn.Linear(config.d_model, 1)
        self.energy_proj = nn.Linear(config.d_model, 1)

        self.mel_proj = nn.Linear(config.d_model, config.n_mels)

    def encode(self, text_ids, text_pad_mask=None):
        x = self.phoneme_emb(text_ids)
        x = self.pos_enc_text(x)

        for layer in self.encoder_layers:
            x = layer(x, key_padding_mask=text_pad_mask)

        return x

    def length_regulator(self, enc_out, duration, mel_max_len=None):
        """
        enc_out: [B, T_text, D]
        duration: [B, T_text]
        return: [B, T_mel, D]
        """
        expanded = []

        B = enc_out.size(0)

        for b in range(B):
            dur = duration[b].long().clamp(min=0)
            repeated = torch.repeat_interleave(enc_out[b], dur, dim=0)

            # safety if duration sum is zero
            if repeated.size(0) == 0:
                repeated = enc_out[b, :1, :]

            expanded.append(repeated)

        dec_in = nn.utils.rnn.pad_sequence(expanded, batch_first=True)

        if mel_max_len is not None:
            current_len = dec_in.size(1)

            if current_len > mel_max_len:
                dec_in = dec_in[:, :mel_max_len, :]
            elif current_len < mel_max_len:
                pad_len = mel_max_len - current_len
                dec_in = F.pad(dec_in, (0, 0, 0, pad_len))

        return dec_in

    def decode(self, dec_in, mel_pad_mask=None):
        x = self.pos_enc_mel(dec_in)

        for layer in self.decoder_layers:
            x = layer(x, key_padding_mask=mel_pad_mask)

        mel_out = self.mel_proj(x)
        return mel_out

    def forward(
        self,
        text_ids,
        duration=None,
        mel_max_len=None,
        text_mask=None,
        text_pad_mask=None
    ):
        """
        text_ids: [B, T_text]
        duration: [B, T_text]
        text_mask: True for valid text tokens
        text_pad_mask: True for padded tokens
        """
        if text_pad_mask is None:
            text_pad_mask = text_ids == 0

        if text_mask is None:
            text_mask = text_ids != 0

        enc_out = self.encode(text_ids, text_pad_mask=text_pad_mask)

        dur_pred = self.duration_predictor(enc_out, valid_mask=text_mask)

        if duration is not None:
            dec_in = self.length_regulator(
                enc_out,
                duration,
                mel_max_len=mel_max_len
            )
        else:
            # inference mode using predicted durations
            pred_duration = torch.clamp(torch.round(torch.exp(dur_pred) - 1), min=1).long()
            dec_in = self.length_regulator(
                enc_out,
                pred_duration,
                mel_max_len=mel_max_len
            )

        mel_pad_mask = None
        if mel_max_len is not None:
            mel_pad_mask = torch.zeros(
                dec_in.size(0),
                dec_in.size(1),
                dtype=torch.bool,
                device=dec_in.device
            )

        mel_pred = self.decode(dec_in, mel_pad_mask=mel_pad_mask)

        return mel_pred, dur_pred