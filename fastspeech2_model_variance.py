# fastspeech2_model_variance.py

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

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds PE size {self.pe.size(1)}"
            )
        return x + self.pe[:, :seq_len, :]


class FFTBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        attn_out, _ = self.attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ffn(x)))

        return x


class VariancePredictor(nn.Module):
    def __init__(self, d_model, kernel_size=3, dropout=0.1):
        super().__init__()

        self.conv1 = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=kernel_size // 2,
        )
        self.conv2 = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=kernel_size // 2,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(d_model, 1)

    def forward(self, x, valid_mask=None):
        x = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        x = F.relu(self.norm1(x))
        x = self.dropout(x)

        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = F.relu(self.norm2(x))
        x = self.dropout(x)

        out = self.linear(x).squeeze(-1)

        if valid_mask is not None:
            out = out.masked_fill(~valid_mask, 0.0)

        return out


class FastSpeech2Variance(nn.Module):
    def __init__(self, config, vocab_size=None):
        super().__init__()

        self.d_model = config.d_model
        self.n_mels = config.n_mels

        self.phoneme_emb = nn.Embedding(
            vocab_size or config.vocab_size,
            config.d_model,
            padding_idx=0,
        )

        self.pos_enc_text = PositionalEncoding(
            config.d_model,
            max_len=config.max_text_len + 100,
        )

        self.pos_enc_mel = PositionalEncoding(
            config.d_model,
            max_len=config.max_mel_len + 100,
        )

        self.encoder_layers = nn.ModuleList(
            [
                FFTBlock(
                    config.d_model,
                    config.n_heads,
                    config.ffn_dim,
                    config.dropout,
                )
                for _ in range(config.enc_layers)
            ]
        )

        self.decoder_layers = nn.ModuleList(
            [
                FFTBlock(
                    config.d_model,
                    config.n_heads,
                    config.ffn_dim,
                    config.dropout,
                )
                for _ in range(config.dec_layers)
            ]
        )

        self.duration_predictor = VariancePredictor(
            config.d_model,
            dropout=config.dropout,
        )
        self.pitch_predictor = VariancePredictor(
            config.d_model,
            dropout=config.dropout,
        )
        self.energy_predictor = VariancePredictor(
            config.d_model,
            dropout=config.dropout,
        )

        # Continuous pitch/energy conditioning
        self.pitch_embed = nn.Linear(1, config.d_model)
        self.energy_embed = nn.Linear(1, config.d_model)

        self.mel_proj = nn.Linear(config.d_model, config.n_mels)

    def encode(self, text_ids, text_pad_mask=None, return_hidden=False):
        x = self.phoneme_emb(text_ids)
        x = self.pos_enc_text(x)

        hiddens = []
        for layer in self.encoder_layers:
            x = layer(x, key_padding_mask=text_pad_mask)
            if return_hidden:
                hiddens.append(x)

        return (x, hiddens) if return_hidden else x

    def length_regulator(self, enc_out, duration, mel_max_len=None):
        expanded = []

        for b in range(enc_out.size(0)):
            dur = duration[b].long().clamp(min=0)
            repeated = torch.repeat_interleave(enc_out[b], dur, dim=0)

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

    def decode(self, dec_in, return_hidden=False):
        x = self.pos_enc_mel(dec_in)

        hiddens = []
        for layer in self.decoder_layers:
            x = layer(x, key_padding_mask=None)
            if return_hidden:
                hiddens.append(x)

        mel = self.mel_proj(x)
        if return_hidden:
            return mel, hiddens
        return mel

    def forward(
        self,
        text_ids,
        duration=None,
        pitch_target=None,
        energy_target=None,
        mel_max_len=None,
        text_mask=None,
        text_pad_mask=None,
        return_hidden=False,
    ):
        if text_pad_mask is None:
            text_pad_mask = text_ids == 0

        if text_mask is None:
            text_mask = text_ids != 0

        enc_result = self.encode(text_ids, text_pad_mask=text_pad_mask, return_hidden=return_hidden)
        if return_hidden:
            enc_out, enc_hiddens = enc_result
        else:
            enc_out = enc_result

        dur_pred = self.duration_predictor(enc_out, valid_mask=text_mask)
        pitch_pred = self.pitch_predictor(enc_out, valid_mask=text_mask)
        energy_pred = self.energy_predictor(enc_out, valid_mask=text_mask)

        # During training/debug export, use GT pitch/energy.
        # During inference, use predictions.
        if pitch_target is None:
            pitch_used = pitch_pred
        else:
            pitch_used = pitch_target

        if energy_target is None:
            energy_used = energy_pred
        else:
            energy_used = energy_target

        pitch_used = pitch_used.masked_fill(~text_mask, 0.0)
        energy_used = energy_used.masked_fill(~text_mask, 0.0)

        variance_out = enc_out
        variance_out = variance_out + self.pitch_embed(pitch_used.unsqueeze(-1))
        variance_out = variance_out + self.energy_embed(energy_used.unsqueeze(-1))

        if duration is None:
            pred_duration = torch.clamp(
                torch.round(torch.exp(dur_pred) - 1),
                min=1,
            ).long()
            pred_duration = pred_duration.masked_fill(~text_mask, 0)
            duration_used = pred_duration
        else:
            duration_used = duration

        dec_in = self.length_regulator(
            variance_out,
            duration_used,
            mel_max_len=mel_max_len,
        )

        dec_result = self.decode(dec_in, return_hidden=return_hidden)
        if return_hidden:
            mel_pred, dec_hiddens = dec_result
        else:
            mel_pred = dec_result

        if return_hidden:
            return {
                "mel_pred": mel_pred,
                "dur_pred": dur_pred,
                "pitch_pred": pitch_pred,
                "energy_pred": energy_pred,
                "encoder_hidden": enc_hiddens,
                "decoder_hidden": dec_hiddens,
            }

        return mel_pred, dur_pred, pitch_pred, energy_pred
