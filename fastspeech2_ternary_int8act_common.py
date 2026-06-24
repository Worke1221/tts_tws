#!/usr/bin/env python3
from __future__ import annotations

import os

import torch

from config_tts import Config
from data_libritts_mfa_pitch_energy import vocab_size
from fastspeech2_model_variance import FastSpeech2Variance
from quant_layers_ternary_qat import replace_linear_conv_with_ternary_qat


def apply_saved_config(config, ckpt_config):
    if not isinstance(ckpt_config, dict):
        return config
    for key, value in ckpt_config.items():
        if hasattr(config, key):
            try:
                setattr(config, key, value)
            except Exception:
                pass
    return config


def build_ternary_fastspeech2(ckpt_path: str, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = ckpt.get("vocab_size", vocab_size())

    quant_info = ckpt.get("quantization", {})
    quantize_mel_proj = bool(quant_info.get("mel_proj_quantized", False))

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)
    model, replaced = replace_linear_conv_with_ternary_qat(
        model,
        quantize_mel_proj=quantize_mel_proj,
        per_channel=True,
    )
    model.load_state_dict(ckpt["model"], strict=False)
    model.to(device)
    model.eval()
    return model, config, replaced, quant_info


def fs2_layer_filter_excludes():
    return [
        "phoneme_emb",
        "pos_enc_text",
        "pos_enc_mel",
        ".attn.out_proj",
    ]
