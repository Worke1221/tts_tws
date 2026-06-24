# losses_tts.py

import torch


def masked_mse(pred, target, mask):
    """
    pred:   [B, T, ...] or [B, T]
    target: [B, T, ...] or [B, T]
    mask:   [B, T], True for valid positions
    """
    if pred.shape != target.shape:
        min_len = min(pred.size(1), target.size(1))
        pred = pred[:, :min_len]
        target = target[:, :min_len]
        mask = mask[:, :min_len]

    mask = mask.float()

    while mask.dim() < pred.dim():
        mask = mask.unsqueeze(-1)

    loss = (pred - target) ** 2
    loss = loss * mask

    denom = mask.sum().clamp(min=1.0)
    return loss.sum() / denom