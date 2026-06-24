# quant_layers_int4_qat.py
#
# INT4 fake-QAT layers for FastSpeech2 acoustic model.
# Weights stay trainable in FP32, while forward uses symmetric per-output-channel
# INT4 fake quantization with a straight-through estimator.

import torch
import torch.nn as nn
import torch.nn.functional as F


def int4_fake_quant_weight(w: torch.Tensor, per_channel: bool = True, eps: float = 1e-8):
    if per_channel and w.dim() >= 2:
        reduce_dims = tuple(range(1, w.dim()))
        max_abs = w.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp(min=eps)
    else:
        max_abs = w.detach().abs().max().clamp(min=eps)

    scale = max_abs / 7.0
    q = torch.round(w / scale).clamp(-7.0, 7.0)
    w_dequant = q * scale

    return w + (w_dequant - w).detach()


class Int4QATLinear(nn.Module):
    def __init__(self, linear: nn.Linear, per_channel: bool = True):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.per_channel = per_channel

        self.weight_fp = nn.Parameter(linear.weight.detach().clone())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        else:
            self.bias = None

    @property
    def weight(self):
        # nn.MultiheadAttention directly accesses out_proj.weight.
        return int4_fake_quant_weight(self.weight_fp, per_channel=self.per_channel)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class Int4QATConv1d(nn.Module):
    def __init__(self, conv: nn.Conv1d, per_channel: bool = True):
        super().__init__()
        self.per_channel = per_channel
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

        self.weight_fp = nn.Parameter(conv.weight.detach().clone())
        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.detach().clone())
        else:
            self.bias = None

    @property
    def weight(self):
        return int4_fake_quant_weight(self.weight_fp, per_channel=self.per_channel)

    def forward(self, x):
        return F.conv1d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


def should_skip_module(full_name: str, quantize_mel_proj: bool = False):
    lower = full_name.lower()

    if "phoneme_emb" in lower:
        return True

    if "norm" in lower or "layer_norm" in lower:
        return True

    if (not quantize_mel_proj) and "mel_proj" in lower:
        return True

    return False


def replace_linear_conv_with_int4_qat(
    model: nn.Module,
    quantize_mel_proj: bool = False,
    per_channel: bool = True,
):
    replaced = []

    def _replace(parent: nn.Module, prefix: str = ""):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name

            if should_skip_module(full_name, quantize_mel_proj=quantize_mel_proj):
                continue

            if isinstance(child, nn.Linear):
                setattr(parent, child_name, Int4QATLinear(child, per_channel=per_channel))
                replaced.append((full_name, "Linear"))

            elif isinstance(child, nn.Conv1d):
                setattr(parent, child_name, Int4QATConv1d(child, per_channel=per_channel))
                replaced.append((full_name, "Conv1d"))

            else:
                _replace(child, full_name)

    _replace(model)
    return model, replaced


def int4_state_report(model: nn.Module):
    rows = []
    total = 0
    total_fp32_bytes = 0
    total_packed_bytes = 0
    total_scale_bytes = 0

    for name, module in model.named_modules():
        if not isinstance(module, (Int4QATLinear, Int4QATConv1d)):
            continue

        w = module.weight_fp.detach().float().cpu()
        if module.per_channel and w.dim() >= 2:
            reduce_dims = tuple(range(1, w.dim()))
            scale = w.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8) / 7.0
        else:
            scale = w.abs().max().clamp(min=1e-8) / 7.0

        q = torch.round(w / scale).clamp(-7, 7).to(torch.int8)
        deq = q.float() * scale

        fp32_bytes = w.numel() * 4
        packed_bytes = (w.numel() + 1) // 2
        scale_bytes = scale.numel() * 4

        total += w.numel()
        total_fp32_bytes += fp32_bytes
        total_packed_bytes += packed_bytes
        total_scale_bytes += scale_bytes

        rows.append(
            {
                "name": name,
                "shape": list(w.shape),
                "numel": int(w.numel()),
                "fp32_bytes": int(fp32_bytes),
                "int4_packed_bytes": int(packed_bytes),
                "scale_bytes": int(scale_bytes),
                "mse": float(torch.mean((w - deq) ** 2).item()),
                "mae": float(torch.mean((w - deq).abs()).item()),
                "max_abs_err": float(torch.max((w - deq).abs()).item()),
            }
        )

    packed_total = total_packed_bytes + total_scale_bytes
    summary = {
        "total_int4_qat_weights": int(total),
        "quantized_fp32_bytes": int(total_fp32_bytes),
        "packed_int4_weight_bytes": int(total_packed_bytes),
        "scale_bytes": int(total_scale_bytes),
        "packed_total_bytes": int(packed_total),
        "compression_ratio_for_quantized_weights": total_fp32_bytes / max(1, packed_total),
        "int4_range": "signed symmetric [-7, 7]",
    }
    return summary, rows
