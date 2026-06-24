# quant_layers_ternary_qat.py
#
# Ternary fake-QAT layers for FastSpeech2 acoustic model.
# Weights are trained in FP32 but forward pass uses ternary fake quantization:
#     Wq = beta * round(clip(W / beta, -1, 1))
# with straight-through estimator.

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ternary_fake_quant_weight(w: torch.Tensor, per_channel: bool = True, eps: float = 1e-8):
    """
    Ternary fake quantization with STE.

    Ternary values:
        {-1, 0, +1}

    Scale:
        beta = mean(abs(W))

    If per_channel=True:
        beta is computed per output channel.
    """
    if per_channel and w.dim() >= 2:
        reduce_dims = tuple(range(1, w.dim()))
        beta = w.detach().abs().mean(dim=reduce_dims, keepdim=True).clamp(min=eps)
    else:
        beta = w.detach().abs().mean().clamp(min=eps)

    w_scaled = w / beta
    w_ternary = torch.round(torch.clamp(w_scaled, -1.0, 1.0))
    w_dequant = w_ternary * beta

    # Straight-through estimator:
    # forward uses w_dequant, backward uses gradient of w
    return w + (w_dequant - w).detach()


class TernaryQATLinear(nn.Module):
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
        # Required because nn.MultiheadAttention directly accesses
        # self.out_proj.weight instead of calling out_proj(x).
        return _ternary_fake_quant_weight(
            self.weight_fp,
            per_channel=self.per_channel,
        )

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class TernaryQATConv1d(nn.Module):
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

    def forward(self, x):
        wq = _ternary_fake_quant_weight(self.weight_fp, per_channel=self.per_channel)
        return F.conv1d(
            x,
            wq,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


def _should_skip_module(full_name: str, module: nn.Module, quantize_mel_proj: bool = False):
    lower = full_name.lower()

    # Keep these FP32 for stability
    if "phoneme_emb" in lower:
        return True

    if "norm" in lower or "layer_norm" in lower:
        return True

    if (not quantize_mel_proj) and "mel_proj" in lower:
        return True

    return False


def replace_linear_conv_with_ternary_qat(
    model: nn.Module,
    quantize_mel_proj: bool = False,
    per_channel: bool = True,
):
    """
    Recursively replace nn.Linear and nn.Conv1d with ternary QAT versions.
    Conservative default keeps final mel_proj FP32.
    """
    replaced = []

    def _replace(parent: nn.Module, prefix: str = ""):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name

            if _should_skip_module(full_name, child, quantize_mel_proj=quantize_mel_proj):
                continue

            if isinstance(child, nn.Linear):
                setattr(parent, child_name, TernaryQATLinear(child, per_channel=per_channel))
                replaced.append((full_name, "Linear"))

            elif isinstance(child, nn.Conv1d):
                setattr(parent, child_name, TernaryQATConv1d(child, per_channel=per_channel))
                replaced.append((full_name, "Conv1d"))

            else:
                _replace(child, full_name)

    _replace(model)

    return model, replaced


def count_ternary_modules(model: nn.Module):
    n_linear = 0
    n_conv = 0

    for m in model.modules():
        if isinstance(m, TernaryQATLinear):
            n_linear += 1
        elif isinstance(m, TernaryQATConv1d):
            n_conv += 1

    return n_linear, n_conv


def ternary_state_report(model: nn.Module):
    """
    Report approximate ternary distribution after training.
    """
    rows = []
    total = 0
    n_neg = 0
    n_zero = 0
    n_pos = 0

    for name, module in model.named_modules():
        if isinstance(module, (TernaryQATLinear, TernaryQATConv1d)):
            w = module.weight_fp.detach()
            if module.per_channel and w.dim() >= 2:
                reduce_dims = tuple(range(1, w.dim()))
                beta = w.abs().mean(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
            else:
                beta = w.abs().mean().clamp(min=1e-8)

            q = torch.round(torch.clamp(w / beta, -1.0, 1.0)).to(torch.int8)

            c_neg = int((q == -1).sum().item())
            c_zero = int((q == 0).sum().item())
            c_pos = int((q == 1).sum().item())
            c_total = q.numel()

            total += c_total
            n_neg += c_neg
            n_zero += c_zero
            n_pos += c_pos

            rows.append({
                "name": name,
                "shape": list(w.shape),
                "numel": c_total,
                "neg": c_neg,
                "zero": c_zero,
                "pos": c_pos,
                "zero_ratio": c_zero / max(1, c_total),
            })

    summary = {
        "total_ternary_weights": total,
        "neg": n_neg,
        "zero": n_zero,
        "pos": n_pos,
        "neg_ratio": n_neg / max(1, total),
        "zero_ratio": n_zero / max(1, total),
        "pos_ratio": n_pos / max(1, total),
    }

    return summary, rows
