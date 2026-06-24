# quant_layers_binary_tws.py
#
# Binary/TWS layers for FastSpeech2.
#
# TWS idea:
#   ternary q ∈ {-1, 0, +1}
#   q = (b1 + b2) / 2
#   where b1, b2 ∈ {-1, +1}
#
# Mapping:
#   q = -1 -> b1=-1, b2=-1
#   q =  0 -> b1=-1, b2=+1
#   q = +1 -> b1=+1, b2=+1
#
# Forward:
#   W_binary_tws = beta * (sign(b1_fp) + sign(b2_fp)) / 2
#
# Uses STE for sign.

import torch
import torch.nn as nn
import torch.nn.functional as F


def ste_sign(x: torch.Tensor):
    """
    Binary sign with straight-through estimator.
    Forward: {-1, +1}
    Backward: identity gradient approximation.
    """
    y = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return x + (y - x).detach()


def ternarize_from_fp(weight_fp: torch.Tensor, per_channel=True, eps=1e-8):
    """
    Convert FP latent weights to ternary {-1,0,+1} using mean-abs beta.
    Same style as ternary QAT.
    """
    w = weight_fp.detach().float().cpu()

    if per_channel and w.dim() >= 2:
        reduce_dims = tuple(range(1, w.dim()))
        beta = w.abs().mean(dim=reduce_dims, keepdim=True).clamp(min=eps)
    else:
        beta = w.abs().mean().clamp(min=eps)

    q = torch.round(torch.clamp(w / beta, -1.0, 1.0)).to(torch.int8)
    return q, beta.float()


def ternary_to_binary_components(q: torch.Tensor):
    """
    q ∈ {-1,0,+1}
    returns b1,b2 ∈ {-1,+1}
    """
    b1 = torch.empty_like(q, dtype=torch.float32)
    b2 = torch.empty_like(q, dtype=torch.float32)

    # q = -1 -> -1 + -1 over 2 = -1
    b1[q == -1] = -1.0
    b2[q == -1] = -1.0

    # q = 0 -> -1 + +1 over 2 = 0
    b1[q == 0] = -1.0
    b2[q == 0] = 1.0

    # q = +1 -> +1 + +1 over 2 = +1
    b1[q == 1] = 1.0
    b2[q == 1] = 1.0

    return b1, b2


class BinaryTWSLinear(nn.Module):
    def __init__(self, linear: nn.Linear, per_channel=True):
        super().__init__()

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.per_channel = per_channel

        q, beta = ternarize_from_fp(linear.weight.detach(), per_channel=per_channel)
        b1, b2 = ternary_to_binary_components(q)

        self.b1_fp = nn.Parameter(b1.clone())
        self.b2_fp = nn.Parameter(b2.clone())

        # beta is trainable scale. You can make it buffer if you want fixed scale.
        self.beta = nn.Parameter(beta.clone())

        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        else:
            self.bias = None

    @property
    def weight(self):
        # Required for nn.MultiheadAttention because it directly accesses out_proj.weight
        b1 = ste_sign(self.b1_fp)
        b2 = ste_sign(self.b2_fp)
        return self.beta.to(b1.device) * (b1 + b2) * 0.5

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class BinaryTWSConv1d(nn.Module):
    def __init__(self, conv: nn.Conv1d, per_channel=True):
        super().__init__()

        self.per_channel = per_channel
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

        q, beta = ternarize_from_fp(conv.weight.detach(), per_channel=per_channel)
        b1, b2 = ternary_to_binary_components(q)

        self.b1_fp = nn.Parameter(b1.clone())
        self.b2_fp = nn.Parameter(b2.clone())
        self.beta = nn.Parameter(beta.clone())

        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.detach().clone())
        else:
            self.bias = None

    @property
    def weight(self):
        b1 = ste_sign(self.b1_fp)
        b2 = ste_sign(self.b2_fp)
        return self.beta.to(b1.device) * (b1 + b2) * 0.5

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


def should_skip_module(full_name: str, quantize_mel_proj=False):
    lower = full_name.lower()

    # Keep stable FP32 modules
    if "phoneme_emb" in lower:
        return True

    if "norm" in lower or "layer_norm" in lower:
        return True

    if (not quantize_mel_proj) and "mel_proj" in lower:
        return True

    return False


def replace_linear_conv_with_binary_tws(
    model: nn.Module,
    quantize_mel_proj=False,
    per_channel=True,
):
    """
    Replace Linear and Conv1d layers with Binary/TWS layers.
    """
    replaced = []

    def _replace(parent: nn.Module, prefix=""):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name

            if should_skip_module(full_name, quantize_mel_proj=quantize_mel_proj):
                continue

            if isinstance(child, nn.Linear):
                setattr(parent, child_name, BinaryTWSLinear(child, per_channel=per_channel))
                replaced.append((full_name, "Linear"))

            elif isinstance(child, nn.Conv1d):
                setattr(parent, child_name, BinaryTWSConv1d(child, per_channel=per_channel))
                replaced.append((full_name, "Conv1d"))

            else:
                _replace(child, full_name)

    _replace(model)
    return model, replaced


def count_binary_tws_modules(model):
    n_linear = 0
    n_conv = 0

    for m in model.modules():
        if isinstance(m, BinaryTWSLinear):
            n_linear += 1
        elif isinstance(m, BinaryTWSConv1d):
            n_conv += 1

    return n_linear, n_conv


def binary_tws_report(model):
    """
    Report binary/TWS distribution.
    """
    rows = []
    total = 0
    b1_pos = 0
    b1_neg = 0
    b2_pos = 0
    b2_neg = 0
    q_neg = 0
    q_zero = 0
    q_pos = 0

    for name, module in model.named_modules():
        if isinstance(module, (BinaryTWSLinear, BinaryTWSConv1d)):
            b1 = torch.where(module.b1_fp.detach() >= 0, 1, -1).to(torch.int8)
            b2 = torch.where(module.b2_fp.detach() >= 0, 1, -1).to(torch.int8)
            q_sum = b1.to(torch.int16) + b2.to(torch.int16)

            q = torch.zeros_like(q_sum, dtype=torch.int8)
            q[q_sum == -2] = -1
            q[q_sum == 0] = 0
            q[q_sum == 2] = 1

            n = q.numel()

            c_b1_pos = int((b1 == 1).sum().item())
            c_b1_neg = int((b1 == -1).sum().item())
            c_b2_pos = int((b2 == 1).sum().item())
            c_b2_neg = int((b2 == -1).sum().item())

            c_q_neg = int((q == -1).sum().item())
            c_q_zero = int((q == 0).sum().item())
            c_q_pos = int((q == 1).sum().item())

            total += n
            b1_pos += c_b1_pos
            b1_neg += c_b1_neg
            b2_pos += c_b2_pos
            b2_neg += c_b2_neg
            q_neg += c_q_neg
            q_zero += c_q_zero
            q_pos += c_q_pos

            rows.append({
                "name": name,
                "shape": list(q.shape),
                "numel": n,
                "q_neg": c_q_neg,
                "q_zero": c_q_zero,
                "q_pos": c_q_pos,
                "q_zero_ratio": c_q_zero / max(1, n),
            })

    summary = {
        "total_binary_tws_weights": total,
        "b1_neg": b1_neg,
        "b1_pos": b1_pos,
        "b2_neg": b2_neg,
        "b2_pos": b2_pos,
        "q_neg": q_neg,
        "q_zero": q_zero,
        "q_pos": q_pos,
        "q_neg_ratio": q_neg / max(1, total),
        "q_zero_ratio": q_zero / max(1, total),
        "q_pos_ratio": q_pos / max(1, total),
    }

    return summary, rows
