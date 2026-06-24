# quant_layers_sparse_ternary_qat.py
#
# Entropy-aware sparse ternary QAT layers.
#
# Difference from previous ternary QAT:
#   previous: round(clip(W / beta, -1, 1))
#   sparse:   threshold ternarization
#
#   q = +1 if W >  threshold
#   q =  0 if |W| <= threshold
#   q = -1 if W < -threshold
#
# threshold = threshold_mult * mean(abs(W))
#
# Larger threshold_mult -> more zeros -> lower entropy, but more quality risk.

import torch
import torch.nn as nn
import torch.nn.functional as F


def sparse_ternary_fake_quant_weight(
    w: torch.Tensor,
    per_channel: bool = True,
    threshold_mult: float = 0.7,
    eps: float = 1e-8,
):
    if per_channel and w.dim() >= 2:
        reduce_dims = tuple(range(1, w.dim()))
        mean_abs = w.detach().abs().mean(dim=reduce_dims, keepdim=True).clamp(min=eps)
    else:
        mean_abs = w.detach().abs().mean().clamp(min=eps)

    threshold = threshold_mult * mean_abs

    q = torch.zeros_like(w)
    q = torch.where(w > threshold, torch.ones_like(q), q)
    q = torch.where(w < -threshold, -torch.ones_like(q), q)

    # Scale by mean abs of original weights.
    # This is stable for QAT and keeps magnitude close to FP32.
    w_dequant = q * mean_abs

    # Straight-through estimator
    return w + (w_dequant - w).detach()


class SparseTernaryQATLinear(nn.Module):
    def __init__(self, linear: nn.Linear, per_channel=True, threshold_mult=0.7):
        super().__init__()

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.per_channel = per_channel
        self.threshold_mult = threshold_mult

        self.weight_fp = nn.Parameter(linear.weight.detach().clone())

        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        else:
            self.bias = None

    @property
    def weight(self):
        # Required for nn.MultiheadAttention out_proj.weight access
        return sparse_ternary_fake_quant_weight(
            self.weight_fp,
            per_channel=self.per_channel,
            threshold_mult=self.threshold_mult,
        )

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class SparseTernaryQATConv1d(nn.Module):
    def __init__(self, conv: nn.Conv1d, per_channel=True, threshold_mult=0.7):
        super().__init__()

        self.per_channel = per_channel
        self.threshold_mult = threshold_mult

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
        return sparse_ternary_fake_quant_weight(
            self.weight_fp,
            per_channel=self.per_channel,
            threshold_mult=self.threshold_mult,
        )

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

    if "phoneme_emb" in lower:
        return True

    if "norm" in lower or "layer_norm" in lower:
        return True

    if (not quantize_mel_proj) and "mel_proj" in lower:
        return True

    return False


def replace_linear_conv_with_sparse_ternary_qat(
    model: nn.Module,
    quantize_mel_proj=False,
    per_channel=True,
    threshold_mult=0.7,
):
    replaced = []

    def _replace(parent: nn.Module, prefix=""):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name

            if should_skip_module(full_name, quantize_mel_proj=quantize_mel_proj):
                continue

            if isinstance(child, nn.Linear):
                setattr(
                    parent,
                    child_name,
                    SparseTernaryQATLinear(
                        child,
                        per_channel=per_channel,
                        threshold_mult=threshold_mult,
                    ),
                )
                replaced.append((full_name, "Linear"))

            elif isinstance(child, nn.Conv1d):
                setattr(
                    parent,
                    child_name,
                    SparseTernaryQATConv1d(
                        child,
                        per_channel=per_channel,
                        threshold_mult=threshold_mult,
                    ),
                )
                replaced.append((full_name, "Conv1d"))

            else:
                _replace(child, full_name)

    _replace(model)
    return model, replaced


def count_sparse_ternary_modules(model):
    n_linear = 0
    n_conv = 0

    for m in model.modules():
        if isinstance(m, SparseTernaryQATLinear):
            n_linear += 1
        elif isinstance(m, SparseTernaryQATConv1d):
            n_conv += 1

    return n_linear, n_conv


def ternarize_sparse_weight(
    w: torch.Tensor,
    per_channel=True,
    threshold_mult=0.7,
    eps=1e-8,
):
    w = w.detach().float().cpu()

    if per_channel and w.dim() >= 2:
        reduce_dims = tuple(range(1, w.dim()))
        mean_abs = w.abs().mean(dim=reduce_dims, keepdim=True).clamp(min=eps)
    else:
        mean_abs = w.abs().mean().clamp(min=eps)

    threshold = threshold_mult * mean_abs

    q = torch.zeros_like(w, dtype=torch.int8)
    q[w > threshold] = 1
    q[w < -threshold] = -1

    return q, mean_abs.float()


def sparse_ternary_state_report(model):
    rows = []

    total = 0
    n_neg = 0
    n_zero = 0
    n_pos = 0

    for name, module in model.named_modules():
        if isinstance(module, (SparseTernaryQATLinear, SparseTernaryQATConv1d)):
            q, scale = ternarize_sparse_weight(
                module.weight_fp,
                per_channel=module.per_channel,
                threshold_mult=module.threshold_mult,
            )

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
                "shape": list(q.shape),
                "numel": c_total,
                "neg": c_neg,
                "zero": c_zero,
                "pos": c_pos,
                "zero_ratio": c_zero / max(1, c_total),
            })

    summary = {
        "total_sparse_ternary_weights": total,
        "neg": n_neg,
        "zero": n_zero,
        "pos": n_pos,
        "neg_ratio": n_neg / max(1, total),
        "zero_ratio": n_zero / max(1, total),
        "pos_ratio": n_pos / max(1, total),
    }

    return summary, rows


def sparse_regularization_loss(model, target_zero_ratio=0.70):
    """
    Soft sparsity regularizer.
    Penalizes weights that are likely to become nonzero.

    This does not directly count hard zeros during backprop.
    It encourages smaller |W| relative to threshold.
    """
    losses = []

    for module in model.modules():
        if isinstance(module, (SparseTernaryQATLinear, SparseTernaryQATConv1d)):
            w = module.weight_fp

            if module.per_channel and w.dim() >= 2:
                reduce_dims = tuple(range(1, w.dim()))
                mean_abs = w.detach().abs().mean(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
            else:
                mean_abs = w.detach().abs().mean().clamp(min=1e-8)

            threshold = module.threshold_mult * mean_abs

            # Push values below threshold.
            over = F.relu(w.abs() - threshold)
            losses.append(over.mean())

    if not losses:
        return torch.tensor(0.0)

    return torch.stack(losses).mean()
