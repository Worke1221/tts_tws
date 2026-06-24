# quant_layers.py
"""
Ternary and TWS-binary layers for FastSpeech2-style TTS.

The binary layer is an algorithm-level PyTorch simulation. For FPGA deployment,
export the binary buffers and implement packed 1-bit/2-bit operations in RTL/HLS.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def ternarize_weight(w: torch.Tensor, threshold_factor: float = 0.7) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return scaled ternary weights and ternary signs.

    signs are in {-1, 0, +1}.
    scaled = alpha * signs.
    """
    with torch.no_grad():
        delta = threshold_factor * w.abs().mean()
        signs = torch.zeros_like(w)
        signs[w > delta] = 1.0
        signs[w < -delta] = -1.0
        mask = signs != 0
        alpha = w[mask].abs().mean() if mask.any() else w.new_tensor(1.0)
        scaled = signs * alpha
    return scaled, signs


class TernarySTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, threshold_factor: float):
        delta = threshold_factor * w.abs().mean()
        out = torch.zeros_like(w)
        out[w > delta] = 1.0
        out[w < -delta] = -1.0
        mask = out != 0
        alpha = w[mask].abs().mean() if mask.any() else w.new_tensor(1.0)
        return out * alpha

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class TernaryLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 threshold_factor: float = 0.7):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.threshold_factor = threshold_factor

    @classmethod
    def from_linear(cls, module: nn.Linear, threshold_factor: float = 0.7):
        q = cls(module.in_features, module.out_features, module.bias is not None, threshold_factor)
        q.linear.weight.data.copy_(module.weight.data)
        if module.bias is not None:
            q.linear.bias.data.copy_(module.bias.data)
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ternary_w = TernarySTE.apply(self.linear.weight, self.threshold_factor)
        return F.linear(x, ternary_w, self.linear.bias)

    def export_ternary_signs(self) -> torch.Tensor:
        _, signs = ternarize_weight(self.linear.weight.data, self.threshold_factor)
        return signs.to(torch.int8)


class BinaryLinear(nn.Module):
    """
    TWS binary linear:
        y ≈ alpha1 * Linear(x, W_b1) + alpha2 * Linear(x, W_b2) + bias
    where W_b1 and W_b2 are binary signs {-1, +1} stored as int8 {0, 1}.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.register_buffer("W_b1", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("W_b2", torch.zeros(out_features, in_features, dtype=torch.int8))

        self.alpha1 = nn.Parameter(torch.ones(1))
        self.alpha2 = nn.Parameter(torch.ones(1))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def set_binary_weights(self, w_b1_sign: torch.Tensor, w_b2_sign: torch.Tensor):
        # Convert {-1, +1} to {0, 1} for compact storage.
        self.W_b1.data.copy_(((w_b1_sign + 1) / 2).to(torch.int8))
        self.W_b2.data.copy_(((w_b2_sign + 1) / 2).to(torch.int8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1 = self.W_b1.float() * 2.0 - 1.0
        w2 = self.W_b2.float() * 2.0 - 1.0
        y = self.alpha1 * F.linear(x, w1, None) + self.alpha2 * F.linear(x, w2, None)
        if self.bias is not None:
            y = y + self.bias
        return y


def ternary_weight_split_from_signs(ternary_signs: torch.Tensor, a: float = 0.5,
                                    b: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Practical TWS conversion for hardware simulation.

    For ternary +1: use (+1, +1)
    For ternary -1: use (-1, -1)
    For ternary  0: use (+1, -1), so the two binary paths can cancel when alpha1≈alpha2.

    This is more stable for TTS than random assignment for zero weights.
    """
    w_b1 = torch.ones_like(ternary_signs)
    w_b2 = torch.ones_like(ternary_signs)

    w_b1[ternary_signs < 0] = -1
    w_b2[ternary_signs < 0] = -1

    zero = ternary_signs == 0
    w_b1[zero] = 1
    w_b2[zero] = -1

    return w_b1, w_b2


def should_quantize_name(name: str, config) -> bool:
    # Do not quantize embeddings and LayerNorm.
    if "phoneme_emb" in name or "norm" in name:
        return False

    if "mel_linear" in name:
        return bool(config.quantize_mel_projection)

    if "duration_predictor" in name:
        # Keep final duration output higher precision unless explicitly desired.
        if name.endswith(".out"):
            return False
        return bool(config.quantize_duration_predictor)

    if any(k in name for k in ["q_proj", "k_proj", "v_proj", "out_proj"]):
        return bool(config.quantize_attention)

    if any(k in name for k in ["ffn_linear1", "ffn_linear2"]):
        return bool(config.quantize_ffn)

    return False


def replace_linear_with_ternary(model: nn.Module, config) -> nn.Module:
    """
    Replace selected nn.Linear modules with TernaryLinear while copying weights.
    """
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and should_quantize_name(name, config):
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            new_module = TernaryLinear.from_linear(module, threshold_factor=config.ternary_threshold)
            setattr(parent, parts[-1], new_module)
            print(f"[ternary] {name}")
    return model


def replace_ternary_with_binary_tws(model: nn.Module, config) -> nn.Module:
    """
    Replace TernaryLinear modules with BinaryLinear using deterministic TWS.
    """
    for name, module in list(model.named_modules()):
        if isinstance(module, TernaryLinear):
            _, signs = ternarize_weight(module.linear.weight.data, module.threshold_factor)
            w_b1, w_b2 = ternary_weight_split_from_signs(signs, a=config.tws_a, b=config.tws_b)

            binary = BinaryLinear(
                module.linear.in_features,
                module.linear.out_features,
                bias=module.linear.bias is not None,
            )
            binary.set_binary_weights(w_b1, w_b2)

            # Initialize scales from the non-zero ternary scale.
            mask = signs != 0
            alpha = module.linear.weight.data[mask].abs().mean() if mask.any() else module.linear.weight.data.abs().mean()
            binary.alpha1.data.fill_(float(alpha) * config.tws_a)
            binary.alpha2.data.fill_(float(alpha) * config.tws_a)

            if module.linear.bias is not None:
                binary.bias.data.copy_(module.linear.bias.data)

            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], binary)
            print(f"[binary-tws] {name}")

    return model


def freeze_binary_weights_train_scales(model: nn.Module):
    """
    Freeze binary buffers by design; train only alpha, bias, LayerNorm, and non-quantized layers.
    """
    for name, param in model.named_parameters():
        if ("alpha" in name) or ("bias" in name) or ("norm" in name) or ("mel_linear" in name) or ("duration_predictor.out" in name):
            param.requires_grad = True
        else:
            param.requires_grad = False
