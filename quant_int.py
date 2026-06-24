# quant_int.py
"""
INT8/INT4 PTQ and QAT utilities for FastSpeech2-style TTS acoustic model.
Weight-only PTQ/QAT baseline: activations remain FP32 for safer TTS quality.
"""
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from quant_layers import should_quantize_name


def symmetric_quantize_weight(w: torch.Tensor, num_bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    assert num_bits in (8, 4)
    qmax = (2 ** (num_bits - 1)) - 1
    max_abs = w.abs().max().clamp_min(1e-8)
    scale = max_abs / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale


def dequantize_weight(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale


class QuantizedLinearPTQ(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, num_bits: int = 8):
        super().__init__()
        assert num_bits in (8, 4)
        self.in_features = in_features
        self.out_features = out_features
        self.num_bits = num_bits
        self.register_buffer("qweight", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.ones(1, dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, module: nn.Linear, num_bits: int = 8):
        qmod = cls(module.in_features, module.out_features, module.bias is not None, num_bits)
        qweight, scale = symmetric_quantize_weight(module.weight.data, num_bits)
        qmod.qweight.data.copy_(qweight)
        qmod.scale.data.copy_(scale.reshape_as(qmod.scale))
        if module.bias is not None:
            qmod.bias.data.copy_(module.bias.data)
        return qmod

    @classmethod
    def from_qat_linear(cls, module: "QATLinear"):
        qmod = cls(module.linear.in_features, module.linear.out_features, module.linear.bias is not None, module.num_bits)
        qweight, scale = symmetric_quantize_weight(module.linear.weight.data, module.num_bits)
        qmod.qweight.data.copy_(qweight)
        qmod.scale.data.copy_(scale.reshape_as(qmod.scale))
        if module.linear.bias is not None:
            qmod.bias.data.copy_(module.linear.bias.data)
        return qmod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_weight(self.qweight, self.scale)
        return F.linear(x, w, self.bias)


class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, num_bits: int):
        q, scale = symmetric_quantize_weight(w, int(num_bits))
        return dequantize_weight(q, scale)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class QATLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, num_bits: int = 8):
        super().__init__()
        assert num_bits in (8, 4)
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.num_bits = num_bits

    @classmethod
    def from_linear(cls, module: nn.Linear, num_bits: int = 8):
        q = cls(module.in_features, module.out_features, module.bias is not None, num_bits)
        q.linear.weight.data.copy_(module.weight.data)
        if module.bias is not None:
            q.linear.bias.data.copy_(module.bias.data)
        return q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = FakeQuantSTE.apply(self.linear.weight, self.num_bits)
        return F.linear(x, wq, self.linear.bias)


def replace_linear_with_ptq(model: nn.Module, config, num_bits: int) -> nn.Module:
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and should_quantize_name(name, config):
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], QuantizedLinearPTQ.from_linear(module, num_bits))
            print(f"[PTQ INT{num_bits}] {name}")
    return model


def replace_linear_with_qat(model: nn.Module, config, num_bits: int) -> nn.Module:
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and should_quantize_name(name, config):
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], QATLinear.from_linear(module, num_bits))
            print(f"[QAT INT{num_bits}] {name}")
    return model


def convert_qat_to_ptq(model: nn.Module) -> nn.Module:
    for name, module in list(model.named_modules()):
        if isinstance(module, QATLinear):
            parent = model
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], QuantizedLinearPTQ.from_qat_linear(module))
            print(f"[QAT->PTQ] {name}")
    return model
