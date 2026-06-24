#!/usr/bin/env python3
"""
Binary/TWS quantization layers and replacement helpers for HiFi-GAN.

This module is imported by:
  - train_hifigan_binary_tws_kd.py
  - export_hifigan_binary_tws_weights.py
  - evaluate_joint_binary_tws_tts_vocoder.py

Design choice
-------------
The main quantized operator is BinaryTWSConv1d, intended first for
HiFi-GAN residual-block Conv1d layers. This is the safest starting point.

The module also includes:
  - BinaryTWSConvTranspose1d (optional, experimental)
  - INT8 fake-quant wrappers for protected layers if desired
  - utilities to replace only selected generator submodules
  - utilities to compute packed deployable signs later

TWS representation
------------------
We maintain two latent FP32 weight tensors, then binarize each to {-1,+1}
in the forward pass and combine them using learned scales:

    W_eff = alpha1 * sign(W1) + alpha2 * sign(W2)

This follows the idea of representing a richer low-bit weight using two
binary bases, which is hardware-friendly for SRAM-CIM binary compute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# STE sign
# ---------------------------------------------------------------------

class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # Straight-through estimator; clipping can be added if needed.
        return grad_output


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    return SignSTE.apply(x)


def _as_tuple(v):
    if isinstance(v, tuple):
        return v
    if isinstance(v, list):
        return tuple(v)
    return (v,)


# ---------------------------------------------------------------------
# Binary/TWS Conv1d
# ---------------------------------------------------------------------

class BinaryTWSConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Tuple[int],
        stride: int | Tuple[int] = 1,
        padding: int | Tuple[int] = 0,
        dilation: int | Tuple[int] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        init_weight: Optional[torch.Tensor] = None,
        init_bias: Optional[torch.Tensor] = None,
        alpha_init: str = "mean_abs_half",
        learnable_alpha: bool = True,
    ):
        super().__init__()
        kernel_size = _as_tuple(kernel_size)
        stride = _as_tuple(stride)
        padding = _as_tuple(padding)
        dilation = _as_tuple(dilation)

        if len(kernel_size) != 1:
            raise ValueError("BinaryTWSConv1d expects a 1D kernel size.")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = int(groups)
        self.padding_mode = padding_mode
        if self.in_channels % self.groups != 0:
            raise ValueError("in_channels must be divisible by groups.")

        shape = (out_channels, in_channels // groups, kernel_size[0])
        self.weight1_fp = nn.Parameter(torch.empty(shape))
        self.weight2_fp = nn.Parameter(torch.empty(shape))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        if init_weight is not None:
            self.initialize_from_fp_weight(init_weight, init_bias, alpha_init=alpha_init)
        else:
            nn.init.kaiming_uniform_(self.weight1_fp, a=5 ** 0.5)
            nn.init.kaiming_uniform_(self.weight2_fp, a=5 ** 0.5)
            if init_bias is not None and self.bias is not None:
                with torch.no_grad():
                    self.bias.copy_(init_bias)

        alpha1, alpha2 = self._default_alphas(init_weight, alpha_init)
        if learnable_alpha:
            self.alpha1 = nn.Parameter(torch.tensor(float(alpha1)))
            self.alpha2 = nn.Parameter(torch.tensor(float(alpha2)))
        else:
            self.register_buffer("alpha1", torch.tensor(float(alpha1)))
            self.register_buffer("alpha2", torch.tensor(float(alpha2)))

    def _default_alphas(self, init_weight: Optional[torch.Tensor], alpha_init: str) -> Tuple[float, float]:
        if init_weight is None:
            return 0.5, 0.5
        mean_abs = float(init_weight.detach().abs().mean().item())
        if alpha_init == "mean_abs_half":
            return mean_abs / 2.0, mean_abs / 2.0
        if alpha_init == "mean_abs":
            return mean_abs, mean_abs
        if alpha_init == "unit":
            return 1.0, 1.0
        raise ValueError(f"Unknown alpha_init: {alpha_init}")

    @torch.no_grad()
    def initialize_from_fp_weight(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        alpha_init: str = "mean_abs_half",
    ) -> None:
        """
        Initializes both latent binary bases from an FP32 weight tensor.
        We use:
            weight1_fp = weight
            weight2_fp = small residual-like initialization
        This is stable for KD fine-tuning.
        """
        if tuple(weight.shape) != tuple(self.weight1_fp.shape):
            raise ValueError(f"Weight shape mismatch: expected {tuple(self.weight1_fp.shape)}, got {tuple(weight.shape)}")
        self.weight1_fp.copy_(weight)
        self.weight2_fp.copy_(0.1 * weight)
        if bias is not None and self.bias is not None:
            self.bias.copy_(bias)

    @classmethod
    def from_conv1d(
        cls,
        conv: nn.Conv1d,
        alpha_init: str = "mean_abs_half",
        learnable_alpha: bool = True,
    ) -> "BinaryTWSConv1d":
        return cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size[0],
            stride=conv.stride[0],
            padding=conv.padding[0],
            dilation=conv.dilation[0],
            groups=conv.groups,
            bias=conv.bias is not None,
            padding_mode=conv.padding_mode,
            init_weight=conv.weight.detach(),
            init_bias=None if conv.bias is None else conv.bias.detach(),
            alpha_init=alpha_init,
            learnable_alpha=learnable_alpha,
        )

    def binary_bases(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return sign_ste(self.weight1_fp), sign_ste(self.weight2_fp)

    def effective_weight(self) -> torch.Tensor:
        b1, b2 = self.binary_bases()
        return self.alpha1 * b1 + self.alpha2 * b2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            padding = (0,)
        else:
            padding = self.padding
        return F.conv1d(
            x,
            self.effective_weight(),
            self.bias,
            self.stride,
            padding,
            self.dilation,
            self.groups,
        )

    @property
    def _reversed_padding_repeated_twice(self):
        return (self.padding[0], self.padding[0])

    @torch.no_grad()
    def hard_binary_signs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        b1 = torch.where(self.weight1_fp >= 0, torch.ones_like(self.weight1_fp), -torch.ones_like(self.weight1_fp))
        b2 = torch.where(self.weight2_fp >= 0, torch.ones_like(self.weight2_fp), -torch.ones_like(self.weight2_fp))
        return b1, b2


# ---------------------------------------------------------------------
# Optional Binary/TWS ConvTranspose1d
# ---------------------------------------------------------------------

class BinaryTWSConvTranspose1d(nn.Module):
    """
    Experimental. Use after Conv1d residual blocks are working.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Tuple[int],
        stride: int | Tuple[int] = 1,
        padding: int | Tuple[int] = 0,
        output_padding: int | Tuple[int] = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: int | Tuple[int] = 1,
        init_weight: Optional[torch.Tensor] = None,
        init_bias: Optional[torch.Tensor] = None,
        alpha_init: str = "mean_abs_half",
        learnable_alpha: bool = True,
    ):
        super().__init__()
        kernel_size = _as_tuple(kernel_size)
        stride = _as_tuple(stride)
        padding = _as_tuple(padding)
        output_padding = _as_tuple(output_padding)
        dilation = _as_tuple(dilation)
        if len(kernel_size) != 1:
            raise ValueError("BinaryTWSConvTranspose1d expects a 1D kernel size.")

        shape = (in_channels, out_channels // groups, kernel_size[0])
        self.weight1_fp = nn.Parameter(torch.empty(shape))
        self.weight2_fp = nn.Parameter(torch.empty(shape))

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = int(groups)
        self.dilation = dilation
        if self.out_channels % self.groups != 0:
            raise ValueError("out_channels must be divisible by groups.")

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

        if init_weight is not None:
            with torch.no_grad():
                self.weight1_fp.copy_(init_weight)
                self.weight2_fp.copy_(0.1 * init_weight)
                if init_bias is not None and self.bias is not None:
                    self.bias.copy_(init_bias)
        else:
            nn.init.kaiming_uniform_(self.weight1_fp, a=5 ** 0.5)
            nn.init.kaiming_uniform_(self.weight2_fp, a=5 ** 0.5)

        mean_abs = float(init_weight.detach().abs().mean().item()) if init_weight is not None else 1.0
        if alpha_init == "mean_abs_half":
            a1 = a2 = mean_abs / 2.0
        elif alpha_init == "mean_abs":
            a1 = a2 = mean_abs
        elif alpha_init == "unit":
            a1 = a2 = 1.0
        else:
            raise ValueError(f"Unknown alpha_init: {alpha_init}")

        if learnable_alpha:
            self.alpha1 = nn.Parameter(torch.tensor(float(a1)))
            self.alpha2 = nn.Parameter(torch.tensor(float(a2)))
        else:
            self.register_buffer("alpha1", torch.tensor(float(a1)))
            self.register_buffer("alpha2", torch.tensor(float(a2)))

    @classmethod
    def from_convtranspose1d(
        cls,
        conv: nn.ConvTranspose1d,
        alpha_init: str = "mean_abs_half",
        learnable_alpha: bool = True,
    ) -> "BinaryTWSConvTranspose1d":
        return cls(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size[0],
            stride=conv.stride[0],
            padding=conv.padding[0],
            output_padding=conv.output_padding[0],
            groups=conv.groups,
            bias=conv.bias is not None,
            dilation=conv.dilation[0],
            init_weight=conv.weight.detach(),
            init_bias=None if conv.bias is None else conv.bias.detach(),
            alpha_init=alpha_init,
            learnable_alpha=learnable_alpha,
        )

    def effective_weight(self) -> torch.Tensor:
        b1 = sign_ste(self.weight1_fp)
        b2 = sign_ste(self.weight2_fp)
        return self.alpha1 * b1 + self.alpha2 * b2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv_transpose1d(
            x,
            self.effective_weight(),
            self.bias,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.dilation,
        )

    @torch.no_grad()
    def hard_binary_signs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        b1 = torch.where(self.weight1_fp >= 0, torch.ones_like(self.weight1_fp), -torch.ones_like(self.weight1_fp))
        b2 = torch.where(self.weight2_fp >= 0, torch.ones_like(self.weight2_fp), -torch.ones_like(self.weight2_fp))
        return b1, b2


# ---------------------------------------------------------------------
# Replacement utilities for HiFi-GAN
# ---------------------------------------------------------------------

@dataclass
class ReplacementSummary:
    replaced_conv1d: int = 0
    replaced_convtranspose1d: int = 0
    replaced_names: List[str] = field(default_factory=list)


def _set_child_module(parent: nn.Module, child_name: str, new_module: nn.Module) -> None:
    if isinstance(parent, nn.ModuleList):
        parent[int(child_name)] = new_module
    elif isinstance(parent, nn.Sequential):
        parent[int(child_name)] = new_module
    else:
        setattr(parent, child_name, new_module)


def iter_named_children_with_parent(model: nn.Module) -> Iterator[Tuple[str, nn.Module, str, nn.Module]]:
    """
    Yields (full_name, parent_module, child_name, child_module)
    """
    for full_name, module in model.named_modules():
        for child_name, child in module.named_children():
            prefix = full_name + "." if full_name else ""
            yield prefix + child_name, module, child_name, child


def default_hifigan_should_quantize_resblock_conv(full_name: str, child: nn.Module) -> bool:
    lname = full_name.lower()
    return isinstance(child, nn.Conv1d) and ("resblock" in lname or "resblocks" in lname)


def should_quantize_from_mode(mode: str) -> Callable[[str, nn.Module], bool]:
    mode = mode.lower()

    def predicate(full_name: str, child: nn.Module) -> bool:
        lname = full_name.lower()
        if mode == "resblocks":
            return isinstance(child, nn.Conv1d) and ("resblock" in lname or "resblocks" in lname)
        if mode == "all_conv1d_except_post":
            return isinstance(child, nn.Conv1d) and ("conv_post" not in lname)
        if mode == "all_conv1d":
            return isinstance(child, nn.Conv1d)
        if mode == "ups_transpose":
            return isinstance(child, nn.ConvTranspose1d) and ("ups" in lname)
        if mode == "resblocks_plus_ups":
            return (
                (isinstance(child, nn.Conv1d) and ("resblock" in lname or "resblocks" in lname))
                or (isinstance(child, nn.ConvTranspose1d) and ("ups" in lname))
            )
        raise ValueError(f"Unknown replacement mode: {mode}")

    return predicate


def replace_hifigan_layers_with_binary_tws(
    generator: nn.Module,
    mode: str = "resblocks",
    alpha_init: str = "mean_abs_half",
    learnable_alpha: bool = True,
) -> ReplacementSummary:
    """
    Replaces selected Conv1d / ConvTranspose1d layers in-place.
    """
    summary = ReplacementSummary()
    predicate = should_quantize_from_mode(mode)

    # Materialize list first because we mutate modules during iteration.
    entries = list(iter_named_children_with_parent(generator))
    for full_name, parent, child_name, child in entries:
        if not predicate(full_name, child):
            continue

        if isinstance(child, nn.Conv1d):
            new_module = BinaryTWSConv1d.from_conv1d(
                child, alpha_init=alpha_init, learnable_alpha=learnable_alpha
            )
            _set_child_module(parent, child_name, new_module)
            summary.replaced_conv1d += 1
            summary.replaced_names.append(full_name)

        elif isinstance(child, nn.ConvTranspose1d):
            new_module = BinaryTWSConvTranspose1d.from_convtranspose1d(
                child, alpha_init=alpha_init, learnable_alpha=learnable_alpha
            )
            _set_child_module(parent, child_name, new_module)
            summary.replaced_convtranspose1d += 1
            summary.replaced_names.append(full_name)

    return summary


def iter_tws_layers(model: nn.Module) -> Iterator[Tuple[str, nn.Module]]:
    for name, module in model.named_modules():
        if isinstance(module, (BinaryTWSConv1d, BinaryTWSConvTranspose1d)):
            yield name, module


def count_tws_parameters(model: nn.Module) -> Dict[str, int]:
    stats = {
        "num_tws_layers": 0,
        "num_tws_sign_values": 0,
        "num_fp_latent_parameters": 0,
    }
    for _, layer in iter_tws_layers(model):
        stats["num_tws_layers"] += 1
        stats["num_tws_sign_values"] += int(layer.weight1_fp.numel() + layer.weight2_fp.numel())
        stats["num_fp_latent_parameters"] += int(layer.weight1_fp.numel() + layer.weight2_fp.numel())
    return stats
