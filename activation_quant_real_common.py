#!/usr/bin/env python3
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn


EPS = 1e-8


@dataclass
class ActivationQuantConfig:
    mode: str
    bits: int
    scale: float
    clip: float
    threshold: float = 0.0


class TensorCalibrator:
    def __init__(self, max_values: int = 2_000_000):
        self.max_values = int(max_values)
        self.values = []
        self.num_seen = 0

    @torch.no_grad()
    def add(self, x: torch.Tensor):
        x = x.detach().float().abs().flatten().cpu()
        self.num_seen += int(x.numel())
        if x.numel() == 0:
            return
        remaining = self.max_values - sum(v.numel() for v in self.values)
        if remaining <= 0:
            return
        if x.numel() > remaining:
            stride = max(1, math.ceil(x.numel() / remaining))
            x = x[::stride][:remaining]
        self.values.append(x)

    def tensor(self) -> torch.Tensor:
        if not self.values:
            return torch.zeros(1)
        return torch.cat(self.values)

    def symmetric_scale(self, mode: str, percentile: float = 99.9, threshold_factor: float = 0.7):
        vals = self.tensor()
        clip = float(torch.quantile(vals, percentile / 100.0).item())
        clip = max(clip, EPS)
        if mode == "int8":
            return ActivationQuantConfig(mode=mode, bits=8, scale=clip / 127.0, clip=clip)
        if mode == "int4":
            return ActivationQuantConfig(mode=mode, bits=4, scale=clip / 7.0, clip=clip)
        if mode == "binary":
            scale = float(vals.mean().item())
            return ActivationQuantConfig(mode=mode, bits=1, scale=max(scale, EPS), clip=clip)
        if mode == "ternary":
            threshold = float(threshold_factor * vals.mean().item())
            kept = vals[vals > threshold]
            scale = float(kept.mean().item()) if kept.numel() else float(vals.mean().item())
            return ActivationQuantConfig(
                mode=mode,
                bits=2,
                scale=max(scale, EPS),
                clip=clip,
                threshold=max(threshold, EPS),
            )
        raise ValueError(f"Unsupported activation mode: {mode}")


@torch.no_grad()
def quantize_activation(x: torch.Tensor, cfg: ActivationQuantConfig):
    if cfg.mode in {"int8", "int4"}:
        qmax = 127 if cfg.mode == "int8" else 7
        qmin = -qmax
        q = torch.round(x / cfg.scale).clamp(qmin, qmax)
        if cfg.mode == "int8":
            q_int = q.to(torch.int8)
        else:
            q_int = q.to(torch.int8)
        x_hat = q_int.float().to(x.device) * cfg.scale
        sat = (q.abs() >= qmax).float().mean().item()
        return q_int, x_hat.to(dtype=x.dtype), sat

    if cfg.mode == "binary":
        q = torch.where(x >= 0, torch.ones_like(x, dtype=torch.int8), -torch.ones_like(x, dtype=torch.int8))
        x_hat = q.float().to(x.device) * cfg.scale
        return q, x_hat.to(dtype=x.dtype), 0.0

    if cfg.mode == "ternary":
        q = torch.zeros_like(x, dtype=torch.int8)
        q = torch.where(x > cfg.threshold, torch.ones_like(q), q)
        q = torch.where(x < -cfg.threshold, -torch.ones_like(q), q)
        x_hat = q.float().to(x.device) * cfg.scale
        zero_rate = (q == 0).float().mean().item()
        return q, x_hat.to(dtype=x.dtype), zero_rate

    raise ValueError(f"Unsupported activation mode: {cfg.mode}")


class ActivationQuantWrapper(nn.Module):
    def __init__(self, module: nn.Module, cfg: ActivationQuantConfig, name: str):
        super().__init__()
        self.module = module
        self.cfg = cfg
        self.name = name
        self.num_calls = 0
        self.total_mse = 0.0
        self.total_rate = 0.0

    def forward(self, x, *args, **kwargs):
        q, x_hat, rate = quantize_activation(x, self.cfg)
        del q
        mse = torch.mean((x.detach().float() - x_hat.detach().float()) ** 2).item()
        self.num_calls += 1
        self.total_mse += float(mse)
        self.total_rate += float(rate)
        return self.module(x_hat, *args, **kwargs)

    def summary(self):
        n = max(self.num_calls, 1)
        rate_name = "zero_rate" if self.cfg.mode == "ternary" else "saturation_rate"
        return {
            "name": self.name,
            "mode": self.cfg.mode,
            "bits": self.cfg.bits,
            "scale": self.cfg.scale,
            "clip": self.cfg.clip,
            "threshold": self.cfg.threshold,
            "num_calls": self.num_calls,
            "avg_activation_mse": self.total_mse / n,
            f"avg_{rate_name}": self.total_rate / n,
            "note": "Input activation is stored as integer q, then dequantized at this PyTorch module boundary.",
        }


def module_parent(root: nn.Module, name: str):
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def target_modules(model: nn.Module, kinds: Iterable[str], include: Optional[str], exclude_prefixes: Iterable[str]):
    kind_set = set(kinds)
    excluded = tuple(x for x in exclude_prefixes if x)
    for name, module in model.named_modules():
        if not name:
            continue
        if include and include not in name:
            continue
        if excluded:
            skip = False
            for item in excluded:
                if item.startswith("."):
                    skip = item in name
                else:
                    skip = name.startswith(item)
                if skip:
                    break
            if skip:
                continue
        if "conv1d" in kind_set and isinstance(module, nn.Conv1d):
            yield name, module
        elif "convtranspose1d" in kind_set and isinstance(module, nn.ConvTranspose1d):
            yield name, module
        elif "linear" in kind_set and isinstance(module, nn.Linear):
            yield name, module
        elif "ternary_qat" in kind_set and module.__class__.__name__ in {"TernaryQATLinear", "TernaryQATConv1d"}:
            yield name, module


def install_activation_wrappers(
    model: nn.Module,
    scales: Dict[str, dict],
    kinds: Iterable[str],
    include: Optional[str] = None,
    exclude_prefixes: Iterable[str] = (),
):
    installed = []
    for name, module in list(target_modules(model, kinds, include, exclude_prefixes)):
        if name not in scales:
            continue
        raw = scales[name]
        cfg = ActivationQuantConfig(
            mode=raw["mode"],
            bits=int(raw["bits"]),
            scale=float(raw["scale"]),
            clip=float(raw["clip"]),
            threshold=float(raw.get("threshold", 0.0)),
        )
        parent, child = module_parent(model, name)
        wrapper = ActivationQuantWrapper(module, cfg, name)
        setattr(parent, child, wrapper)
        installed.append(name)
    return installed


def collect_wrapper_summaries(model: nn.Module):
    rows = []
    for module in model.modules():
        if isinstance(module, ActivationQuantWrapper):
            rows.append(module.summary())
    return rows
