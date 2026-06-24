#!/usr/bin/env python3
"""
Vocoder layer-group sensitivity analysis for an existing HiFi-GAN generator.

Purpose
-------
This script loads your working FP32 HiFi-GAN generator using the SAME loader
logic that already exists in your mel_to_wav.py, then performs inference-time
weight quantization experiments for selected layer groups:

  - pre_conv
  - upsample
  - resblocks
  - post_conv
  - all_except_post

It reports how much waveform quality changes relative to the original FP32
generator by measuring:
  - waveform L1 / MSE against FP32 generator output
  - mel L1 against FP32 generator output
  - optional STFT magnitude L1

This is a first diagnostic step. It does NOT train anything.

Important integration note
--------------------------
Because each HiFi-GAN repository names its generator loader differently,
this script tries several import patterns. If auto-detection fails, edit ONLY
the function `load_hifigan_generator()` below and copy the same loading logic
from your already-working mel_to_wav.py.

Expected inputs
---------------
1) HiFi-GAN generator checkpoint
2) HiFi-GAN config JSON
3) A directory of saved mel .pt files. Each .pt may be:
   - a Tensor directly
   - a dict with key mel_gt, mel_pred, mel, or spectrogram

Example
-------
python vocoder_quant_sensitivity.py \
  --generator_ckpt /tmp/worke/tts/checkpoints/generator_universal.pth.tar \
  --config_json /tmp/worke/tts/checkpoints/config.json \
  --mel_dir vocoder_mel_exports/fp32 \
  --output_csv results/vocoder_sensitivity_report.csv \
  --max_files 30
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def device_from_arg(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_json(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_torch_load(path: str | Path, map_location: str | torch.device = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def find_mel_files(mel_dir: Path, max_files: int) -> List[Path]:
    if not mel_dir.is_dir():
        raise FileNotFoundError(f"mel_dir does not exist or is not a directory: {mel_dir}")
    if max_files < 0:
        raise ValueError("--max_files must be >= 0")
    files = sorted(path for path in mel_dir.rglob("*") if path.suffix.lower() in {".pt", ".pth"})
    if max_files > 0:
        files = files[:max_files]
    return files


def extract_mel_tensor(obj, preferred_key: str = "auto") -> torch.Tensor:
    """
    Supports:
      - Tensor directly
      - dict with one of common keys
    Returns [B, n_mels, T].
    """
    if torch.is_tensor(obj):
        mel = obj
    elif isinstance(obj, dict):
        candidate_keys = []
        if preferred_key != "auto":
            candidate_keys.append(preferred_key)
        candidate_keys += ["mel_pred", "mel_gt", "mel", "spectrogram", "spec"]
        mel = None
        for k in candidate_keys:
            if k in obj and torch.is_tensor(obj[k]):
                mel = obj[k]
                break
        if mel is None:
            tensor_items = [(k, v) for k, v in obj.items() if torch.is_tensor(v)]
            if len(tensor_items) == 1:
                mel = tensor_items[0][1]
            else:
                raise KeyError(
                    f"Could not find mel tensor. Available tensor keys: {[k for k, _ in tensor_items]}"
                )
    else:
        raise TypeError(f"Unsupported mel file object type: {type(obj)}")

    # Normalize shape to [B, n_mels, T]
    if mel.ndim == 2:
        # [T, n_mels] or [n_mels, T]
        if mel.shape[0] == 80:
            mel = mel.unsqueeze(0)
        elif mel.shape[1] == 80:
            mel = mel.transpose(0, 1).unsqueeze(0)
        else:
            raise ValueError(f"2D mel does not appear to contain 80 mel bins: {tuple(mel.shape)}")
    elif mel.ndim == 3:
        # [B,T,80] -> [B,80,T]
        if mel.shape[-1] == 80 and mel.shape[1] != 80:
            mel = mel.transpose(1, 2)
        elif mel.shape[1] == 80:
            pass
        else:
            raise ValueError(f"3D mel does not appear to contain 80 mel bins: {tuple(mel.shape)}")
    else:
        raise ValueError(f"Expected mel rank 2 or 3, got rank {mel.ndim}: {tuple(mel.shape)}")

    return mel.float()


# ---------------------------------------------------------------------
# HiFi-GAN loading
# ---------------------------------------------------------------------

def _try_build_generator_from_common_modules(config_dict: Dict) -> Optional[nn.Module]:
    """
    Attempts common local module names used by HiFi-GAN implementations.
    Returns None if no compatible module is found.
    """
    class AttrDict(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__

    h = AttrDict(config_dict)

    candidates = [
        ("models", "Generator"),
        ("hifigan.models", "Generator"),
        ("vocoder.models", "Generator"),
        ("hifi_gan.models", "Generator"),
    ]

    for mod_name, cls_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            Generator = getattr(mod, cls_name)
            gen = Generator(h)
            return gen
        except Exception:
            continue
    return None


def load_hifigan_generator(
    generator_ckpt: str | Path,
    config_json: str | Path,
    device: torch.device,
    hifigan_dir: str = "",
) -> nn.Module:
    """
    Auto-load a HiFi-GAN generator.

    If this fails in your repository:
      1) Open your working mel_to_wav.py
      2) Copy its generator construction + checkpoint loading here
      3) Keep the rest of the script unchanged
    """
    if hifigan_dir:
        hifigan_path = Path(hifigan_dir)
        if not hifigan_path.is_dir():
            raise FileNotFoundError(f"hifigan_dir does not exist or is not a directory: {hifigan_path}")
        sys.path.insert(0, str(hifigan_path))

    config_dict = load_json(config_json)
    generator = _try_build_generator_from_common_modules(config_dict)
    if generator is None:
        raise ImportError(
            "Could not auto-import HiFi-GAN Generator. "
            "Pass --hifigan_dir pointing to the HiFi-GAN source directory, "
            "or edit load_hifigan_generator() using your working mel_to_wav.py."
        )

    ckpt = safe_torch_load(generator_ckpt, map_location="cpu")
    state_dict = None

    if isinstance(ckpt, dict):
        for key in ("generator", "state_dict", "model", "net_g"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state_dict = ckpt[key]
                break
        if state_dict is None and all(isinstance(k, str) for k in ckpt.keys()):
            # Sometimes checkpoint is already a pure state dict
            if any(k.startswith(("conv_pre", "ups", "resblocks", "conv_post")) for k in ckpt.keys()):
                state_dict = ckpt
    if state_dict is None:
        raise KeyError(
            "Could not find generator weights in checkpoint. "
            "Expected keys like generator/state_dict/model/net_g."
        )

    # Remove 'module.' prefix if present.
    cleaned = {}
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v

    missing, unexpected = generator.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"[WARN] Missing keys while loading generator: {missing[:10]} ...")
    if unexpected:
        print(f"[WARN] Unexpected keys while loading generator: {unexpected[:10]} ...")

    generator.to(device).eval()
    if hasattr(generator, "remove_weight_norm"):
        try:
            generator.remove_weight_norm()
        except Exception as e:
            print(f"[WARN] remove_weight_norm() failed or was already removed: {e}")
    return generator


# ---------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------

def fake_weight_quantize_symmetric(w: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Inference-time symmetric per-tensor fake quantization.
    bits=8 or bits=4 recommended for sensitivity screening.
    """
    if bits >= 32:
        return w
    if bits < 2:
        raise ValueError("Use bits >= 2 for symmetric integer fake quantization here.")
    qmax = (2 ** (bits - 1)) - 1
    max_abs = w.detach().abs().max()
    if max_abs <= 0:
        return w.clone()
    scale = max_abs / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale


def quantize_module_weights_inplace(module: nn.Module, bits: int) -> None:
    """
    Applies fake symmetric quantization to Conv1d / ConvTranspose1d / Linear weights.
    """
    for sub in module.modules():
        if isinstance(sub, (nn.Conv1d, nn.ConvTranspose1d, nn.Linear)):
            with torch.no_grad():
                sub.weight.copy_(fake_weight_quantize_symmetric(sub.weight, bits))


def clone_model(model: nn.Module) -> nn.Module:
    import copy
    cloned = copy.deepcopy(model)
    cloned.eval()
    return cloned


def named_layer_group_modules(generator: nn.Module) -> Dict[str, List[nn.Module]]:
    """
    Tries to group common HiFi-GAN modules:
      conv_pre, ups, resblocks, conv_post
    """
    groups: Dict[str, List[nn.Module]] = {
        "pre_conv": [],
        "upsample": [],
        "resblocks": [],
        "post_conv": [],
    }

    if hasattr(generator, "conv_pre"):
        groups["pre_conv"].append(generator.conv_pre)
    if hasattr(generator, "ups"):
        groups["upsample"].extend(list(generator.ups))
    if hasattr(generator, "resblocks"):
        groups["resblocks"].extend(list(generator.resblocks))
    if hasattr(generator, "conv_post"):
        groups["post_conv"].append(generator.conv_post)

    # Fallback by names
    if not any(groups.values()):
        for name, module in generator.named_modules():
            lname = name.lower()
            if "conv_pre" in lname:
                groups["pre_conv"].append(module)
            elif "conv_post" in lname:
                groups["post_conv"].append(module)
            elif ".ups" in lname or lname.startswith("ups"):
                groups["upsample"].append(module)
            elif "resblock" in lname or "resblocks" in lname:
                groups["resblocks"].append(module)

    return groups


def build_quantized_variant(
    fp32_generator: nn.Module,
    group_name: str,
    bits: int,
) -> nn.Module:
    gen = clone_model(fp32_generator)
    groups = named_layer_group_modules(gen)

    if group_name == "all_except_post":
        targets = groups["pre_conv"] + groups["upsample"] + groups["resblocks"]
    else:
        if group_name not in groups:
            raise KeyError(f"Unknown group '{group_name}'. Valid groups: {list(groups)} + all_except_post")
        targets = groups[group_name]

    if not targets:
        raise RuntimeError(
            f"No modules found for group '{group_name}'. "
            "Check your generator naming or edit named_layer_group_modules()."
        )

    for target in targets:
        quantize_module_weights_inplace(target, bits)

    gen.eval()
    return gen


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def waveform_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = min(a.shape[-1], b.shape[-1])
    return F.l1_loss(a[..., :n], b[..., :n])


def waveform_mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n = min(a.shape[-1], b.shape[-1])
    return F.mse_loss(a[..., :n], b[..., :n])


def stft_mag_l1(
    a: torch.Tensor,
    b: torch.Tensor,
    n_fft: int = 1024,
    hop: int = 256,
    win: int = 1024,
) -> torch.Tensor:
    n = min(a.shape[-1], b.shape[-1])
    a = a[..., :n].squeeze(1)
    b = b[..., :n].squeeze(1)
    window = torch.hann_window(win, device=a.device)
    A = torch.stft(a, n_fft=n_fft, hop_length=hop, win_length=win,
                   window=window, return_complex=True)
    B = torch.stft(b, n_fft=n_fft, hop_length=hop, win_length=win,
                   window=window, return_complex=True)
    return F.l1_loss(A.abs(), B.abs())


def mel_spectrogram_from_waveform(
    wav: torch.Tensor,
    sample_rate: int = 22050,
    n_fft: int = 1024,
    hop_size: int = 256,
    win_size: int = 1024,
    n_mels: int = 80,
    fmin: int = 0,
    fmax: Optional[int] = 8000,
) -> Optional[torch.Tensor]:
    """
    Uses torchaudio when available. Returns None if torchaudio is not installed.
    """
    try:
        import torchaudio
    except Exception:
        return None

    if wav.ndim == 3:
        wav = wav.squeeze(1)
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_size,
        hop_length=hop_size,
        f_min=fmin,
        f_max=fmax,
        n_mels=n_mels,
        power=1.0,
        normalized=False,
    ).to(wav.device)
    mel = transform(wav)
    mel = torch.log(torch.clamp(mel, min=1e-5))
    return mel


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

@torch.inference_mode()
def run_sensitivity(args: argparse.Namespace) -> None:
    device = device_from_arg(args.device)
    fp32_gen = load_hifigan_generator(args.generator_ckpt, args.config_json, device, args.hifigan_dir)

    mel_files = find_mel_files(Path(args.mel_dir), args.max_files)
    if not mel_files:
        raise FileNotFoundError(f"No .pt/.pth mel files found in {args.mel_dir}")

    experiments: List[Tuple[str, int]] = []
    for group in args.groups:
        for bits in args.bits:
            experiments.append((group, bits))

    rows: List[Dict[str, float | str | int]] = []

    # Reload one fresh HiFi-GAN generator per quantization experiment.
    # This avoids copy.deepcopy(), which fails after HiFi-GAN weight-norm removal.
    for group, bits in experiments:
        print(f"[INFO] Building quantized variant group={group}, bits={bits}")

        gen_q = load_hifigan_generator(
            args.generator_ckpt,
            args.config_json,
            device,
            args.hifigan_dir,
        )

        groups = named_layer_group_modules(gen_q)

        if group == "all_except_post":
            targets = (
                groups["pre_conv"]
                + groups["upsample"]
                + groups["resblocks"]
            )
        else:
            if group not in groups:
                raise KeyError(
                    f"Unknown group '{group}'. "
                    f"Valid groups: {list(groups)} + all_except_post"
                )
            targets = groups[group]

        if not targets:
            raise RuntimeError(
                f"No modules found for group '{group}'. "
                "Check the HiFi-GAN module names."
            )

        for target in targets:
            quantize_module_weights_inplace(target, bits)

        gen_q.eval()
        accum = {
            "n": 0,
            "wav_l1": 0.0,
            "wav_mse": 0.0,
            "stft_l1": 0.0,
            "mel_l1": 0.0,
            "mel_count": 0,
        }

        for mel_path in mel_files:
            mel_obj = safe_torch_load(mel_path, map_location="cpu")
            mel = extract_mel_tensor(mel_obj, preferred_key=args.mel_key).to(device)

            wav_ref = fp32_gen(mel)
            wav_q = gen_q(mel)

            accum["n"] += 1
            accum["wav_l1"] += float(waveform_l1(wav_q, wav_ref).item())
            accum["wav_mse"] += float(waveform_mse(wav_q, wav_ref).item())

            if args.compute_stft:
                accum["stft_l1"] += float(stft_mag_l1(wav_q, wav_ref).item())

            if args.compute_mel:
                mel_ref = mel_spectrogram_from_waveform(
                    wav_ref, sample_rate=args.sample_rate, fmax=args.fmax
                )
                mel_q = mel_spectrogram_from_waveform(
                    wav_q, sample_rate=args.sample_rate, fmax=args.fmax
                )
                if mel_ref is not None and mel_q is not None:
                    t = min(mel_ref.shape[-1], mel_q.shape[-1])
                    accum["mel_l1"] += float(F.l1_loss(mel_q[..., :t], mel_ref[..., :t]).item())
                    accum["mel_count"] += 1

        n = max(int(accum["n"]), 1)
        mel_count = max(int(accum["mel_count"]), 1)
        row = {
            "group": group,
            "bits": bits,
            "num_mels": n,
            "wav_l1_vs_fp32": accum["wav_l1"] / n,
            "wav_mse_vs_fp32": accum["wav_mse"] / n,
            "stft_mag_l1_vs_fp32": (accum["stft_l1"] / n) if args.compute_stft else "",
            "mel_l1_vs_fp32_wav": (accum["mel_l1"] / mel_count) if args.compute_mel and accum["mel_count"] > 0 else "",
        }
        rows.append(row)
        print("[RESULT]", row)

        del gen_q
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output_csv = Path(args.output_csv)
    ensure_dir(output_csv)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] Saved sensitivity report: {output_csv}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HiFi-GAN quantization sensitivity analysis")
    p.add_argument("--generator_ckpt", type=str, required=True)
    p.add_argument("--config_json", type=str, required=True)
    p.add_argument("--hifigan_dir", type=str, default="", help="Optional path to HiFi-GAN source directory")
    p.add_argument("--mel_dir", type=str, required=True)
    p.add_argument("--mel_key", type=str, default="auto")
    p.add_argument("--output_csv", type=str, default="results/vocoder_sensitivity_report.csv")
    p.add_argument("--max_files", type=int, default=30)
    p.add_argument("--groups", nargs="+",
                   default=["pre_conv", "upsample", "resblocks", "post_conv", "all_except_post"])
    p.add_argument("--bits", nargs="+", type=int, default=[8, 4])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--compute_stft", action="store_true")
    p.add_argument("--compute_mel", action="store_true")
    p.add_argument("--sample_rate", type=int, default=22050)
    p.add_argument("--fmax", type=int, default=8000)
    args = p.parse_args()
    bad_bits = [bits for bits in args.bits if bits < 2]
    if bad_bits:
        p.error(f"--bits values must be >= 2, got {bad_bits}")
    return args


if __name__ == "__main__":
    run_sensitivity(parse_args())
