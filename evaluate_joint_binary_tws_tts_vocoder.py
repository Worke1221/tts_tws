#!/usr/bin/env python3
"""
Evaluate full TTS vocoder combinations using saved mel files.

This script focuses on the vocoder side while remaining compatible with your
existing acoustic-model pipeline.

It compares waveform outputs for:
  A) FP32 vocoder on FP32 acoustic mels
  B) FP32 vocoder on Binary/TWS acoustic mels
  C) Quantized Binary/TWS vocoder on FP32 acoustic mels
  D) Quantized Binary/TWS vocoder on Binary/TWS acoustic mels

Inputs
------
- directory of FP32 teacher acoustic-model mel bundles
- directory of Binary/TWS + KD acoustic-model mel bundles
- FP32 HiFi-GAN generator checkpoint + config
- Quantized Binary/TWS HiFi-GAN checkpoint + config

Recommended input directories from your existing project
--------------------------------------------------------
You likely already produce these with scripts like:
  export_fp32_teacher_pred.py
  export_mel_binary_tws.py

The script loads .pt/.pth mel bundles and extracts:
  - mel_pred first, or
  - mel_gt / mel / spectrogram if requested

Output
------
- CSV report containing RTF and pairwise waveform differences
- Optional WAV files for manual listening
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quant_layers_hifigan_binary_tws import replace_hifigan_layers_with_binary_tws


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def device_from_arg(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_torch_load(path: str | Path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def strip_module_prefix(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}


def extract_generator_state(ckpt: Dict) -> Dict[str, torch.Tensor]:
    for key in ("generator", "state_dict", "model", "net_g"):
        state = ckpt.get(key)
        if isinstance(state, dict):
            return strip_module_prefix(state)
    return strip_module_prefix(ckpt)


def find_mel_files(mel_dir: Path, max_files: int) -> List[Path]:
    if not mel_dir.is_dir():
        raise FileNotFoundError(f"mel_dir does not exist or is not a directory: {mel_dir}")
    if max_files < 0:
        raise ValueError("--max_files must be >= 0")
    files = sorted(path for path in mel_dir.rglob("*") if path.suffix.lower() in {".pt", ".pth"})
    if max_files > 0:
        files = files[:max_files]
    return files


def extract_mel_tensor(obj, preferred_key: str = "mel_pred") -> torch.Tensor:
    if torch.is_tensor(obj):
        mel = obj
    elif isinstance(obj, dict):
        candidates = []
        if preferred_key != "auto":
            candidates.append(preferred_key)
        candidates += ["mel_pred", "mel_gt", "mel", "spectrogram", "spec"]
        mel = None
        for k in candidates:
            if k in obj and torch.is_tensor(obj[k]):
                mel = obj[k]
                break
        if mel is None:
            tensor_items = [(k, v) for k, v in obj.items() if torch.is_tensor(v)]
            if len(tensor_items) == 1:
                mel = tensor_items[0][1]
            else:
                raise KeyError(f"Could not identify mel tensor. Tensor keys: {[k for k, _ in tensor_items]}")
    else:
        raise TypeError(f"Unsupported mel object type: {type(obj)}")

    if mel.ndim == 2:
        if mel.shape[0] == 80:
            mel = mel.unsqueeze(0)
        elif mel.shape[1] == 80:
            mel = mel.transpose(0, 1).unsqueeze(0)
        else:
            raise ValueError(f"Unexpected 2D mel shape: {tuple(mel.shape)}")
    elif mel.ndim == 3:
        if mel.shape[1] == 80:
            pass
        elif mel.shape[-1] == 80:
            mel = mel.transpose(1, 2)
        else:
            raise ValueError(f"Unexpected 3D mel shape: {tuple(mel.shape)}")
    else:
        raise ValueError(f"Expected rank-2 or rank-3 mel, got {tuple(mel.shape)}")
    return mel.float()


def align_waveforms(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n = min(a.shape[-1], b.shape[-1])
    return a[..., :n], b[..., :n]


def wav_l1(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = align_waveforms(a, b)
    return float(F.l1_loss(a, b).item())


def wav_mse(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = align_waveforms(a, b)
    return float(F.mse_loss(a, b).item())


def stft_mag_l1(
    a: torch.Tensor,
    b: torch.Tensor,
    n_fft: int = 1024,
    hop: int = 256,
    win: int = 1024,
) -> float:
    a, b = align_waveforms(a, b)
    a = a.squeeze(1)
    b = b.squeeze(1)
    window = torch.hann_window(win, device=a.device)
    A = torch.stft(a, n_fft=n_fft, hop_length=hop, win_length=win,
                   window=window, return_complex=True)
    B = torch.stft(b, n_fft=n_fft, hop_length=hop, win_length=win,
                   window=window, return_complex=True)
    return float(F.l1_loss(A.abs(), B.abs()).item())


def save_wav(path: Path, wav: torch.Tensor, sample_rate: int) -> None:
    ensure_dir(path.parent)
    arr = wav.detach().cpu().squeeze().numpy()
    arr = np.clip(arr, -1.0, 1.0)
    try:
        import soundfile as sf
        sf.write(str(path), arr, sample_rate)
    except Exception:
        try:
            import torchaudio
            torchaudio.save(str(path), torch.tensor(arr).view(1, -1), sample_rate)
        except Exception as e:
            print(f"[WARN] Could not save WAV {path}: {e}")


# ---------------------------------------------------------------------
# HiFi-GAN loading
# ---------------------------------------------------------------------

def _try_build_generator_from_common_modules(config_dict: Dict) -> Optional[nn.Module]:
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
            return Generator(h)
        except Exception:
            continue
    return None


def load_fp32_generator(
    ckpt_path: str,
    config_json: str,
    device: torch.device,
    remove_weight_norm: bool = True,
) -> nn.Module:
    gen = _try_build_generator_from_common_modules(load_json(config_json))
    if gen is None:
        raise ImportError("Could not auto-import HiFi-GAN Generator. Copy loader from mel_to_wav.py if necessary.")
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    state = None
    if isinstance(ckpt, dict):
        for key in ("generator", "state_dict", "model", "net_g"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
        if state is None and any(k.startswith(("conv_pre", "ups", "resblocks", "conv_post")) for k in ckpt.keys()):
            state = ckpt
    if state is None:
        raise KeyError("Could not find FP32 generator state dict.")
    state = strip_module_prefix(state)
    gen.load_state_dict(state, strict=False)
    gen.to(device).eval()
    if remove_weight_norm and hasattr(gen, "remove_weight_norm"):
        try:
            gen.remove_weight_norm()
        except Exception:
            pass
    return gen


def load_quant_generator(
    ckpt_path: str,
    config_json: str,
    replace_mode: str,
    alpha_init: str,
    device: torch.device,
    remove_weight_norm: bool = False,
) -> nn.Module:
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError("Expected quantized vocoder checkpoint dictionary.")
    ckpt_args = ckpt.get("args", {})
    remove_weight_norm = remove_weight_norm or bool(ckpt_args.get("remove_weight_norm", False))

    gen = _try_build_generator_from_common_modules(load_json(config_json))
    if gen is None:
        raise ImportError("Could not auto-import HiFi-GAN Generator. Copy loader from mel_to_wav.py if necessary.")

    if remove_weight_norm and hasattr(gen, "remove_weight_norm"):
        try:
            gen.remove_weight_norm()
        except Exception as e:
            print(f"[WARN] remove_weight_norm() failed or was already removed: {e}")

    replace_hifigan_layers_with_binary_tws(gen, mode=replace_mode, alpha_init=alpha_init, learnable_alpha=True)
    state = extract_generator_state(ckpt)
    gen.load_state_dict(state, strict=False)
    gen.to(device).eval()
    return gen


# ---------------------------------------------------------------------
# Pair matching
# ---------------------------------------------------------------------

def match_mel_files(fp32_dir: Path, tws_dir: Path, max_files: int) -> List[Tuple[Path, Path]]:
    fp32_files = find_mel_files(fp32_dir, max_files=0)
    tws_files = find_mel_files(tws_dir, max_files=0)
    fp_map = {p.name: p for p in fp32_files}
    tws_map = {p.name: p for p in tws_files}

    common = sorted(set(fp_map) & set(tws_map))
    pairs = [(fp_map[name], tws_map[name]) for name in common]
    if not pairs:
        # Fallback: pair sorted order
        n = min(len(fp32_files), len(tws_files))
        pairs = list(zip(fp32_files[:n], tws_files[:n]))

    if max_files > 0:
        pairs = pairs[:max_files]
    return pairs


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> None:
    device = device_from_arg(args.device)
    fp32_vocoder = load_fp32_generator(
        args.fp32_vocoder_ckpt,
        args.config_json,
        device,
        remove_weight_norm=not args.keep_fp32_weight_norm,
    )
    tws_vocoder = load_quant_generator(
        args.tws_vocoder_ckpt,
        args.config_json,
        args.replace_mode,
        args.alpha_init,
        device,
        remove_weight_norm=args.remove_tws_weight_norm,
    )

    pairs = match_mel_files(Path(args.fp32_mel_dir), Path(args.tws_mel_dir), args.max_files)
    if not pairs:
        raise FileNotFoundError("No mel file pairs found.")

    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)

    rows: List[Dict] = []
    total_audio_seconds = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    total_compute_seconds = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}

    for idx, (fp_mel_path, tws_mel_path) in enumerate(pairs):
        mel_fp = extract_mel_tensor(safe_torch_load(fp_mel_path), preferred_key=args.mel_key_fp32).to(device)
        mel_tws = extract_mel_tensor(safe_torch_load(tws_mel_path), preferred_key=args.mel_key_tws).to(device)

        # A: FP32 vocoder on FP32 acoustic mel
        t0 = time.perf_counter()
        wav_A = fp32_vocoder(mel_fp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tA = time.perf_counter() - t0

        # B: FP32 vocoder on TWS acoustic mel
        t0 = time.perf_counter()
        wav_B = fp32_vocoder(mel_tws)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tB = time.perf_counter() - t0

        # C: Quant vocoder on FP32 acoustic mel
        t0 = time.perf_counter()
        wav_C = tws_vocoder(mel_fp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tC = time.perf_counter() - t0

        # D: Quant vocoder on TWS acoustic mel
        t0 = time.perf_counter()
        wav_D = tws_vocoder(mel_tws)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tD = time.perf_counter() - t0

        # Estimate audio durations from output lengths
        dA = wav_A.shape[-1] / args.sample_rate
        dB = wav_B.shape[-1] / args.sample_rate
        dC = wav_C.shape[-1] / args.sample_rate
        dD = wav_D.shape[-1] / args.sample_rate
        for k, dur, comp in [("A", dA, tA), ("B", dB, tB), ("C", dC, tC), ("D", dD, tD)]:
            total_audio_seconds[k] += dur
            total_compute_seconds[k] += comp

        row = {
            "idx": idx,
            "fp32_mel_file": fp_mel_path.name,
            "tws_mel_file": tws_mel_path.name,
            "A_fp32voc_fp32mel_seconds": tA,
            "B_fp32voc_twsmel_seconds": tB,
            "C_twsvoc_fp32mel_seconds": tC,
            "D_twsvoc_twsmel_seconds": tD,
            "B_vs_A_wav_l1_acoustic_effect": wav_l1(wav_B, wav_A),
            "C_vs_A_wav_l1_vocoder_effect": wav_l1(wav_C, wav_A),
            "D_vs_A_wav_l1_joint_effect": wav_l1(wav_D, wav_A),
            "B_vs_A_wav_mse_acoustic_effect": wav_mse(wav_B, wav_A),
            "C_vs_A_wav_mse_vocoder_effect": wav_mse(wav_C, wav_A),
            "D_vs_A_wav_mse_joint_effect": wav_mse(wav_D, wav_A),
        }
        if args.compute_stft:
            row.update({
                "B_vs_A_stft_l1": stft_mag_l1(wav_B, wav_A),
                "C_vs_A_stft_l1": stft_mag_l1(wav_C, wav_A),
                "D_vs_A_stft_l1": stft_mag_l1(wav_D, wav_A),
            })

        rows.append(row)
        print("[EVAL]", row)

        if args.save_wavs:
            save_wav(out_dir / "wav_samples" / f"{idx:03d}_A_fp32voc_fp32mel.wav", wav_A, args.sample_rate)
            save_wav(out_dir / "wav_samples" / f"{idx:03d}_B_fp32voc_twsmel.wav", wav_B, args.sample_rate)
            save_wav(out_dir / "wav_samples" / f"{idx:03d}_C_twsvoc_fp32mel.wav", wav_C, args.sample_rate)
            save_wav(out_dir / "wav_samples" / f"{idx:03d}_D_twsvoc_twsmel.wav", wav_D, args.sample_rate)

    report_csv = out_dir / "joint_binary_tws_tts_vocoder_eval.csv"
    with open(report_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for key in ["A", "B", "C", "D"]:
        audio = max(total_audio_seconds[key], 1e-9)
        comp = total_compute_seconds[key]
        summary[f"{key}_total_compute_seconds"] = comp
        summary[f"{key}_total_audio_seconds"] = audio
        summary[f"{key}_RTF"] = comp / audio

    # Aggregate the key error metrics.
    for metric in [
        "B_vs_A_wav_l1_acoustic_effect",
        "C_vs_A_wav_l1_vocoder_effect",
        "D_vs_A_wav_l1_joint_effect",
        "B_vs_A_wav_mse_acoustic_effect",
        "C_vs_A_wav_mse_vocoder_effect",
        "D_vs_A_wav_mse_joint_effect",
    ]:
        summary[f"mean_{metric}"] = float(np.mean([r[metric] for r in rows]))

    if args.compute_stft:
        for metric in ["B_vs_A_stft_l1", "C_vs_A_stft_l1", "D_vs_A_stft_l1"]:
            summary[f"mean_{metric}"] = float(np.mean([r[metric] for r in rows]))

    summary_json = out_dir / "joint_binary_tws_tts_vocoder_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[DONE] CSV report: {report_csv}")
    print(f"[DONE] Summary:    {summary_json}")
    print("[SUMMARY]", json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate joint acoustic-vocoder Binary/TWS TTS combinations")
    p.add_argument("--fp32_mel_dir", type=str, required=True)
    p.add_argument("--tws_mel_dir", type=str, required=True)
    p.add_argument("--fp32_vocoder_ckpt", type=str, required=True)
    p.add_argument("--tws_vocoder_ckpt", type=str, required=True)
    p.add_argument("--config_json", type=str, required=True)
    p.add_argument("--replace_mode", type=str, default="resblocks",
                   choices=["resblocks", "all_conv1d_except_post", "all_conv1d", "ups_transpose", "resblocks_plus_ups"])
    p.add_argument("--alpha_init", type=str, default="mean_abs_half",
                   choices=["mean_abs_half", "mean_abs", "unit"])
    p.add_argument("--mel_key_fp32", type=str, default="mel_pred")
    p.add_argument("--mel_key_tws", type=str, default="mel_pred")
    p.add_argument("--output_dir", type=str, default="joint_binary_tws_vocoder_eval")
    p.add_argument("--max_files", type=int, default=30)
    p.add_argument("--sample_rate", type=int, default=22050)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--compute_stft", action="store_true")
    p.add_argument("--save_wavs", action="store_true")
    p.add_argument(
        "--keep_fp32_weight_norm",
        action="store_true",
        help="Do not call remove_weight_norm() on the FP32 vocoder before evaluation",
    )
    p.add_argument(
        "--remove_tws_weight_norm",
        action="store_true",
        help="Use if the quantized vocoder checkpoint was saved after weight norm removal",
    )
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
