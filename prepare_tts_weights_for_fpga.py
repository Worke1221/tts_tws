#!/usr/bin/env python3
"""
prepare_tts_weights_for_fpga.py

Organize existing quantized TTS exports into the FPGA deployment folder layout
required by Appendix A:

    TTS_weights/
        FastSpeech2/
            embedding/
            encoder/
            variance_adaptor/
            decoder/
            mel_projection/
        HiFi-GAN/
            pre_conv/
            upsample_layers/
            mrf_blocks/
            final_conv/

What this script does
---------------------
1. Symlinks (or copies) existing FastSpeech2 ternary layer exports from
   `tts_ternary_hardware_package/fastspeech2_ternary_layers/` into the
   appropriate `TTS_weights/FastSpeech2/` sub-folder.
2. Exports missing / "protected" FastSpeech2 layers (phoneme embedding,
   pitch/energy embeddings, mel projection, LayerNorm) from a full checkpoint
   as raw FP32 .bin + metadata.
3. Symlinks (or copies) existing HiFi-GAN ternary resblock exports from
   `tts_ternary_hardware_package/hifigan_ternary_resblocks/` into
   `TTS_weights/HiFi-GAN/mrf_blocks/`.
4. Exports missing / "protected" HiFi-GAN layers (conv_pre, ups.*, conv_post)
   from a full HiFi-GAN checkpoint as raw FP32 .bin + metadata.
5. Writes a unified `TTS_weights/manifest.json` describing every layer.

Protected layers are kept in FP32 in this first pass.  They can be replaced by
INT8 packed exports later (see `export_hifigan_int_packed_weights.py` and the
FastSpeech2 PTQ scripts for that upgrade path).

Usage
-----
    python prepare_tts_weights_for_fpga.py \
        --fs2-ckpt fastspeech2_ternary_qat_mfa_sil_norm_pe.pth \
        --hifigan-ckpt /data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal.pth.tar \
        --hifigan-config /data/disk0/Home/worke/FastSpeech2/hifigan/config.json \
        --out-dir TTS_weights \
        --copy

If `--copy` is omitted, large exported files are symlinked to avoid duplication.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Paths / defaults
# ---------------------------------------------------------------------------
DEFAULT_FS2_TERNARY_DIR = Path("tts_ternary_hardware_package/fastspeech2_ternary_layers")
DEFAULT_HIFIGAN_TERNARY_DIR = Path("tts_ternary_hardware_package/hifigan_ternary_resblocks")
DEFAULT_HIFIGAN_CONFIG = Path("/data/disk0/Home/worke/FastSpeech2/hifigan/config.json")

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_torch_load(path: str | Path, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def sanitize(name: str) -> str:
    name = name.replace(".", "__")
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name)


def write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(os.path.abspath(src), os.path.abspath(dst))


def write_fp32_weight(weight: torch.Tensor, dst: Path) -> None:
    weight.detach().cpu().to(torch.float32).numpy().tofile(dst)


def write_fp32_bias(bias: Optional[torch.Tensor], dst: Path) -> None:
    if bias is None:
        return
    bias.detach().cpu().to(torch.float32).numpy().tofile(dst)


# ---------------------------------------------------------------------------
# FastSpeech2 loading
# ---------------------------------------------------------------------------


def load_fastspeech2_state(ckpt_path: str | Path) -> Dict[str, torch.Tensor]:
    ckpt = safe_torch_load(ckpt_path)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    return {k[7:] if k.startswith("module.") else k: v for k, v in state.items() if torch.is_tensor(v)}


# ---------------------------------------------------------------------------
# HiFi-GAN loading
# ---------------------------------------------------------------------------


class AttrDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def load_hifigan_generator(ckpt_path: str | Path, config_path: str | Path) -> nn.Module:
    hifigan_dir = str(Path(config_path).parent)
    if hifigan_dir not in sys.path:
        sys.path.insert(0, hifigan_dir)

    with open(config_path, "r", encoding="utf-8") as f:
        h = AttrDict(json.load(f))

    from models import Generator

    gen = Generator(h)
    ckpt = safe_torch_load(ckpt_path)
    state = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    gen.load_state_dict(state)
    gen.eval()
    return gen


# ---------------------------------------------------------------------------
# FastSpeech2 export
# ---------------------------------------------------------------------------


def map_fastspeech2_ternary_layers(
    src_dir: Path,
    out_dir: Path,
    copy: bool,
    manifest: List[Dict[str, Any]],
) -> None:
    """Symlink/copy existing ternary FS2 exports into TTS_weights/FastSpeech2."""
    if not src_dir.exists():
        print(f"[WARN] FastSpeech2 ternary source dir not found: {src_dir}")
        return

    for layer_dir in sorted(src_dir.iterdir()):
        if not layer_dir.is_dir():
            continue
        meta_path = layer_dir / "meta.json"
        if not meta_path.exists():
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        layer_name: str = meta.get("layer_name", layer_dir.name)

        # Decide sub-folder based on layer name
        if layer_name.startswith("encoder_layers"):
            sub = "encoder"
        elif layer_name.startswith("decoder_layers"):
            sub = "decoder"
        elif any(layer_name.startswith(p) for p in ("duration_predictor", "pitch_predictor", "energy_predictor")):
            sub = "variance_adaptor"
        elif layer_name in ("pitch_embed", "energy_embed"):
            sub = "variance_adaptor"
        else:
            sub = "encoder"

        dst_layer_dir = out_dir / "FastSpeech2" / sub / layer_dir.name
        ensure_dir(dst_layer_dir)

        for fname in ("q_packed.bin", "beta.npy", "bias.npy", "meta.json"):
            src = layer_dir / fname
            if src.exists():
                link_or_copy(src, dst_layer_dir / fname, copy)

        manifest.append(
            {
                "model": "FastSpeech2",
                "component": sub,
                "layer_name": layer_name,
                "safe_name": layer_dir.name,
                "precision": "ternary",
                "source_dir": str(layer_dir),
                "dest_dir": str(dst_layer_dir),
                "files": [f.name for f in dst_layer_dir.iterdir()],
            }
        )
        print(f"[FS2 ternary] {layer_name} -> {dst_layer_dir}")


def export_fastspeech2_protected_layers(
    ckpt_path: str | Path,
    out_dir: Path,
    manifest: List[Dict[str, Any]],
) -> None:
    """Export FP32 phoneme embedding, pitch/energy embeddings, mel_proj, LayerNorm."""
    state = load_fastspeech2_state(ckpt_path)

    protected_modules: List[Tuple[str, str, str]] = [
        ("phoneme_emb", "embedding", "phoneme_embedding"),
        ("pitch_embed", "variance_adaptor", "pitch_embed"),
        ("energy_embed", "variance_adaptor", "energy_embed"),
        ("mel_proj", "mel_projection", "mel_proj"),
    ]

    for module_name, sub, safe_name in protected_modules:
        weight_key = f"{module_name}.weight"
        bias_key = f"{module_name}.bias"
        if weight_key not in state:
            print(f"[WARN] Missing key in FS2 checkpoint: {weight_key}")
            continue

        layer_dir = out_dir / "FastSpeech2" / sub / safe_name
        ensure_dir(layer_dir)

        files = []
        state[weight_key].detach().cpu().to(torch.float32).numpy().tofile(layer_dir / "weight.bin")
        files.append("weight.bin")

        has_bias = bias_key in state
        if has_bias:
            state[bias_key].detach().cpu().to(torch.float32).numpy().tofile(layer_dir / "bias.bin")
            files.append("bias.bin")

        meta: Dict[str, Any] = {
            "layer_name": module_name,
            "safe_name": safe_name,
            "component": sub,
            "precision": "fp32_protected",
            "shape": list(state[weight_key].shape),
            "dtype": "float32",
            "files": files,
            "has_bias": has_bias,
        }
        write_json(layer_dir / "meta.json", meta)

        manifest.append(
            {
                "model": "FastSpeech2",
                "component": sub,
                "layer_name": module_name,
                "safe_name": safe_name,
                "precision": "fp32_protected",
                "dest_dir": str(layer_dir),
                "files": files + ["meta.json"],
            }
        )
        print(f"[FS2 protected] {module_name} -> {layer_dir}")

    # LayerNorm parameters: export as combined gamma+beta .bin for each norm
    layernorm_keys = [k for k in state.keys() if "norm" in k and (k.endswith(".weight") or k.endswith(".bias"))]
    norm_groups: Dict[str, Dict[str, torch.Tensor]] = {}
    for k in layernorm_keys:
        prefix = k[: -len(".weight")] if k.endswith(".weight") else k[: -len(".bias")]
        field = "weight" if k.endswith(".weight") else "bias"
        norm_groups.setdefault(prefix, {})[field] = state[k]

    for prefix, params in sorted(norm_groups.items()):
        sub = "encoder" if prefix.startswith("encoder_layers") else "decoder" if prefix.startswith("decoder_layers") else "variance_adaptor"
        safe_name = sanitize(prefix)
        layer_dir = out_dir / "FastSpeech2" / sub / safe_name
        ensure_dir(layer_dir)

        gamma = params.get("weight")
        beta = params.get("bias")
        if gamma is not None:
            gamma.detach().cpu().to(torch.float32).numpy().tofile(layer_dir / "gamma.bin")
        if beta is not None:
            beta.detach().cpu().to(torch.float32).numpy().tofile(layer_dir / "beta.bin")

        meta = {
            "layer_name": prefix,
            "safe_name": safe_name,
            "component": sub,
            "precision": "fp32_protected",
            "shape": list(gamma.shape) if gamma is not None else list(beta.shape),
            "dtype": "float32",
            "files": ["gamma.bin", "beta.bin"],
        }
        write_json(layer_dir / "meta.json", meta)

        manifest.append(
            {
                "model": "FastSpeech2",
                "component": sub,
                "layer_name": prefix,
                "safe_name": safe_name,
                "precision": "fp32_protected",
                "dest_dir": str(layer_dir),
                "files": meta["files"],
            }
        )
        print(f"[FS2 layernorm] {prefix} -> {layer_dir}")


# ---------------------------------------------------------------------------
# HiFi-GAN export
# ---------------------------------------------------------------------------


def map_hifigan_ternary_resblocks(
    src_dir: Path,
    out_dir: Path,
    copy: bool,
    manifest: List[Dict[str, Any]],
) -> None:
    """Symlink/copy existing ternary HiFi-GAN resblock exports into mrf_blocks/."""
    if not src_dir.exists():
        print(f"[WARN] HiFi-GAN ternary source dir not found: {src_dir}")
        return

    for layer_dir in sorted(src_dir.iterdir()):
        if not layer_dir.is_dir():
            continue
        meta_path = layer_dir / "meta.json"
        if not meta_path.exists():
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        layer_name = meta.get("layer_name", layer_dir.name)
        dst_layer_dir = out_dir / "HiFi-GAN" / "mrf_blocks" / layer_dir.name
        ensure_dir(dst_layer_dir)

        for fname in ("q_packed.bin", "beta.npy", "bias.npy", "meta.json"):
            src = layer_dir / fname
            if src.exists():
                link_or_copy(src, dst_layer_dir / fname, copy)

        manifest.append(
            {
                "model": "HiFi-GAN",
                "component": "mrf_blocks",
                "layer_name": layer_name,
                "safe_name": layer_dir.name,
                "precision": "ternary",
                "source_dir": str(layer_dir),
                "dest_dir": str(dst_layer_dir),
                "files": [f.name for f in dst_layer_dir.iterdir()],
            }
        )
        print(f"[HiFi-GAN ternary] {layer_name} -> {dst_layer_dir}")


def export_hifigan_protected_layers(
    ckpt_path: str | Path,
    config_path: str | Path,
    out_dir: Path,
    manifest: List[Dict[str, Any]],
) -> None:
    """Export FP32 conv_pre, ups.*, conv_post from a full HiFi-GAN checkpoint."""
    gen = load_hifigan_generator(ckpt_path, config_path)

    for name, module in gen.named_modules():
        if not any(name.startswith(p) for p in ("conv_pre", "ups.", "conv_post")):
            continue
        if not isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
            continue

        sub = (
            "pre_conv"
            if name.startswith("conv_pre")
            else "upsample_layers"
            if name.startswith("ups.")
            else "final_conv"
        )
        safe_name = sanitize(name)
        layer_dir = out_dir / "HiFi-GAN" / sub / safe_name
        ensure_dir(layer_dir)

        weight = module.weight.detach().cpu().to(torch.float32)
        bias = module.bias.detach().cpu().to(torch.float32) if module.bias is not None else None

        weight.numpy().tofile(layer_dir / "weight.bin")
        if bias is not None:
            bias.numpy().tofile(layer_dir / "bias.bin")

        meta: Dict[str, Any] = {
            "layer_name": name,
            "safe_name": safe_name,
            "component": sub,
            "precision": "fp32_protected",
            "op_type": type(module).__name__,
            "shape": list(module.weight.shape),
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
            "dilation": list(module.dilation),
            "groups": module.groups,
            "dtype": "float32",
            "has_bias": bias is not None,
        }
        write_json(layer_dir / "meta.json", meta)

        manifest.append(
            {
                "model": "HiFi-GAN",
                "component": sub,
                "layer_name": name,
                "safe_name": safe_name,
                "precision": "fp32_protected",
                "dest_dir": str(layer_dir),
                "files": ["weight.bin", "bias.bin"] if bias is not None else ["weight.bin"],
            }
        )
        print(f"[HiFi-GAN protected] {name} -> {layer_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare TTS_weights/ FPGA deployment folder.")
    parser.add_argument("--out-dir", type=Path, default=Path("TTS_weights"), help="Output root folder")
    parser.add_argument("--fs2-ternary-dir", type=Path, default=DEFAULT_FS2_TERNARY_DIR)
    parser.add_argument("--fs2-ckpt", type=Path, required=True, help="Full FastSpeech2 checkpoint")
    parser.add_argument("--hifigan-ternary-dir", type=Path, default=DEFAULT_HIFIGAN_TERNARY_DIR)
    parser.add_argument("--hifigan-ckpt", type=Path, required=True, help="Full HiFi-GAN checkpoint")
    parser.add_argument("--hifigan-config", type=Path, default=DEFAULT_HIFIGAN_CONFIG)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir

    # Create base layout
    for sub in [
        "FastSpeech2/embedding",
        "FastSpeech2/encoder",
        "FastSpeech2/variance_adaptor",
        "FastSpeech2/decoder",
        "FastSpeech2/mel_projection",
        "HiFi-GAN/pre_conv",
        "HiFi-GAN/upsample_layers",
        "HiFi-GAN/mrf_blocks",
        "HiFi-GAN/final_conv",
    ]:
        ensure_dir(out_dir / sub)

    manifest: List[Dict[str, Any]] = []

    print("\n=== FastSpeech2 ===")
    map_fastspeech2_ternary_layers(args.fs2_ternary_dir, out_dir, args.copy, manifest)
    export_fastspeech2_protected_layers(args.fs2_ckpt, out_dir, manifest)

    print("\n=== HiFi-GAN ===")
    map_hifigan_ternary_resblocks(args.hifigan_ternary_dir, out_dir, args.copy, manifest)
    export_hifigan_protected_layers(args.hifigan_ckpt, args.hifigan_config, out_dir, manifest)

    # Write manifest
    write_json(out_dir / "manifest.json", manifest)
    print(f"\n=== Manifest written: {out_dir / 'manifest.json'} ({len(manifest)} layers) ===")

    # Summary
    summary: Dict[str, Any] = {
        "out_dir": str(out_dir),
        "copy": args.copy,
        "total_layers": len(manifest),
        "by_model": {},
    }
    for item in manifest:
        model = item["model"]
        component = item["component"]
        summary["by_model"].setdefault(model, {}).setdefault(component, 0)
        summary["by_model"][model][component] += 1
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
