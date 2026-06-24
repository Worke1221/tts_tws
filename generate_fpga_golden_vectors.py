#!/usr/bin/env python3
"""
generate_fpga_golden_vectors.py

Generate per-operator golden test vectors for the FastSpeech2 + HiFi-GAN
FPGA deployment flow (Appendix A Stage 2).

For every operator in TTS_weights/manifest.json this script:
    1. Runs one forward pass on a representative input.
    2. Records the input tensor and golden output tensor seen by that operator.
    3. Writes hardware-readable .bin files plus metadata .json:
        - input.bin
        - output.bin
        - weight.bin  (unpacked ternary / FP32)
        - scale.npy   (beta/alpha for quantized layers)
        - bias.npy    (if present)
        - meta.json

Outputs
-------
    FPGA_demo_TTS/test_data/
        FastSpeech2/
            embedding/phoneme_embedding/{input.bin, output.bin, weight.bin, meta.json}
            encoder/encoder_layers__0__attn__out_proj/{input.bin, output.bin, ...}
            ...
        HiFi-GAN/
            pre_conv/conv_pre/{input.bin, output.bin, ...}
            ...

Usage
-----
    # Synthetic inputs (short phoneme sequence + short mel)
    python generate_fpga_golden_vectors.py \
        --fs2-ckpt fastspeech2_ternary_qat_mfa_sil_norm_pe.pth \
        --hifigan-ckpt /data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal.pth.tar \
        --hifigan-config /data/disk0/Home/worke/FastSpeech2/hifigan/config.json \
        --tts-weights TTS_weights \
        --out-dir FPGA_demo_TTS/test_data

    # Real mel sample for HiFi-GAN
    python generate_fpga_golden_vectors.py ... --mel-path vocoder_mel_exports/fp32/sample.pt

The script deliberately uses a short mel (default T=64 frames) so the golden
vectors stay small and FPGA simulation stays fast.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add hifigan dir for Generator import
DEFAULT_HIFIGAN_DIR = Path("/data/disk0/Home/worke/FastSpeech2/hifigan")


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


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).contiguous().numpy()


def save_tensor(t: torch.Tensor, path: Path) -> None:
    tensor_to_numpy(t).tofile(path)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


class AttrDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def load_fastspeech2_ternary(ckpt_path: str | Path, device: torch.device) -> nn.Module:
    sys.path.insert(0, str(Path(__file__).parent))
    from ternary_weight_indexing import rebuild_ternary_model_from_checkpoint

    model, ckpt, config, replaced = rebuild_ternary_model_from_checkpoint(str(ckpt_path))
    model.to(device)
    model.eval()
    print(f"[FS2] Loaded ternary model; replaced {len(replaced)} layers.")
    return model, config


def load_hifigan_generator(ckpt_path: str | Path, config_path: str | Path, device: torch.device) -> nn.Module:
    hifigan_dir = Path(config_path).parent
    if str(hifigan_dir) not in sys.path:
        sys.path.insert(0, str(hifigan_dir))

    with open(config_path, "r", encoding="utf-8") as f:
        h = AttrDict(json.load(f))

    from models import Generator

    gen = Generator(h).to(device)
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    state = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    gen.load_state_dict(state)
    gen.eval()
    return gen, h


# ---------------------------------------------------------------------------
# Monkey-patch based activation recorder
# ---------------------------------------------------------------------------


class ActivationRecorder:
    """
    Temporarily monkey-patches the forward() of target modules to record
    their input/output tensors.  This works even for sub-modules inside
    PyTorch fused operators (e.g. MultiheadAttention.out_proj).
    """

    def __init__(self):
        self.inputs: Dict[str, torch.Tensor] = {}
        self.outputs: Dict[str, torch.Tensor] = {}
        self._original_forwards: Dict[str, Any] = {}
        self._patched_modules: Dict[str, nn.Module] = {}

    def wrap(self, root: nn.Module, name: str) -> None:
        module = _get_module(root, name)
        original_forward = module.forward
        self._original_forwards[name] = original_forward
        self._patched_modules[name] = module

        def recorded_forward(*args, **kwargs):
            inp = args[0] if args else None
            self.inputs[name] = inp.detach().clone() if torch.is_tensor(inp) else None
            out = original_forward(*args, **kwargs)
            self.outputs[name] = out.detach().clone() if torch.is_tensor(out) else None
            return out

        module.forward = recorded_forward

    def unwrap_all(self) -> None:
        for name, module in self._patched_modules.items():
            module.forward = self._original_forwards[name]


def _get_module(root: nn.Module, name: str) -> nn.Module:
    parts = name.split(".")
    module = root
    for part in parts:
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


# ---------------------------------------------------------------------------
# FastSpeech2 golden vectors
# ---------------------------------------------------------------------------


def build_fs2_input(config: Any, device: torch.device, text_len: int = 16) -> Dict[str, torch.Tensor]:
    # Use a non-trivial phoneme sequence. Vocab 0 is padding; use 1..vocab_size-1.
    vocab_size = getattr(config, "vocab_size", 72)
    text_ids = torch.randint(1, vocab_size, (1, text_len), device=device)
    text_mask = torch.ones_like(text_ids, dtype=torch.bool)
    text_pad_mask = torch.zeros_like(text_ids, dtype=torch.bool)
    return {
        "text_ids": text_ids,
        "text_mask": text_mask,
        "text_pad_mask": text_pad_mask,
    }


def _make_mha_forward(mha: nn.MultiheadAttention, recorder: ActivationRecorder, layer_name: str):
    """Return a forward that calls out_proj explicitly so the recorder can capture it."""
    import math

    def forward(query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None, average_attn_weights=True, is_causal=False):
        # Simplified self-attention path matching FastSpeech2Variance usage.
        bsz, tgt_len, embed_dim = query.shape
        num_heads = mha.num_heads
        head_dim = embed_dim // num_heads

        qkv = F.linear(query, mha.in_proj_weight, mha.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=mha.dropout, training=mha.training)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)

        # Explicit call through out_proj triggers the recorder wrapper.
        output = mha.out_proj(attn_output)
        return output, None

    return forward


def _patch_mha_modules(model: nn.Module, recorder: ActivationRecorder, target_names: set) -> List[Tuple[str, Any]]:
    """Patch MultiheadAttention.forward so out_proj I/O can be recorded."""
    originals = []
    for name, module in model.named_modules():
        if name.endswith(".attn") and isinstance(module, nn.MultiheadAttention):
            out_name = name + ".out_proj"
            if out_name in target_names:
                originals.append((name, module.forward))
                module.forward = _make_mha_forward(module, recorder, name)
    return originals


def generate_fastspeech2_golden(
    ckpt_path: str | Path,
    manifest: List[Dict[str, Any]],
    out_dir: Path,
    text_len: int = 16,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_fastspeech2_ternary(ckpt_path, device)

    recorder = ActivationRecorder()
    target_names = {m["layer_name"] for m in manifest if m["model"] == "FastSpeech2"}

    # Patch MHA forward so out_proj is called explicitly and can be recorded.
    mha_originals = _patch_mha_modules(model, recorder, target_names)

    for name in target_names:
        try:
            recorder.wrap(model, name)
        except Exception as e:
            print(f"[WARN] Could not wrap FS2 layer {name}: {e}")

    inputs = build_fs2_input(config, device, text_len=text_len)
    with torch.no_grad():
        _ = model(
            inputs["text_ids"],
            text_mask=inputs["text_mask"],
            text_pad_mask=inputs["text_pad_mask"],
        )

    recorder.unwrap_all()

    # Restore original MultiheadAttention forward functions.
    for name, orig_forward in mha_originals:
        module = _get_module(model, name)
        module.forward = orig_forward

    # Also record phoneme embedding input/output explicitly
    emb_in = inputs["text_ids"]
    emb_out = model.phoneme_emb(emb_in)
    recorder.inputs["phoneme_emb"] = emb_in
    recorder.outputs["phoneme_emb"] = emb_out

    state = {k: v for k, v in model.state_dict().items()}

    for item in manifest:
        if item["model"] != "FastSpeech2":
            continue
        layer_name = item["layer_name"]
        component = item["component"]
        safe_name = item["safe_name"]
        layer_dir = out_dir / "FastSpeech2" / component / safe_name
        ensure_dir(layer_dir)

        meta: Dict[str, Any] = {
            "layer_name": layer_name,
            "component": component,
            "safe_name": safe_name,
            "precision": item.get("precision", "unknown"),
        }

        # Activation golden
        if layer_name in recorder.inputs and layer_name in recorder.outputs:
            save_tensor(recorder.inputs[layer_name], layer_dir / "input.bin")
            save_tensor(recorder.outputs[layer_name], layer_dir / "output.bin")
            meta["input_shape"] = list(recorder.inputs[layer_name].shape)
            meta["output_shape"] = list(recorder.outputs[layer_name].shape)
            meta["has_golden_io"] = True
        else:
            meta["has_golden_io"] = False
            print(f"[WARN] No golden I/O for FS2 layer: {layer_name}")

        # Weight / scale / bias
        if item.get("precision") == "ternary":
            # ternary_weight_indexing can rebuild the unpacked ternary weight
            from ternary_weight_indexing import ternarize_weight

            weight_key = layer_name + ".weight_fp"
            weight_fp = state[weight_key]
            q, beta = ternarize_weight(weight_fp, per_channel=True)
            save_tensor(q.float(), layer_dir / "weight.bin")
            np.save(layer_dir / "scale.npy", beta.cpu().numpy().astype(np.float32))
            meta["weight_shape"] = list(q.shape)
            meta["scale_shape"] = list(beta.shape)
            meta["weight_dtype"] = "int8_ternary"
            if layer_name + ".bias" in state:
                np.save(layer_dir / "bias.npy", state[layer_name + ".bias"].cpu().numpy().astype(np.float32))
                meta["has_bias"] = True
            else:
                meta["has_bias"] = False
        else:
            # FP32 protected layer
            weight_key = layer_name + ".weight"
            bias_key = layer_name + ".bias"
            if weight_key in state:
                save_tensor(state[weight_key], layer_dir / "weight.bin")
                meta["weight_shape"] = list(state[weight_key].shape)
            if bias_key in state:
                save_tensor(state[bias_key], layer_dir / "bias.bin")
                meta["has_bias"] = True
            else:
                meta["has_bias"] = False

        write_json(layer_dir / "meta.json", meta)
        print(f"[FS2 golden] {layer_name} -> {layer_dir}")


# ---------------------------------------------------------------------------
# HiFi-GAN helpers
# ---------------------------------------------------------------------------


def effective_conv_weight_from_state(state: Dict[str, torch.Tensor], name: str) -> torch.Tensor:
    """Handle weight-normalized Conv1d/ConvTranspose1d weights."""
    g_key = f"{name}.weight_g"
    v_key = f"{name}.weight_v"
    w_key = f"{name}.weight"

    if g_key in state and v_key in state:
        weight_v = state[v_key].detach().float()
        weight_g = state[g_key].detach().float()
        reduce_dims = tuple(range(1, weight_v.ndim))
        norm = weight_v.norm(2, dim=reduce_dims, keepdim=True).clamp_min(1e-8)
        return weight_v * (weight_g / norm)
    return state[w_key].detach().float()


# ---------------------------------------------------------------------------
# HiFi-GAN golden vectors
# ---------------------------------------------------------------------------


def build_mel_input(h: Any, mel_path: Optional[str] = None, mel_frames: int = 64, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    if mel_path is not None:
        obj = safe_torch_load(mel_path, map_location="cpu")
        if isinstance(obj, dict):
            for key in ("mel", "mel_gt", "mel_pred", "spectrogram"):
                if key in obj and torch.is_tensor(obj[key]):
                    mel = obj[key]
                    break
            else:
                raise KeyError(f"No mel tensor in {mel_path}; keys={list(obj.keys())}")
        else:
            mel = obj
        mel = mel.float()
        # Force [1, 80, T]
        if mel.ndim == 2:
            mel = mel.unsqueeze(0) if mel.shape[0] == 80 else mel.transpose(0, 1).unsqueeze(0)
        elif mel.ndim == 3:
            if mel.shape[-1] == 80:
                mel = mel.transpose(1, 2)
        mel = mel[:, :80, :mel_frames]
        if mel.shape[-1] < mel_frames:
            mel = torch.nn.functional.pad(mel, (0, mel_frames - mel.shape[-1]))
        return mel.to(device)

    # Synthetic mel: normal random
    n_mels = getattr(h, "num_mels", 80)
    return torch.randn(1, n_mels, mel_frames, device=device)


def generate_hifigan_golden(
    ckpt_path: str | Path,
    config_path: str | Path,
    manifest: List[Dict[str, Any]],
    out_dir: Path,
    mel_path: Optional[str] = None,
    mel_frames: int = 64,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen, h = load_hifigan_generator(ckpt_path, config_path, device)

    recorder = ActivationRecorder()
    target_names = {m["layer_name"] for m in manifest if m["model"] == "HiFi-GAN"}

    for name in target_names:
        try:
            recorder.wrap(gen, name)
        except Exception as e:
            print(f"[WARN] Could not wrap HiFi-GAN layer {name}: {e}")

    mel = build_mel_input(h, mel_path=mel_path, mel_frames=mel_frames, device=device)
    with torch.no_grad():
        _ = gen(mel)

    recorder.unwrap_all()

    state = {k: v for k, v in gen.state_dict().items()}

    modules_by_name = {name: m for name, m in gen.named_modules()}

    for item in manifest:
        if item["model"] != "HiFi-GAN":
            continue
        layer_name = item["layer_name"]
        component = item["component"]
        safe_name = item["safe_name"]
        layer_dir = out_dir / "HiFi-GAN" / component / safe_name
        ensure_dir(layer_dir)

        module = modules_by_name.get(layer_name)
        meta: Dict[str, Any] = {
            "layer_name": layer_name,
            "component": component,
            "safe_name": safe_name,
            "precision": item.get("precision", "unknown"),
            "op_type": type(module).__name__ if module else "unknown",
        }

        if layer_name in recorder.inputs and layer_name in recorder.outputs:
            save_tensor(recorder.inputs[layer_name], layer_dir / "input.bin")
            save_tensor(recorder.outputs[layer_name], layer_dir / "output.bin")
            meta["input_shape"] = list(recorder.inputs[layer_name].shape)
            meta["output_shape"] = list(recorder.outputs[layer_name].shape)
            meta["has_golden_io"] = True
        else:
            meta["has_golden_io"] = False
            print(f"[WARN] No golden I/O for HiFi-GAN layer: {layer_name}")

        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
            meta["in_channels"] = module.in_channels
            meta["out_channels"] = module.out_channels
            meta["kernel_size"] = list(module.kernel_size)
            meta["stride"] = list(module.stride)
            meta["padding"] = list(module.padding)
            meta["dilation"] = list(module.dilation)
            meta["groups"] = module.groups

        bias_key = layer_name + ".bias"

        if item.get("precision") == "ternary":
            from ternary_weight_indexing import ternarize_weight

            weight_fp = effective_conv_weight_from_state(state, layer_name)
            q, beta = ternarize_weight(weight_fp, per_channel=True)
            save_tensor(q.float(), layer_dir / "weight.bin")
            np.save(layer_dir / "scale.npy", beta.cpu().numpy().astype(np.float32))
            meta["weight_shape"] = list(q.shape)
            meta["scale_shape"] = list(beta.shape)
            meta["weight_dtype"] = "int8_ternary"
        else:
            weight = effective_conv_weight_from_state(state, layer_name)
            save_tensor(weight, layer_dir / "weight.bin")
            meta["weight_shape"] = list(weight.shape)
            meta["weight_dtype"] = "float32"

        if bias_key in state and state[bias_key] is not None:
            save_tensor(state[bias_key], layer_dir / "bias.bin")
            meta["has_bias"] = True
        else:
            meta["has_bias"] = False

        write_json(layer_dir / "meta.json", meta)
        print(f"[HiFi-GAN golden] {layer_name} -> {layer_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate FPGA golden test vectors.")
    parser.add_argument("--fs2-ckpt", type=Path, required=True)
    parser.add_argument("--hifigan-ckpt", type=Path, required=True)
    parser.add_argument("--hifigan-config", type=Path, default=DEFAULT_HIFIGAN_DIR / "config.json")
    parser.add_argument("--tts-weights", type=Path, default=Path("TTS_weights"))
    parser.add_argument("--out-dir", type=Path, default=Path("FPGA_demo_TTS/test_data"))
    parser.add_argument("--mel-path", type=str, default=None, help="Optional real mel .pt file")
    parser.add_argument("--mel-frames", type=int, default=64)
    parser.add_argument("--text-len", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    with open(args.tts_weights / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print("\n=== FastSpeech2 golden vectors ===")
    generate_fastspeech2_golden(
        args.fs2_ckpt,
        manifest,
        args.out_dir,
        text_len=args.text_len,
    )

    print("\n=== HiFi-GAN golden vectors ===")
    generate_hifigan_golden(
        args.hifigan_ckpt,
        args.hifigan_config,
        manifest,
        args.out_dir,
        mel_path=args.mel_path,
        mel_frames=args.mel_frames,
    )

    print(f"\n=== Golden vectors written to {args.out_dir} ===")


if __name__ == "__main__":
    main()
