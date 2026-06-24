#!/usr/bin/env python3
"""
06_prepare_real_tws_weight_tile_mem.py

Prepare a REAL Binary/TWS weight tile from a trained TTS checkpoint
(FastSpeech2 acoustic OR HiFi-GAN vocoder) for the existing RTL/Python
verification flow.

This version supports THREE checkpoint formats:

A) FastSpeech2 Binary/TWS KD format
-----------------------------------
    <layer>.b1_fp
    <layer>.b2_fp
    <layer>.beta
    <layer>.bias

Interpretation for current integer RTL tile:
    B1 bits      = sign(b1_fp)
    B2 bits      = sign(b2_fp)
    alpha1_float = 1.0
    alpha2_float = beta[row]
    bias_float   = bias[row]

B) Older/export-style Binary/TWS format
----------------------------------------
    <layer>.W_b1
    <layer>.W_b2
    <layer>.alpha1
    <layer>.alpha2
    <layer>.bias

C) HiFi-GAN Binary/TWS vocoder format
-------------------------------------
    <layer>.weight1_fp
    <layer>.weight2_fp
    <layer>.alpha1
    <layer>.alpha2
    <layer>.bias

Interpretation for current integer RTL tile:
    B1 bits      = sign(weight1_fp)
    B2 bits      = sign(weight2_fp)
    alpha1_float = alpha1
    alpha2_float = alpha2
    bias_float   = bias[row]

For Conv1d tensors:
    [out_channels, in_channels, kernel]
is flattened to:
    [out_channels, in_channels * kernel]

The script:
- lists Binary/TWS layer prefixes,
- extracts a small tile, default 4x8,
- creates an INT8 activation vector,
- computes the exact integer RTL expected output,
- writes .mem files for tb_tws_cim_tile_int8_file_driven.sv.

Important:
The current RTL tile is an integer prototype. Therefore alpha/beta and bias
are converted to integer coefficients for RTL-domain equivalence checking.
This proves:
    real TTS Binary/TWS weight information -> Python integer reference -> RTL match

It is not yet a bit-exact floating-point PyTorch layer comparison.

Examples
========

List FastSpeech2 layers:
python 06_prepare_real_tws_weight_tile_mem.py \
  --ckpt kd_results/checkpoints/fastspeech2_binary_tws_kd.pth \
  --list_layers

Prepare one FastSpeech2 tile:
python 06_prepare_real_tws_weight_tile_mem.py \
  --ckpt kd_results/checkpoints/fastspeech2_binary_tws_kd.pth \
  --layer_prefix encoder_layers.0.attn.out_proj \
  --row_start 0 \
  --col_start 0 \
  --rows 4 \
  --cols 8 \
  --act_mode random \
  --act_seed 20260518 \
  --out_dir generated_mem/real_fastspeech2_outproj_tile_r0c0_4x8

List HiFi-GAN vocoder layers:
python 06_prepare_real_tws_weight_tile_mem.py \
  --ckpt checkpoints_vocoder_tws_resblocks_final/hifigan_binary_tws_kd_best.pth \
  --list_layers

Prepare one HiFi-GAN vocoder tile:
python 06_prepare_real_tws_weight_tile_mem.py \
  --ckpt checkpoints_vocoder_tws_resblocks_final/hifigan_binary_tws_kd_best.pth \
  --layer_prefix resblocks.0.convs1.0 \
  --row_start 0 \
  --col_start 0 \
  --rows 4 \
  --cols 8 \
  --act_mode random \
  --act_seed 20260518 \
  --out_dir generated_mem/real_hifigan_resblocks0_convs1_0_tile_r0c0_4x8
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch


# =============================================================================
# General helpers
# =============================================================================

def safe_torch_load(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def find_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    """
    Accept common checkpoint layouts:
      ckpt["model"], ckpt["generator"], ckpt["state_dict"], ckpt["net_g"],
      or a raw state dict.
    """
    if isinstance(ckpt, dict):
        for key in ("model", "generator", "state_dict", "net_g"):
            value = ckpt.get(key)
            if isinstance(value, dict) and any(torch.is_tensor(v) for v in value.values()):
                return value

        if any(torch.is_tensor(v) for v in ckpt.values()):
            return ckpt

    raise KeyError(
        "Could not find a state_dict in checkpoint. "
        "Expected keys like model/generator/state_dict/net_g or a raw tensor dict."
    )


def normalize_state_dict_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Remove common DataParallel prefix 'module.'.
    """
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        nk = k[7:] if k.startswith("module.") else k
        out[nk] = v
    return out


def twos_hex(value: int, width: int) -> str:
    mask = (1 << width) - 1
    digits = (width + 3) // 4
    return f"{int(value) & mask:0{digits}x}"


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def signed_clip(values: np.ndarray, width: int, name: str) -> np.ndarray:
    lo = -(1 << (width - 1))
    hi = (1 << (width - 1)) - 1
    clipped = np.clip(values, lo, hi)
    if not np.array_equal(clipped, values):
        print(f"[WARN] {name} clipped to signed {width}-bit range [{lo}, {hi}]")
    return clipped.astype(np.int64)


def as_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


# =============================================================================
# Binary/TWS checkpoint format detection
# =============================================================================

def detect_tws_prefixes(state: Dict[str, torch.Tensor]) -> List[Tuple[str, str]]:
    """
    Return list of:
        (prefix, format_name)

    Supported formats:
      fp_beta:
        prefix.b1_fp, prefix.b2_fp
      w_alpha:
        prefix.W_b1, prefix.W_b2
      vocoder_weight_fp_alpha:
        prefix.weight1_fp, prefix.weight2_fp
    """
    found: List[Tuple[str, str]] = []

    # Format A: FastSpeech2 KD checkpoint
    for key in state.keys():
        if key.endswith(".b1_fp"):
            prefix = key[:-len(".b1_fp")]
            if prefix + ".b2_fp" in state:
                found.append((prefix, "fp_beta"))

    # Format B: older/export-like format
    for key in state.keys():
        if key.endswith(".W_b1"):
            prefix = key[:-len(".W_b1")]
            if prefix + ".W_b2" in state:
                found.append((prefix, "w_alpha"))

    # Format C: HiFi-GAN vocoder checkpoint
    for key in state.keys():
        if key.endswith(".weight1_fp"):
            prefix = key[:-len(".weight1_fp")]
            if prefix + ".weight2_fp" in state:
                found.append((prefix, "vocoder_weight_fp_alpha"))

    return sorted(set(found), key=lambda x: (x[0], x[1]))


def resolve_layer_format(
    state: Dict[str, torch.Tensor],
    prefix: str,
) -> Dict[str, Optional[str]]:
    """
    Resolve which checkpoint format this selected layer uses.
    """
    if prefix + ".b1_fp" in state and prefix + ".b2_fp" in state:
        return {
            "format": "fp_beta",
            "b1_key": prefix + ".b1_fp",
            "b2_key": prefix + ".b2_fp",
            "alpha1_key": None,
            "alpha2_key": prefix + ".beta",
            "bias_key": prefix + ".bias",
        }

    if prefix + ".W_b1" in state and prefix + ".W_b2" in state:
        return {
            "format": "w_alpha",
            "b1_key": prefix + ".W_b1",
            "b2_key": prefix + ".W_b2",
            "alpha1_key": prefix + ".alpha1",
            "alpha2_key": prefix + ".alpha2",
            "bias_key": prefix + ".bias",
        }

    if prefix + ".weight1_fp" in state and prefix + ".weight2_fp" in state:
        return {
            "format": "vocoder_weight_fp_alpha",
            "b1_key": prefix + ".weight1_fp",
            "b2_key": prefix + ".weight2_fp",
            "alpha1_key": prefix + ".alpha1",
            "alpha2_key": prefix + ".alpha2",
            "bias_key": prefix + ".bias",
        }

    raise KeyError(
        f"Could not resolve Binary/TWS format for layer prefix '{prefix}'. "
        "Use --list_layers to inspect available prefixes."
    )


# =============================================================================
# Binary/TWS tensor handling
# =============================================================================

def basis_to_bits(
    t: torch.Tensor,
    tensor_name: str,
    *,
    allow_sign_binarize: bool,
) -> np.ndarray:
    """
    Convert checkpoint basis tensor to RTL bit convention:
      bit 1 -> +activation
      bit 0 -> -activation

    Supports:
      - bool tensors
      - exact {0,1}
      - exact {-1,+1}
      - floating latent *_fp tensors, binarized by sign when allowed

    For floating latent *_fp tensors:
      arr >= 0 -> bit 1
      arr <  0 -> bit 0
    """
    arr = as_numpy(t)

    if arr.dtype == np.bool_:
        return arr.astype(np.int64)

    unique = set(np.unique(arr).tolist())

    if unique.issubset({0, 1, 0.0, 1.0}):
        return arr.astype(np.int64)

    if unique.issubset({-1, 1, -1.0, 1.0}):
        return (arr > 0).astype(np.int64)

    if allow_sign_binarize:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{tensor_name} contains non-finite values.")
        print(
            f"[INFO] Sign-binarizing latent basis tensor {tensor_name}: "
            "value >= 0 -> bit 1, value < 0 -> bit 0."
        )
        return (arr >= 0).astype(np.int64)

    raise ValueError(
        f"{tensor_name} is not binary 0/1 or sign -1/+1. "
        f"Unique values sample: {sorted(list(unique))[:20]}"
    )


def flatten_weight_if_needed(bits: np.ndarray) -> Tuple[np.ndarray, str, Tuple[int, ...]]:
    """
    Return 2D [rows, cols] matrix.
    - Linear: [out, in] stays unchanged.
    - Conv1d: [out, in, kernel] -> [out, in*kernel].
    """
    original_shape = tuple(int(x) for x in bits.shape)

    if bits.ndim == 2:
        return bits.astype(np.int64), "linear_2d", original_shape

    if bits.ndim == 3:
        out_ch, in_ch, kernel = bits.shape
        return (
            bits.reshape(out_ch, in_ch * kernel).astype(np.int64),
            "conv1d_flattened",
            original_shape,
        )

    raise ValueError(
        f"Unsupported binary basis shape {bits.shape}. "
        "Expected 2D Linear or 3D Conv1d basis tensor."
    )


def get_param_values(
    state: Dict[str, torch.Tensor],
    key: Optional[str],
    selected_rows: int,
    row_start: int,
    default_value: float,
) -> np.ndarray:
    """
    alpha1/alpha2/beta may be scalar or row-wise.
    bias may be vector or missing.
    """
    if key is None or key not in state:
        return np.full(selected_rows, default_value, dtype=np.float64)

    arr = as_numpy(state[key]).reshape(-1).astype(np.float64)

    if arr.size == 1:
        return np.full(selected_rows, float(arr[0]), dtype=np.float64)

    row_end = row_start + selected_rows
    if row_end > arr.size:
        raise IndexError(
            f"Parameter {key} has {arr.size} values; "
            f"cannot select rows {row_start}:{row_end}."
        )
    return arr[row_start:row_end].astype(np.float64)


# =============================================================================
# Activation construction
# =============================================================================

def build_activation(
    cols: int,
    mode: str,
    seed: int,
    explicit_values: Optional[str],
) -> np.ndarray:
    """
    Build signed INT8 activation vector for RTL.
    This can later be replaced with a real captured layer activation.
    """
    if explicit_values:
        vals = [int(x.strip()) for x in explicit_values.split(",") if x.strip()]
        if len(vals) != cols:
            raise ValueError(f"--act_values provides {len(vals)} values, but cols={cols}")
        arr = np.array(vals, dtype=np.int64)

    elif mode == "random":
        rng = np.random.default_rng(seed)
        arr = rng.integers(-16, 17, size=cols, dtype=np.int64)

    elif mode == "ramp":
        base = np.arange(cols, dtype=np.int64)
        arr = base - (cols // 2)

    elif mode == "reference8":
        if cols != 8:
            raise ValueError("--act_mode reference8 requires --cols 8")
        arr = np.array([1, 2, 3, 4, -1, -2, -3, -4], dtype=np.int64)

    else:
        raise ValueError(f"Unknown activation mode: {mode}")

    return signed_clip(arr, 8, "activation_int8")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--layer_prefix", type=str, default=None)
    parser.add_argument("--list_layers", action="store_true")

    parser.add_argument("--row_start", type=int, default=0)
    parser.add_argument("--col_start", type=int, default=0)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=8)

    parser.add_argument(
        "--act_mode",
        choices=["random", "ramp", "reference8"],
        default="random",
        help="INT8 activation source for RTL case.",
    )
    parser.add_argument("--act_seed", type=int, default=20260518)
    parser.add_argument(
        "--act_values",
        type=str,
        default=None,
        help="Optional comma-separated signed INT8 values; overrides --act_mode.",
    )

    # Integer coefficient scaling for the current integer RTL prototype.
    parser.add_argument(
        "--alpha_scale",
        type=float,
        default=1024.0,
        help="coefficient_int = round(coefficient_float * alpha_scale)",
    )
    parser.add_argument(
        "--bias_scale",
        type=float,
        default=1024.0,
        help="bias_int = round(bias_float * bias_scale)",
    )

    parser.add_argument("--act_w", type=int, default=8)
    parser.add_argument("--alpha_w", type=int, default=16)
    parser.add_argument("--bias_w", type=int, default=32)
    parser.add_argument("--out_w", type=int, default=48)

    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("generated_mem/real_tws_weight_tile_case"),
    )

    args = parser.parse_args()

    ckpt = safe_torch_load(args.ckpt)
    state = normalize_state_dict_keys(find_state_dict(ckpt))
    prefixes = detect_tws_prefixes(state)

    if args.list_layers:
        print("=" * 120)
        print("Binary/TWS layer prefixes available in checkpoint")
        print("=" * 120)
        for prefix, fmt in prefixes:
            resolved = resolve_layer_format(state, prefix)
            b1_key = str(resolved["b1_key"])
            w_shape = tuple(state[b1_key].shape)
            print(f"{prefix:<76} format={fmt:<26} shape={w_shape}")
        print("=" * 120)
        print(f"Total Binary/TWS prefixes: {len(prefixes)}")
        return

    if not args.layer_prefix:
        raise ValueError("Provide --layer_prefix, or use --list_layers first.")

    prefix = args.layer_prefix
    resolved = resolve_layer_format(state, prefix)

    fmt = str(resolved["format"])
    b1_key = str(resolved["b1_key"])
    b2_key = str(resolved["b2_key"])

    allow_sign_binarize = fmt in {"fp_beta", "vocoder_weight_fp_alpha"}

    b1_full_bits_raw = basis_to_bits(
        state[b1_key],
        b1_key,
        allow_sign_binarize=allow_sign_binarize,
    )
    b2_full_bits_raw = basis_to_bits(
        state[b2_key],
        b2_key,
        allow_sign_binarize=allow_sign_binarize,
    )

    b1_matrix, layer_kind, original_shape = flatten_weight_if_needed(b1_full_bits_raw)
    b2_matrix, layer_kind2, original_shape2 = flatten_weight_if_needed(b2_full_bits_raw)

    if layer_kind != layer_kind2 or original_shape != original_shape2:
        raise RuntimeError("B1/B2 shape handling mismatch.")

    total_rows, total_cols = b1_matrix.shape
    row_end = args.row_start + args.rows
    col_end = args.col_start + args.cols

    if row_end > total_rows or col_end > total_cols:
        raise IndexError(
            f"Requested tile rows {args.row_start}:{row_end}, "
            f"cols {args.col_start}:{col_end}, but flattened layer shape is "
            f"[{total_rows}, {total_cols}]."
        )

    b1_tile = b1_matrix[args.row_start:row_end, args.col_start:col_end].astype(np.int64)
    b2_tile = b2_matrix[args.row_start:row_end, args.col_start:col_end].astype(np.int64)

    # -------------------------------------------------------------------------
    # Resolve scaling coefficients from the actual checkpoint format
    # -------------------------------------------------------------------------
    if fmt == "fp_beta":
        # FastSpeech2 checkpoint:
        #   b1_fp, b2_fp, beta, bias
        alpha1_float = np.ones(args.rows, dtype=np.float64)
        alpha2_float = get_param_values(
            state,
            resolved["alpha2_key"],
            args.rows,
            args.row_start,
            0.0,
        )
        bias_float = get_param_values(
            state,
            resolved["bias_key"],
            args.rows,
            args.row_start,
            0.0,
        )

    elif fmt in {"w_alpha", "vocoder_weight_fp_alpha"}:
        # Older/export-like format OR HiFi-GAN vocoder format:
        #   basis1, basis2, alpha1, alpha2, bias
        alpha1_float = get_param_values(
            state,
            resolved["alpha1_key"],
            args.rows,
            args.row_start,
            1.0,
        )
        alpha2_float = get_param_values(
            state,
            resolved["alpha2_key"],
            args.rows,
            args.row_start,
            1.0,
        )
        bias_float = get_param_values(
            state,
            resolved["bias_key"],
            args.rows,
            args.row_start,
            0.0,
        )

    else:
        raise RuntimeError(f"Unsupported resolved format: {fmt}")

    alpha1_int = np.round(alpha1_float * args.alpha_scale).astype(np.int64)
    alpha2_int = np.round(alpha2_float * args.alpha_scale).astype(np.int64)
    bias_int = np.round(bias_float * args.bias_scale).astype(np.int64)

    alpha1_int = signed_clip(alpha1_int, args.alpha_w, "alpha1_int")
    alpha2_int = signed_clip(alpha2_int, args.alpha_w, "alpha2_int")
    bias_int = signed_clip(bias_int, args.bias_w, "bias_int")

    act_int8 = build_activation(
        cols=args.cols,
        mode=args.act_mode,
        seed=args.act_seed,
        explicit_values=args.act_values,
    )

    sign_b1 = np.where(b1_tile == 1, 1, -1).astype(np.int64)
    sign_b2 = np.where(b2_tile == 1, 1, -1).astype(np.int64)

    sum_b1 = sign_b1 @ act_int8
    sum_b2 = sign_b2 @ act_int8

    expected = alpha1_int * sum_b1 + alpha2_int * sum_b2 + bias_int
    expected = signed_clip(expected, args.out_w, "expected_out")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # .mem outputs for existing RTL TB
    write_lines(args.out_dir / "act_in.mem", [twos_hex(v, args.act_w) for v in act_int8])
    write_lines(args.out_dir / "b1_bits.mem", [str(int(v)) for v in b1_tile.reshape(-1)])
    write_lines(args.out_dir / "b2_bits.mem", [str(int(v)) for v in b2_tile.reshape(-1)])
    write_lines(args.out_dir / "alpha1.mem", [twos_hex(v, args.alpha_w) for v in alpha1_int])
    write_lines(args.out_dir / "alpha2.mem", [twos_hex(v, args.alpha_w) for v in alpha2_int])
    write_lines(args.out_dir / "bias.mem", [twos_hex(v, args.bias_w) for v in bias_int])
    write_lines(args.out_dir / "expected_out.mem", [twos_hex(v, args.out_w) for v in expected])

    # CSV audit
    with (args.out_dir / "expected_out.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "local_row",
            "global_row",
            "sum_b1",
            "sum_b2",
            "alpha1_float",
            "alpha2_float",
            "alpha1_int",
            "alpha2_int",
            "bias_float",
            "bias_int",
            "expected_rtl_out",
        ])
        for r in range(args.rows):
            writer.writerow([
                r,
                args.row_start + r,
                int(sum_b1[r]),
                int(sum_b2[r]),
                float(alpha1_float[r]),
                float(alpha2_float[r]),
                int(alpha1_int[r]),
                int(alpha2_int[r]),
                float(bias_float[r]),
                int(bias_int[r]),
                int(expected[r]),
            ])

    metadata = {
        "checkpoint": str(args.ckpt),
        "layer_prefix": prefix,
        "checkpoint_format": fmt,
        "basis_keys": {
            "b1_key": b1_key,
            "b2_key": b2_key,
        },
        "parameter_keys": {
            "alpha1_key": resolved["alpha1_key"],
            "alpha2_key_or_beta_key": resolved["alpha2_key"],
            "bias_key": resolved["bias_key"],
        },
        "layer_kind": layer_kind,
        "original_weight_shape": list(original_shape),
        "flattened_weight_shape": [int(total_rows), int(total_cols)],
        "tile": {
            "row_start": args.row_start,
            "row_end": row_end,
            "col_start": args.col_start,
            "col_end": col_end,
            "rows": args.rows,
            "cols": args.cols,
        },
        "activation": {
            "mode": args.act_mode,
            "seed": args.act_seed,
            "values_int8": [int(v) for v in act_int8],
        },
        "coefficient_scaling": {
            "alpha_scale": args.alpha_scale,
            "bias_scale": args.bias_scale,
            "note": (
                "Current RTL tile is integer-domain. Alpha/beta and bias are scaled "
                "to integer coefficients only for RTL-equivalence validation."
            ),
        },
        "alpha1_float": [float(v) for v in alpha1_float],
        "alpha2_float": [float(v) for v in alpha2_float],
        "bias_float": [float(v) for v in bias_float],
        "alpha1_int": [int(v) for v in alpha1_int],
        "alpha2_int": [int(v) for v in alpha2_int],
        "bias_int": [int(v) for v in bias_int],
        "sum_b1": [int(v) for v in sum_b1],
        "sum_b2": [int(v) for v in sum_b2],
        "expected_rtl_output": [int(v) for v in expected],
        "b1_bits_row_major": [[int(x) for x in row] for row in b1_tile],
        "b2_bits_row_major": [[int(x) for x in row] for row in b2_tile],
    }
    (args.out_dir / "case_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    np.savez(
        args.out_dir / "tile_arrays.npz",
        b1_bits=b1_tile,
        b2_bits=b2_tile,
        act_int8=act_int8,
        alpha1_float=alpha1_float,
        alpha2_float=alpha2_float,
        bias_float=bias_float,
        alpha1_int=alpha1_int,
        alpha2_int=alpha2_int,
        bias_int=bias_int,
        sum_b1=sum_b1,
        sum_b2=sum_b2,
        expected=expected,
    )

    print("=" * 120)
    print("[DONE] Real Binary/TWS TTS weight tile memory case prepared.")
    print("=" * 120)
    print("Checkpoint              :", args.ckpt)
    print("Layer prefix            :", prefix)
    print("Checkpoint format       :", fmt)
    print("Layer kind              :", layer_kind)
    print("Original basis shape    :", original_shape)
    print("Flattened layer shape   :", (total_rows, total_cols))
    print("Selected tile           :", f"rows {args.row_start}:{row_end}, cols {args.col_start}:{col_end}")
    print("Activation INT8         :", [int(v) for v in act_int8])
    print("alpha1_int              :", [int(v) for v in alpha1_int])
    print("alpha2_int              :", [int(v) for v in alpha2_int])
    print("bias_int                :", [int(v) for v in bias_int])
    print("sum_b1                  :", [int(v) for v in sum_b1])
    print("sum_b2                  :", [int(v) for v in sum_b2])
    print("Expected RTL output     :", [int(v) for v in expected])
    print("Output folder           :", args.out_dir)
    print("=" * 120)


if __name__ == "__main__":
    main()
