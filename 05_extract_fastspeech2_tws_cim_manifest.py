#!/usr/bin/env python3
"""
05_extract_fastspeech2_tws_cim_manifest.py

Extract a SRAM-CIM mapping manifest for the final FastSpeech2 Binary/TWS
acoustic model.

Target checkpoint
-----------------
    kd_results/checkpoints/fastspeech2_binary_tws_kd.pth

The script reconstructs the Binary/TWS acoustic model using the same loading
path already verified by the user's final end-to-end RTF benchmark:

    FastSpeech2Variance
    + replace_linear_conv_with_binary_tws(...)

Then it extracts every replaced Binary/TWS module and converts its weight shape
into a CIM-compatible matrix shape.

Mapping rules
-------------
Linear:
    weight shape [Cout, Cin]
    CIM matrix  [M=Cout, N=Cin]

Conv1d:
    weight shape [Cout, Cin, K]
    CIM matrix  [M=Cout, N=Cin*K]

Binary/TWS storage:
    two 1-bit basis planes:
        B1 and B2
    packed bytes estimated as:
        ceil(M*N / 8) for B1
        ceil(M*N / 8) for B2

Outputs
-------
    cim_tts_reports/acoustic_tws_cim_manifest.csv
    cim_tts_reports/acoustic_tws_cim_manifest.json

This is an analytical hardware-mapping manifest. It does not perform post-layout
ASIC estimation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from config_tts import Config
from data_libritts_mfa_pitch_energy import vocab_size
from fastspeech2_model_variance import FastSpeech2Variance
from quant_layers_binary_tws import replace_linear_conv_with_binary_tws


def safe_torch_load(path: str | Path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def apply_saved_config(config: Config, saved: dict) -> Config:
    if not isinstance(saved, dict):
        return config
    for key, value in saved.items():
        if hasattr(config, key):
            try:
                setattr(config, key, value)
            except Exception:
                pass
    return config


def checkpoint_vocab_size(ckpt: dict, default: int) -> int:
    state = ckpt.get("model", {})
    if "phoneme_emb.weight" in state:
        return int(state["phoneme_emb.weight"].shape[0])
    return int(ckpt.get("vocab_size", default))


def tensor_from_candidate_attr(module: torch.nn.Module) -> Optional[torch.Tensor]:
    """
    Try common latent/full-precision weight attribute names used by
    Binary/TWS custom modules.
    """
    candidate_attrs = [
        "weight",
        "weight_fp",
        "latent_weight",
        "weight_latent",
        "weight_real",
        "real_weight",
        "full_precision_weight",
        "fp_weight",
        "org_weight",
        "weight_org",
    ]
    for attr in candidate_attrs:
        if hasattr(module, attr):
            value = getattr(module, attr)
            if torch.is_tensor(value) and value.ndim in (2, 3):
                return value
    return None


def tensor_from_state_dict(module: torch.nn.Module) -> Optional[torch.Tensor]:
    """
    Fallback: inspect module-local state_dict and choose the first weight-like
    2D/3D tensor.
    """
    state = module.state_dict()
    priority = []
    fallback = []
    for key, value in state.items():
        if torch.is_tensor(value) and value.ndim in (2, 3):
            if "weight" in key.lower():
                priority.append((key, value))
            else:
                fallback.append((key, value))
    if priority:
        return priority[0][1]
    if fallback:
        return fallback[0][1]
    return None


def extract_shape(module: torch.nn.Module, module_name: str) -> Tuple[List[int], str]:
    weight = tensor_from_candidate_attr(module)
    source = "module_attr"
    if weight is None:
        weight = tensor_from_state_dict(module)
        source = "state_dict"
    if weight is None:
        raise RuntimeError(
            f"Could not find a 2D/3D weight tensor for replaced module: {module_name} "
            f"({module.__class__.__name__})"
        )
    return list(weight.shape), source


def classify_op(shape: List[int]) -> Dict[str, Any]:
    if len(shape) == 2:
        cout, cin = shape
        kernel = 1
        matrix_rows = cout
        matrix_cols = cin
        op_kind = "Linear_GEMV"
        layer_family = "binary_tws_linear"
    elif len(shape) == 3:
        cout, cin, kernel = shape
        matrix_rows = cout
        matrix_cols = cin * kernel
        op_kind = "Conv1d_as_GEMV"
        layer_family = "binary_tws_conv1d"
    else:
        raise ValueError(f"Unsupported weight shape: {shape}")

    num_weights_per_basis = matrix_rows * matrix_cols
    packed_bytes_per_basis = math.ceil(num_weights_per_basis / 8)
    total_binary_bytes = 2 * packed_bytes_per_basis

    return {
        "cout": cout,
        "cin": cin,
        "kernel": kernel,
        "matrix_rows_M": matrix_rows,
        "matrix_cols_N": matrix_cols,
        "op_kind": op_kind,
        "layer_family": layer_family,
        "num_weights_per_basis": num_weights_per_basis,
        "tws_binary_bases": 2,
        "b1_packed_bytes_est": packed_bytes_per_basis,
        "b2_packed_bytes_est": packed_bytes_per_basis,
        "binary_weight_bytes_total_est": total_binary_bytes,
    }


def load_acoustic_binary_tws_model(
    ckpt_path: Path,
    device: torch.device,
    quantize_mel_proj: bool,
    per_channel: bool,
):
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = checkpoint_vocab_size(ckpt, vocab_size())

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)
    model, replaced = replace_linear_conv_with_binary_tws(
        model,
        quantize_mel_proj=quantize_mel_proj,
        per_channel=per_channel,
    )

    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)

    print("[INFO] Loaded Binary/TWS acoustic model")
    print("Checkpoint:", ckpt_path)
    print("Vocab size:", config.vocab_size)
    print("Replaced Binary/TWS modules:", len(replaced))
    print("Missing keys:", len(missing))
    if missing:
        print("First missing keys:", list(missing)[:12])
    print("Unexpected keys:", len(unexpected))
    if unexpected:
        print("First unexpected keys:", list(unexpected)[:12])

    if missing or unexpected:
        print(
            "[WARN] Non-zero missing/unexpected keys were found. "
            "Compare with your RTF benchmark model-loading report before using results."
        )

    model.to(device).eval()
    return model, replaced, config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("kd_results/checkpoints/fastspeech2_binary_tws_kd.pth"),
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("cim_tts_reports"),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu is enough for shape extraction; cuda also works.",
    )
    parser.add_argument(
        "--quantize_mel_proj",
        action="store_true",
        help="Enable only if your Binary/TWS checkpoint was trained with quantized mel projection.",
    )
    parser.add_argument(
        "--per_channel",
        action="store_true",
        default=True,
        help="Kept for consistency with the verified RTF loading path.",
    )
    args = parser.parse_args()

    if not args.ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    device = torch.device(args.device)
    model, replaced_names, config = load_acoustic_binary_tws_model(
        args.ckpt,
        device=device,
        quantize_mel_proj=args.quantize_mel_proj,
        per_channel=args.per_channel,
    )

    modules = dict(model.named_modules())

    out_rows: List[Dict[str, Any]] = []
    for replaced_item in replaced_names:
        # replace_linear_conv_with_binary_tws returns tuples like:
        # ('encoder_layers.0.attn.out_proj', 'Linear')
        if isinstance(replaced_item, (tuple, list)):
            name = replaced_item[0]
            original_module_type = replaced_item[1] if len(replaced_item) > 1 else ""
        else:
            name = replaced_item
            original_module_type = ""

        if name not in modules:
            raise RuntimeError(
                f"Replaced module name not found in model.named_modules(): {name}"
            )

        module = modules[name]
        shape, shape_source = extract_shape(module, name)
        info = classify_op(shape)

        row = {
            "component": "FastSpeech2_acoustic",
            "layer_name": name,
            "original_module_type": original_module_type,
            "module_class": module.__class__.__name__,
            "shape_source": shape_source,
            "original_shape": "x".join(map(str, shape)),
            **info,
        }
        out_rows.append(row)

    if not out_rows:
        raise RuntimeError("No Binary/TWS acoustic modules were extracted.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "acoustic_tws_cim_manifest.csv"
    json_path = args.out_dir / "acoustic_tws_cim_manifest.json"
    summary_path = args.out_dir / "acoustic_tws_cim_manifest_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    json_path.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")

    totals_by_family: Dict[str, Dict[str, int]] = {}
    for row in out_rows:
        fam = row["layer_family"]
        totals_by_family.setdefault(fam, {
            "num_layers": 0,
            "num_weights_per_basis": 0,
            "binary_weight_bytes_total_est": 0,
        })
        totals_by_family[fam]["num_layers"] += 1
        totals_by_family[fam]["num_weights_per_basis"] += int(row["num_weights_per_basis"])
        totals_by_family[fam]["binary_weight_bytes_total_est"] += int(row["binary_weight_bytes_total_est"])

    summary = {
        "checkpoint": str(args.ckpt),
        "num_binary_tws_modules": len(out_rows),
        "families": totals_by_family,
        "total_weights_per_basis": sum(int(r["num_weights_per_basis"]) for r in out_rows),
        "total_binary_weight_bytes_est": sum(int(r["binary_weight_bytes_total_est"]) for r in out_rows),
        "note": (
            "Packed bytes are analytical estimates from 2 binary TWS bases: "
            "2*ceil(M*N/8)."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[DONE] FastSpeech2 Binary/TWS acoustic CIM manifest created.")
    print(json.dumps(summary, indent=2))
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
