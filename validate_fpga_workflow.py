#!/usr/bin/env python3
"""
validate_fpga_workflow.py

Quick integrity check for the FastSpeech2 + HiFi-GAN FPGA deployment artifacts.

Checks:
  1. TTS_weights/manifest.json exists and is valid JSON.
  2. Every layer listed in the manifest has the expected files on disk.
  3. FPGA_demo_TTS/test_data has golden vectors for the same layers.
  4. A few representative single-operator CPU-reference checks pass.

Usage:
    python validate_fpga_workflow.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

TTS_WEIGHTS = Path("TTS_weights")
TEST_DATA = Path("FPGA_demo_TTS/test_data")
DEMO_EXE = Path("FPGA_demo_TTS/tts_fpga_demo")


def error(msg: str) -> None:
    print(f"[FAIL] {msg}")


def ok(msg: str) -> None:
    print(f"[PASS] {msg}")


def check_manifest() -> List[Dict[str, Any]]:
    manifest_path = TTS_WEIGHTS / "manifest.json"
    if not manifest_path.exists():
        error(f"Manifest not found: {manifest_path}")
        sys.exit(1)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if not manifest:
        error("Manifest is empty")
        sys.exit(1)
    ok(f"Manifest has {len(manifest)} layers")
    return manifest


def check_weight_files(manifest: List[Dict[str, Any]]) -> int:
    missing = 0
    for item in manifest:
        layer_dir = Path(item["dest_dir"])
        expected = ["meta.json"]
        if "norm" in item["layer_name"]:
            expected.extend(["gamma.bin", "beta.bin"])
        elif item.get("precision") == "ternary":
            expected.extend(["q_packed.bin", "beta.npy"])
        else:
            expected.extend(["weight.bin"])

        has_bias = item.get("has_bias", False)
        files = item.get("files", [])
        if has_bias or "bias.npy" in files or "bias.bin" in files:
            if item.get("precision") == "ternary":
                expected.append("bias.npy")
            elif "norm" not in item["layer_name"]:
                expected.append("bias.bin")

        for fname in expected:
            if not (layer_dir / fname).exists():
                error(f"Missing {layer_dir / fname}")
                missing += 1
    if missing == 0:
        ok("All manifest layers have expected weight files")
    return missing


def check_golden_vectors(manifest: List[Dict[str, Any]]) -> int:
    missing = 0
    for item in manifest:
        if item.get("precision") == "fp32_protected" and item["component"] in (
            "embedding",
            "mel_projection",
        ):
            # These are not operators with golden I/O in the current flow.
            continue
        golden_dir = TEST_DATA / item["model"] / item["component"] / item["safe_name"]
        for fname in ("meta.json", "input.bin", "output.bin", "weight.bin"):
            if not (golden_dir / fname).exists():
                error(f"Missing golden file {golden_dir / fname}")
                missing += 1
    if missing == 0:
        ok("All expected golden vectors exist")
    return missing


def run_demo_checks() -> int:
    if not DEMO_EXE.exists():
        error(f"Demo executable not found: {DEMO_EXE} (run 'make' in FPGA_demo_TTS/)")
        return 1

    cases = [
        ("FastSpeech2", "encoder", "encoder_layers__0__ffn__0"),
        ("FastSpeech2", "encoder", "encoder_layers__0__attn__out_proj"),
        ("FastSpeech2", "variance_adaptor", "duration_predictor__conv1"),
        ("HiFi-GAN", "pre_conv", "conv_pre"),
        ("HiFi-GAN", "mrf_blocks", "resblocks__0__convs1__0"),
    ]
    failed = 0
    for model, component, layer in cases:
        cmd = [
            str(DEMO_EXE),
            "--model", model,
            "--component", component,
            "--layer", layer,
            "--test-data", str(TEST_DATA),
            "--mode", "cpu",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if result.returncode != 0:
                error(f"Demo failed for {model}/{component}/{layer}: {result.stderr}")
                failed += 1
            else:
                ok(f"Demo passed for {model}/{component}/{layer}")
        except Exception as e:
            error(f"Demo exception for {model}/{component}/{layer}: {e}")
            failed += 1
    return failed


def main() -> None:
    print("=== Validating FPGA deployment workflow ===\n")
    manifest = check_manifest()
    errors = 0
    errors += check_weight_files(manifest)
    errors += check_golden_vectors(manifest)
    errors += run_demo_checks()

    print(f"\n=== Validation complete: {errors} error(s) ===")
    sys.exit(0 if errors == 0 else 1)


if __name__ == "__main__":
    main()
