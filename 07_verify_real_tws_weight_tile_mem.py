#!/usr/bin/env python3
"""
07_verify_real_tws_weight_tile_mem.py

Re-read the .mem files produced by:
    06_prepare_real_tws_weight_tile_mem.py

Then recompute the integer RTL result from only the .mem files:
    y = alpha1_int * sum(sign(B1) * x_int8)
      + alpha2_int * sum(sign(B2) * x_int8)
      + bias_int

This is the pre-Vivado verification step.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def parse_signed_hex(text: str, width: int) -> int:
    value = int(text.strip(), 16)
    sign_bit = 1 << (width - 1)
    return value - (1 << width) if value & sign_bit else value


def read_signed_hex_mem(path: Path, width: int) -> np.ndarray:
    return np.array(
        [parse_signed_hex(line, width) for line in path.read_text().splitlines() if line.strip()],
        dtype=np.int64,
    )


def read_bit_mem(path: Path) -> np.ndarray:
    return np.array(
        [int(line.strip(), 2) for line in path.read_text().splitlines() if line.strip()],
        dtype=np.int64,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mem_dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--act_w", type=int, default=8)
    parser.add_argument("--alpha_w", type=int, default=16)
    parser.add_argument("--bias_w", type=int, default=32)
    parser.add_argument("--out_w", type=int, default=48)
    args = parser.parse_args()

    act = read_signed_hex_mem(args.mem_dir / "act_in.mem", args.act_w)
    b1 = read_bit_mem(args.mem_dir / "b1_bits.mem").reshape(args.rows, args.cols)
    b2 = read_bit_mem(args.mem_dir / "b2_bits.mem").reshape(args.rows, args.cols)
    alpha1 = read_signed_hex_mem(args.mem_dir / "alpha1.mem", args.alpha_w)
    alpha2 = read_signed_hex_mem(args.mem_dir / "alpha2.mem", args.alpha_w)
    bias = read_signed_hex_mem(args.mem_dir / "bias.mem", args.bias_w)
    expected = read_signed_hex_mem(args.mem_dir / "expected_out.mem", args.out_w)

    sign_b1 = np.where(b1 == 1, 1, -1).astype(np.int64)
    sign_b2 = np.where(b2 == 1, 1, -1).astype(np.int64)

    sum_b1 = sign_b1 @ act
    sum_b2 = sign_b2 @ act
    recomputed = alpha1 * sum_b1 + alpha2 * sum_b2 + bias

    print("=" * 104)
    print("Verify real Binary/TWS TTS weight-tile .mem files")
    print("=" * 104)
    print("MEM dir                :", args.mem_dir)
    print("Activation INT8        :", [int(v) for v in act])
    print("sum_b1                 :", [int(v) for v in sum_b1])
    print("sum_b2                 :", [int(v) for v in sum_b2])
    print("Expected from .mem     :", [int(v) for v in expected])
    print("Python recomputed      :", [int(v) for v in recomputed])
    print("-" * 104)

    errors = 0
    for r in range(args.rows):
        ok = int(expected[r]) == int(recomputed[r])
        print(
            f"row {r}: expected={int(expected[r]):>14} | "
            f"python={int(recomputed[r]):>14} | {'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            errors += 1

    if errors:
        raise SystemExit(f"[REAL TWS MEM VERIFY] FAIL: {errors} mismatch(es).")

    print("=" * 104)
    print("[REAL TWS MEM VERIFY] PASS: .mem files agree with Python integer RTL equation.")
    print("=" * 104)


if __name__ == "__main__":
    main()
