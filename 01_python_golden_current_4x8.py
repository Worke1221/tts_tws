#!/usr/bin/env python3
"""
Independent Python golden reference for the exact 4x8 SystemVerilog testbench
already validated in Vivado.
"""
from __future__ import annotations
import numpy as np

def bit_to_sign(bits: np.ndarray) -> np.ndarray:
    return np.where(bits.astype(np.int64) == 1, 1, -1)

def main() -> None:
    rows, cols = 4, 8
    x = np.array([1, 2, 3, 4, -1, -2, -3, -4], dtype=np.int64)
    b1 = np.zeros((rows, cols), dtype=np.int64)
    b2 = np.zeros((rows, cols), dtype=np.int64)
    for r in range(rows):
        for c in range(cols):
            b1[r, c] = c % 2
            b2[r, c] = (r + c) % 2

    alpha1 = np.full(rows, 2, dtype=np.int64)
    alpha2 = np.full(rows, 1, dtype=np.int64)
    bias = np.arange(rows, dtype=np.int64)

    sum_b1 = bit_to_sign(b1) @ x
    sum_b2 = bit_to_sign(b2) @ x
    y = alpha1 * sum_b1 + alpha2 * sum_b2 + bias
    expected = np.array([0, 1, 2, 3], dtype=np.int64)

    print("=" * 72)
    print("Python golden reference: Binary/TWS CIM 4x8 tile")
    print("=" * 72)
    print("Activation x:", x.tolist())
    print("sum(B1*x)  :", sum_b1.tolist())
    print("sum(B2*x)  :", sum_b2.tolist())
    print("golden y   :", y.tolist())
    print("expected   :", expected.tolist())
    print("-" * 72)
    for r in range(rows):
        status = "PASS" if int(y[r]) == int(expected[r]) else "FAIL"
        print(f"row {r}: Python={int(y[r]):>4} | Expected={int(expected[r]):>4} | {status}")
    if not np.array_equal(y, expected):
        raise SystemExit("[PY GOLDEN RESULT] FAIL")
    print("[PY GOLDEN RESULT] PASS: outputs match [0, 1, 2, 3].")

if __name__ == "__main__":
    main()
