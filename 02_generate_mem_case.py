#!/usr/bin/env python3
"""
Generate .mem files for the file-driven Binary/TWS CIM RTL testbench.

Cases:
- reference4x8: exact deterministic case already validated manually in Vivado
- random: reproducible random case controlled by --seed
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def twos_hex(v: int, width: int) -> str:
    mask = (1 << width) - 1
    digits = (width + 3) // 4
    return f"{v & mask:0{digits}x}"

def bit_to_sign(bits: np.ndarray) -> np.ndarray:
    return np.where(bits.astype(np.int64) == 1, 1, -1)

def compute(b1, b2, act, a1, a2, bias):
    s1 = bit_to_sign(b1) @ act
    s2 = bit_to_sign(b2) @ act
    y = a1 * s1 + a2 * s2 + bias
    return s1, s2, y

def reference_case():
    rows, cols = 4, 8
    act = np.array([1, 2, 3, 4, -1, -2, -3, -4], dtype=np.int64)
    b1 = np.zeros((rows, cols), dtype=np.int64)
    b2 = np.zeros((rows, cols), dtype=np.int64)
    for r in range(rows):
        for c in range(cols):
            b1[r, c] = c % 2
            b2[r, c] = (r + c) % 2
    a1 = np.full(rows, 2, dtype=np.int64)
    a2 = np.full(rows, 1, dtype=np.int64)
    bias = np.arange(rows, dtype=np.int64)
    return rows, cols, act, b1, b2, a1, a2, bias

def random_case(rows, cols, seed):
    rng = np.random.default_rng(seed)
    act = rng.integers(-8, 9, size=cols, dtype=np.int64)
    b1 = rng.integers(0, 2, size=(rows, cols), dtype=np.int64)
    b2 = rng.integers(0, 2, size=(rows, cols), dtype=np.int64)
    a1 = rng.integers(1, 5, size=rows, dtype=np.int64)
    a2 = rng.integers(1, 5, size=rows, dtype=np.int64)
    bias = rng.integers(-16, 17, size=rows, dtype=np.int64)
    return rows, cols, act, b1, b2, a1, a2, bias

def write(path: Path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=["reference4x8", "random"], default="reference4x8")
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260518)
    p.add_argument("--act_w", type=int, default=8)
    p.add_argument("--alpha_w", type=int, default=16)
    p.add_argument("--bias_w", type=int, default=32)
    p.add_argument("--out_w", type=int, default=48)
    p.add_argument("--out_dir", type=Path, default=Path("generated_mem/reference_4x8"))
    args = p.parse_args()

    if args.case == "reference4x8":
        rows, cols, act, b1, b2, a1, a2, bias = reference_case()
    else:
        rows, cols, act, b1, b2, a1, a2, bias = random_case(args.rows, args.cols, args.seed)

    sum_b1, sum_b2, expected = compute(b1, b2, act, a1, a2, bias)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    write(args.out_dir / "act_in.mem", [twos_hex(int(v), args.act_w) for v in act])
    write(args.out_dir / "b1_bits.mem", [str(int(v)) for v in b1.reshape(-1)])
    write(args.out_dir / "b2_bits.mem", [str(int(v)) for v in b2.reshape(-1)])
    write(args.out_dir / "alpha1.mem", [twos_hex(int(v), args.alpha_w) for v in a1])
    write(args.out_dir / "alpha2.mem", [twos_hex(int(v), args.alpha_w) for v in a2])
    write(args.out_dir / "bias.mem", [twos_hex(int(v), args.bias_w) for v in bias])
    write(args.out_dir / "expected_out.mem", [twos_hex(int(v), args.out_w) for v in expected])

    with (args.out_dir / "expected_out.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "sum_b1", "sum_b2", "alpha1", "alpha2", "bias", "expected_out"])
        for r in range(rows):
            w.writerow([r, int(sum_b1[r]), int(sum_b2[r]), int(a1[r]), int(a2[r]), int(bias[r]), int(expected[r])])

    metadata = {
        "case": args.case,
        "rows": rows,
        "cols": cols,
        "seed": args.seed if args.case == "random" else None,
        "act_in": [int(x) for x in act],
        "alpha1": [int(x) for x in a1],
        "alpha2": [int(x) for x in a2],
        "bias": [int(x) for x in bias],
        "sum_b1": [int(x) for x in sum_b1],
        "sum_b2": [int(x) for x in sum_b2],
        "expected_out": [int(x) for x in expected],
    }
    (args.out_dir / "case_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=" * 72)
    print("Generated Binary/TWS CIM memory case")
    print("Case    :", args.case)
    print("Rows    :", rows)
    print("Cols    :", cols)
    print("Out dir :", args.out_dir)
    print("Expected:", [int(x) for x in expected])
    print("=" * 72)

if __name__ == "__main__":
    main()
