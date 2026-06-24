#!/usr/bin/env python3
"""
Convert one real Binary/TWS tile stored as NumPy arrays into Vivado .mem files.

Inputs:
- B1, B2: shape [ROWS, COLS], values 0/1 or -1/+1
- activation: [COLS]
- alpha1, alpha2, bias: [ROWS]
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

def bits(a: np.ndarray, name: str) -> np.ndarray:
    vals = set(np.unique(a).tolist())
    if vals.issubset({0, 1}):
        return a.astype(np.int64)
    if vals.issubset({-1, 1}):
        return ((a + 1) // 2).astype(np.int64)
    raise ValueError(f"{name} must contain 0/1 or -1/+1, got {sorted(vals)}")

def signs(b):
    return np.where(b == 1, 1, -1)

def write(path: Path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--b1_npy", type=Path, required=True)
    p.add_argument("--b2_npy", type=Path, required=True)
    p.add_argument("--act_npy", type=Path, required=True)
    p.add_argument("--alpha1_npy", type=Path, required=True)
    p.add_argument("--alpha2_npy", type=Path, required=True)
    p.add_argument("--bias_npy", type=Path, required=True)
    p.add_argument("--act_w", type=int, default=8)
    p.add_argument("--alpha_w", type=int, default=16)
    p.add_argument("--bias_w", type=int, default=32)
    p.add_argument("--out_w", type=int, default=48)
    p.add_argument("--out_dir", type=Path, default=Path("generated_mem/real_tile_case"))
    args = p.parse_args()

    b1 = bits(np.load(args.b1_npy), "B1")
    b2 = bits(np.load(args.b2_npy), "B2")
    act = np.load(args.act_npy).astype(np.int64).reshape(-1)
    a1 = np.load(args.alpha1_npy).astype(np.int64).reshape(-1)
    a2 = np.load(args.alpha2_npy).astype(np.int64).reshape(-1)
    bias = np.load(args.bias_npy).astype(np.int64).reshape(-1)

    if b1.shape != b2.shape:
        raise ValueError("B1 and B2 shapes differ")
    rows, cols = b1.shape
    if len(act) != cols:
        raise ValueError("activation length does not match COLS")
    if len(a1) != rows or len(a2) != rows or len(bias) != rows:
        raise ValueError("alpha/bias length does not match ROWS")

    s1 = signs(b1) @ act
    s2 = signs(b2) @ act
    expected = a1 * s1 + a2 * s2 + bias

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
            w.writerow([r, int(s1[r]), int(s2[r]), int(a1[r]), int(a2[r]), int(bias[r]), int(expected[r])])

    meta = {"rows": rows, "cols": cols, "expected_out": [int(x) for x in expected]}
    (args.out_dir / "case_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[REAL TILE PREP] PASS")
    print("Rows/Cols:", rows, cols)
    print("Out dir  :", args.out_dir)

if __name__ == "__main__":
    main()
