#!/usr/bin/env python3
"""
Read the .mem files back and recompute the Binary/TWS result in Python.
Use this before Vivado simulation of the file-driven testbench.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

def parse_signed_hex(s: str, width: int) -> int:
    v = int(s.strip(), 16)
    sign = 1 << (width - 1)
    return v - (1 << width) if v & sign else v

def read_hex(path: Path, width: int):
    return np.array([parse_signed_hex(x, width) for x in path.read_text().splitlines() if x.strip()], dtype=np.int64)

def read_bits(path: Path):
    return np.array([int(x.strip(), 2) for x in path.read_text().splitlines() if x.strip()], dtype=np.int64)

def signs(bits):
    return np.where(bits == 1, 1, -1)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mem_dir", type=Path, default=Path("generated_mem/reference_4x8"))
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--act_w", type=int, default=8)
    p.add_argument("--alpha_w", type=int, default=16)
    p.add_argument("--bias_w", type=int, default=32)
    p.add_argument("--out_w", type=int, default=48)
    args = p.parse_args()

    meta_path = args.mem_dir / "case_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    rows = args.rows or int(meta.get("rows", 4))
    cols = args.cols or int(meta.get("cols", 8))

    act = read_hex(args.mem_dir / "act_in.mem", args.act_w)
    b1 = read_bits(args.mem_dir / "b1_bits.mem").reshape(rows, cols)
    b2 = read_bits(args.mem_dir / "b2_bits.mem").reshape(rows, cols)
    a1 = read_hex(args.mem_dir / "alpha1.mem", args.alpha_w)
    a2 = read_hex(args.mem_dir / "alpha2.mem", args.alpha_w)
    bias = read_hex(args.mem_dir / "bias.mem", args.bias_w)
    expected = read_hex(args.mem_dir / "expected_out.mem", args.out_w)

    recomputed = a1 * (signs(b1) @ act) + a2 * (signs(b2) @ act) + bias
    print("=" * 80)
    print("Python verification of .mem case")
    print("MEM dir :", args.mem_dir)
    print("Expected:", expected.tolist())
    print("Python  :", recomputed.tolist())
    print("-" * 80)
    mismatch = 0
    for r in range(rows):
        ok = int(expected[r]) == int(recomputed[r])
        print(f"row {r}: mem={int(expected[r]):>8} | python={int(recomputed[r]):>8} | {'PASS' if ok else 'FAIL'}")
        mismatch += 0 if ok else 1
    if mismatch:
        raise SystemExit(f"[MEM VERIFY] FAIL: {mismatch} mismatch(es)")
    print("[MEM VERIFY] PASS: .mem files and Python arithmetic agree.")

if __name__ == "__main__":
    main()
