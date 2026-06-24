#!/usr/bin/env python3
"""
Generate multiple random 4x8 Binary/TWS RTL test cases.
Each case is also verified in Python.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_cases", type=int, default=10)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--seed_start", type=int, default=20260518)
    p.add_argument("--out_root", type=Path, default=Path("generated_mem/regression_suite"))
    args = p.parse_args()

    gen = Path(__file__).with_name("02_generate_mem_case.py")
    ver = Path(__file__).with_name("03_verify_mem_case_python.py")
    args.out_root.mkdir(parents=True, exist_ok=True)
    index = ["case_id,seed,mem_dir"]

    for i in range(args.num_cases):
        seed = args.seed_start + i
        out = args.out_root / f"case_{i:03d}"
        subprocess.run([sys.executable, str(gen), "--case", "random", "--rows", str(args.rows), "--cols", str(args.cols), "--seed", str(seed), "--out_dir", str(out)], check=True)
        subprocess.run([sys.executable, str(ver), "--mem_dir", str(out), "--rows", str(args.rows), "--cols", str(args.cols)], check=True)
        index.append(f"{i:03d},{seed},{out.as_posix()}")

    (args.out_root / "regression_index.csv").write_text("\n".join(index) + "\n", encoding="utf-8")
    print("[REGRESSION GEN] PASS")
    print("Index CSV:", args.out_root / "regression_index.csv")

if __name__ == "__main__":
    main()
