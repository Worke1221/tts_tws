# compare_fp32_int4_mel.py
# Compare FP32 teacher mel predictions with INT4 PTQ mel predictions.

import torch
import glob
from pathlib import Path

FP32_DIR = "vocoder_mel_exports/fp32"
INT4_DIR = "vocoder_mel_exports/int4_ptq"


def tensor_stats(x):
    return {
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std()),
    }


def main():
    fp32_files = sorted(glob.glob(f"{FP32_DIR}/sample_*.pt"))

    if not fp32_files:
        raise FileNotFoundError(
            f"No FP32 mel files found in {FP32_DIR}. "
            "Run export_mel_mfa_pitch_energy.py first."
        )

    print("=" * 80)
    print("FP32 vs INT4 PTQ mel comparison")
    print("=" * 80)

    for fp32_path in fp32_files:
        name = Path(fp32_path).name
        int4_path = Path(INT4_DIR) / name

        if not int4_path.exists():
            print(f"\nSkipping {name}: missing {int4_path}")
            continue

        fp32_data = torch.load(fp32_path, map_location="cpu", weights_only=False)
        int4_data = torch.load(str(int4_path), map_location="cpu", weights_only=False)

        fp32_mel = fp32_data["mel_pred"].float()
        int4_mel = int4_data["mel_pred"].float()

        n = min(fp32_mel.size(0), int4_mel.size(0))
        fp32_mel = fp32_mel[:n]
        int4_mel = int4_mel[:n]

        diff = fp32_mel - int4_mel
        mse = torch.mean(diff ** 2).item()
        mae = torch.mean(diff.abs()).item()
        max_abs = diff.abs().max().item()

        print("\n" + "-" * 80)
        print(name)
        print("text:", fp32_data.get("text", "")[:120])
        print("FP32 pred:", tensor_stats(fp32_mel))
        print("INT4 pred:", tensor_stats(int4_mel))
        print(f"INT4-vs-FP32 MSE:     {mse:.8e}")
        print(f"INT4-vs-FP32 MAE:     {mae:.8e}")
        print(f"INT4-vs-FP32 MaxAbs:  {max_abs:.8e}")


if __name__ == "__main__":
    main()
