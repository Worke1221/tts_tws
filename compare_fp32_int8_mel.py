# compare_fp32_int8_mel.py
# Compare FP32 teacher mel predictions with INT8 PTQ mel predictions.

import torch
import glob
from pathlib import Path

FP32_DIR = "vocoder_mel_exports/fp32"
INT8_DIR = "vocoder_mel_exports/int8_ptq"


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
    print("FP32 vs INT8 PTQ mel comparison")
    print("=" * 80)

    for fp32_path in fp32_files:
        name = Path(fp32_path).name
        int8_path = Path(INT8_DIR) / name

        if not int8_path.exists():
            print(f"\nSkipping {name}: missing {int8_path}")
            continue

        fp32_data = torch.load(fp32_path, map_location="cpu", weights_only=False)
        int8_data = torch.load(str(int8_path), map_location="cpu", weights_only=False)

        fp32_mel = fp32_data["mel_pred"].float()
        int8_mel = int8_data["mel_pred"].float()

        n = min(fp32_mel.size(0), int8_mel.size(0))
        fp32_mel = fp32_mel[:n]
        int8_mel = int8_mel[:n]

        diff = fp32_mel - int8_mel
        mse = torch.mean(diff ** 2).item()
        mae = torch.mean(diff.abs()).item()
        max_abs = diff.abs().max().item()

        print("\n" + "-" * 80)
        print(name)
        print("text:", fp32_data.get("text", "")[:120])
        print("FP32 pred:", tensor_stats(fp32_mel))
        print("INT8 pred:", tensor_stats(int8_mel))
        print(f"INT8-vs-FP32 MSE:     {mse:.8e}")
        print(f"INT8-vs-FP32 MAE:     {mae:.8e}")
        print(f"INT8-vs-FP32 MaxAbs:  {max_abs:.8e}")


if __name__ == "__main__":
    main()
