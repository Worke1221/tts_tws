import torch
import glob
import json
from pathlib import Path

DIRS = {
    "FP32": "vocoder_mel_exports/fp32",
    "INT8_PTQ": "vocoder_mel_exports/int8_ptq",
    "INT4_PTQ": "vocoder_mel_exports/int4_ptq",
    "TERNARY_QAT": "vocoder_mel_exports/ternary_qat",
    "SPARSE_TERNARY_T0P9": "vocoder_mel_exports/sparse_ternary_qat_t0p9",
    "BINARY_TWS": "vocoder_mel_exports/binary_tws",
}

REF = "FP32"


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def compare_mel(fp32_mel, q_mel):
    # Use same length if there is any mismatch
    n = min(fp32_mel.shape[0], q_mel.shape[0])
    a = fp32_mel[:n].float()
    b = q_mel[:n].float()

    diff = b - a

    mse = torch.mean(diff ** 2).item()
    mae = torch.mean(diff.abs()).item()
    max_abs = torch.max(diff.abs()).item()

    return mse, mae, max_abs


def main():
    fp32_files = sorted(glob.glob(f"{DIRS[REF]}/sample_*.pt"))

    if len(fp32_files) == 0:
        raise FileNotFoundError(f"No FP32 mel files found in {DIRS[REF]}")

    rows = []
    summary = {}

    print("=" * 90)
    print("Mel comparison vs FP32")
    print("=" * 90)

    for fp32_path in fp32_files:
        sample_name = Path(fp32_path).name
        fp32_data = load_pt(fp32_path)
        fp32_mel = fp32_data["mel_pred"]

        print("\n" + "-" * 90)
        print(sample_name)
        print("Text:", fp32_data.get("text", "")[:120])

        for method, folder in DIRS.items():
            if method == "FP32":
                continue

            q_path = Path(folder) / sample_name
            if not q_path.exists():
                print(f"{method:25s} MISSING {q_path}")
                continue

            q_data = load_pt(str(q_path))
            q_mel = q_data["mel_pred"]

            mse, mae, max_abs = compare_mel(fp32_mel, q_mel)

            print(
                f"{method:25s} "
                f"MSE={mse:.8e} "
                f"MAE={mae:.8e} "
                f"MaxAbs={max_abs:.8e}"
            )

            rows.append({
                "sample": sample_name,
                "method": method,
                "mse_vs_fp32": mse,
                "mae_vs_fp32": mae,
                "max_abs_vs_fp32": max_abs,
            })

    print("\n" + "=" * 90)
    print("Average Summary")
    print("=" * 90)

    methods = sorted(set(r["method"] for r in rows))

    for method in methods:
        rs = [r for r in rows if r["method"] == method]

        avg_mse = sum(r["mse_vs_fp32"] for r in rs) / len(rs)
        avg_mae = sum(r["mae_vs_fp32"] for r in rs) / len(rs)
        avg_max = sum(r["max_abs_vs_fp32"] for r in rs) / len(rs)

        summary[method] = {
            "avg_mse_vs_fp32": avg_mse,
            "avg_mae_vs_fp32": avg_mae,
            "avg_max_abs_vs_fp32": avg_max,
            "num_samples": len(rs),
        }

        print(f"\n{method}")
        print(f"  Avg MSE vs FP32:    {avg_mse:.8e}")
        print(f"  Avg MAE vs FP32:    {avg_mae:.8e}")
        print(f"  Avg MaxAbs vs FP32: {avg_max:.8e}")

    with open("final_mel_comparison_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "rows": rows,
                "summary": summary,
            },
            f,
            indent=2,
        )

    print("\nSaved: final_mel_comparison_metrics.json")


if __name__ == "__main__":
    main()
