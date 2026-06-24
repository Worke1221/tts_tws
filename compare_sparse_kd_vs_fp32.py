import torch
import glob
from pathlib import Path

fp32_dir = "vocoder_mel_exports/fp32"
kd_dir = "kd_results/mel_exports/sparse_ternary_t0p9_kd"

rows = []

for fp in sorted(glob.glob(fp32_dir + "/sample_*.pt")):
    name = Path(fp).name
    q = Path(kd_dir) / name
    if not q.exists():
        print("Missing:", q)
        continue

    a = torch.load(fp, map_location="cpu", weights_only=False)["mel_pred"].float()
    b = torch.load(q, map_location="cpu", weights_only=False)["mel_pred"].float()

    n = min(a.shape[0], b.shape[0])
    a = a[:n]
    b = b[:n]

    diff = b - a
    mse = float((diff ** 2).mean())
    mae = float(diff.abs().mean())
    mx = float(diff.abs().max())

    rows.append((mse, mae, mx))
    print(name, "MSE", f"{mse:.8e}", "MAE", f"{mae:.8e}", "MaxAbs", f"{mx:.8e}")

avg_mse = sum(x[0] for x in rows) / len(rows)
avg_mae = sum(x[1] for x in rows) / len(rows)
avg_max = sum(x[2] for x in rows) / len(rows)

print("\nSparse ternary t=0.9 KD average vs FP32")
print("Avg MSE:   ", f"{avg_mse:.8e}")
print("Avg MAE:   ", f"{avg_mae:.8e}")
print("Avg MaxAbs:", f"{avg_max:.8e}")
