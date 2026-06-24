import torch
import matplotlib.pyplot as plt
import os

MEL_DIR = "vocoder_mel_exports/fp32"
NUM_SAMPLES = 3

samples = sorted([f for f in os.listdir(MEL_DIR) if f.endswith(".pt")])[:NUM_SAMPLES]

for f in samples:
    data = torch.load(os.path.join(MEL_DIR, f))
    mel_pred = data["mel_pred"]
    mel_gt = data["mel_gt"]

    # Ensure 2D for plotting
    if mel_pred.ndim == 1:
        mel_pred = mel_pred.unsqueeze(1)  # [80] -> [80,1]
    if mel_gt.ndim == 1:
        mel_gt = mel_gt.unsqueeze(1)      # [80] -> [80,1]

    print(f"{f}: mel_pred shape = {mel_pred.shape}, mel_gt shape = {mel_gt.shape}")

    plt.figure(figsize=(10, 4))
    plt.subplot(2,1,1)
    plt.imshow(mel_gt.cpu(), origin='lower', aspect='auto')
    plt.title(f"{f} - Ground-truth mel")

    plt.subplot(2,1,2)
    plt.imshow(mel_pred.cpu(), origin='lower', aspect='auto')
    plt.title(f"{f} - FP32 teacher mel_pred")

    plt.colorbar()
    plt.tight_layout()
    plt.show()