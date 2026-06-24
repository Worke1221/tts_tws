# compute_pitch_energy_stats.py

import torch
from tqdm import tqdm

from config_tts import Config
from data_libritts_mfa_pitch_energy import LibriTTSMFAPitchEnergyDataset

OUT = "/tmp/worke/preprocessed_libritts_clean/pitch_energy_stats.pt"


def main():
    config = Config()

    dataset = LibriTTSMFAPitchEnergyDataset(
        config=config,
        max_utts=config.MAX_UTTS,
    )

    all_pitch = []
    all_energy = []

    print("Computing pitch/energy stats...")
    print("Dataset size:", len(dataset))

    for i in tqdm(range(len(dataset))):
        item = dataset[i]

        pitch = item["pitch"].float()
        energy = item["energy"].float()

        if pitch.numel() > 0:
            all_pitch.append(pitch)

        if energy.numel() > 0:
            all_energy.append(energy)

    pitch = torch.cat(all_pitch)
    energy = torch.cat(all_energy)

    # Use only voiced/nonzero pitch values for pitch statistics
    pitch_nonzero = pitch[pitch > 0]

    if pitch_nonzero.numel() < 10:
        print("Warning: too few nonzero pitch values; using all pitch values.")
        pitch_nonzero = pitch

    stats = {
        "pitch_mean": float(pitch_nonzero.mean().item()),
        "pitch_std": float(pitch_nonzero.std().clamp(min=1e-6).item()),
        "energy_mean": float(energy.mean().item()),
        "energy_std": float(energy.std().clamp(min=1e-6).item()),
    }

    torch.save(stats, OUT)

    print("Saved:", OUT)
    print("pitch_mean:", stats["pitch_mean"])
    print("pitch_std:", stats["pitch_std"])
    print("energy_mean:", stats["energy_mean"])
    print("energy_std:", stats["energy_std"])


if __name__ == "__main__":
    main()
