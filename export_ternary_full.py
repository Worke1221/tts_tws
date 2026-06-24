import os
import json
import torch
import numpy as np

from config_tts import Config
from data_libritts import vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_layers import replace_linear_with_ternary

CHECKPOINT = "student_ternary_distilled.pth"
OUT_DIR = "ternary_full_export"


def sanitize(name):
    return name.replace(".", "_").replace("/", "_")


def ternarize_weight(w):
    w = w.detach().cpu().float()
    beta = w.abs().mean().clamp_min(1e-8)
    wt = torch.round(torch.clamp(w / beta, -1, 1)).to(torch.int8)
    return wt, float(beta.item())


def encode_block5(wt):
    flat = wt.reshape(-1).cpu().numpy().astype(np.int8)
    original_numel = flat.size

    pad = (-original_numel) % 5
    if pad > 0:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int8)])

    digits = np.zeros_like(flat, dtype=np.uint8)
    digits[flat == 1] = 1
    digits[flat == -1] = 2

    g = digits.reshape(-1, 5).astype(np.uint16)

    idx = (
        g[:, 0] * 81 +
        g[:, 1] * 27 +
        g[:, 2] * 9 +
        g[:, 3] * 3 +
        g[:, 4]
    ).astype(np.uint8)

    return idx, original_numel, pad


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    config = Config()
    config.vocab_size = vocab_size()

    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).cpu()
    model = replace_linear_with_ternary(model, config).cpu()

    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)

    manifest = {
        "checkpoint": CHECKPOINT,
        "compressed_layers": [],
        "uncompressed_tensors": [],
    }

    total_fp32_all = 0
    total_compressed_original = 0
    total_index_bytes = 0
    total_scale_bytes = 0
    total_uncompressed_bytes = 0

    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().cpu()
        original_bytes = tensor.numel() * 4
        total_fp32_all += original_bytes

        # Compress only large matrix weights
        if "weight" in name and tensor.ndim >= 2:
            wt, beta = ternarize_weight(tensor)
            idx, original_numel, pad = encode_block5(wt)

            safe = sanitize(name)

            idx_file = f"{safe}_idx_uint8.bin"
            scale_file = f"{safe}_scale_fp32.bin"

            idx.tofile(os.path.join(OUT_DIR, idx_file))
            np.array([beta], dtype=np.float32).tofile(os.path.join(OUT_DIR, scale_file))

            compressed_bytes = idx.nbytes + 4

            total_compressed_original += original_bytes
            total_index_bytes += idx.nbytes
            total_scale_bytes += 4

            manifest["compressed_layers"].append({
                "name": name,
                "shape": list(tensor.shape),
                "original_fp32_bytes": int(original_bytes),
                "index_bytes": int(idx.nbytes),
                "scale_bytes": 4,
                "compressed_bytes": int(compressed_bytes),
                "beta": beta,
                "index_file": idx_file,
                "scale_file": scale_file,
                "pad": int(pad),
                "compression_ratio": float(original_bytes / compressed_bytes),
            })

            print(f"[COMPRESS] {name}: {original_bytes/1024:.2f} KB -> {compressed_bytes/1024:.2f} KB")

        # Add uncompressed parts
        else:
            safe = sanitize(name)
            out_file = f"{safe}_fp32.bin"

            arr = tensor.float().numpy()
            arr.tofile(os.path.join(OUT_DIR, out_file))

            total_uncompressed_bytes += arr.nbytes

            manifest["uncompressed_tensors"].append({
                "name": name,
                "shape": list(tensor.shape),
                "original_fp32_bytes": int(original_bytes),
                "stored_bytes": int(arr.nbytes),
                "stored_dtype": "fp32",
                "file": out_file,
            })

            print(f"[KEEP FP32] {name}: {arr.nbytes/1024:.2f} KB")

    total_compressed_bytes = total_index_bytes + total_scale_bytes
    total_full_deploy_bytes = total_compressed_bytes + total_uncompressed_bytes

    manifest["summary"] = {
        "total_original_fp32_mb_all_tensors": total_fp32_all / (1024 * 1024),
        "compressed_layer_original_fp32_mb": total_compressed_original / (1024 * 1024),
        "total_index_mb": total_index_bytes / (1024 * 1024),
        "total_scale_mb": total_scale_bytes / (1024 * 1024),
        "total_compressed_weight_mb": total_compressed_bytes / (1024 * 1024),
        "total_uncompressed_tensor_mb": total_uncompressed_bytes / (1024 * 1024),
        "total_full_deployable_mb": total_full_deploy_bytes / (1024 * 1024),
        "overall_compression_ratio_vs_full_fp32": total_fp32_all / total_full_deploy_bytes,
        "num_compressed_layers": len(manifest["compressed_layers"]),
        "num_uncompressed_tensors": len(manifest["uncompressed_tensors"]),
    }

    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nSaved:", OUT_DIR)
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()