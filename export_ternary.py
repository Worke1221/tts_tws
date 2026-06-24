import os
import json
import torch
import numpy as np

from config_tts import Config
from data_libritts import vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_layers import replace_linear_with_ternary


CHECKPOINT = "student_ternary_distilled.pth"
OUT_DIR = "ternary_full_deploy_export"


def sanitize(name: str) -> str:
    return name.replace(".", "_").replace("/", "_")


def should_compress(name: str, tensor: torch.Tensor) -> bool:
    """
    Compress large weight matrices.
    Keep bias, LayerNorm, and small 1D tensors uncompressed.
    """
    return ("weight" in name) and (tensor.ndim >= 2)


def ternarize_weight(w: torch.Tensor):
    """
    BitTTS/BitNet-style ternary quantization:
    beta = mean(abs(W))
    Wt = round(clip(W / beta, -1, 1))
    """
    w = w.detach().cpu().float()
    beta = w.abs().mean().clamp_min(1e-8)
    wt = torch.round(torch.clamp(w / beta, -1, 1)).to(torch.int8)
    return wt, float(beta.item())


def encode_ternary_block5(wt: torch.Tensor):
    """
    Encode every 5 ternary weights into one uint8.

    Mapping:
        0  -> 0
        +1 -> 1
        -1 -> 2
    """
    flat = wt.reshape(-1).cpu().numpy().astype(np.int8)
    original_numel = flat.size

    pad = (-original_numel) % 5
    if pad > 0:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int8)])

    digits = np.zeros_like(flat, dtype=np.uint8)
    digits[flat == 1] = 1
    digits[flat == -1] = 2

    groups = digits.reshape(-1, 5).astype(np.uint16)

    indices = (
        groups[:, 0] * 81
        + groups[:, 1] * 27
        + groups[:, 2] * 9
        + groups[:, 3] * 3
        + groups[:, 4]
    ).astype(np.uint8)

    return indices, int(original_numel), int(pad)


def save_uncompressed_tensor(name: str, tensor: torch.Tensor, out_dir: str):
    """
    Save non-compressed tensors as FP32 binary.
    For safer accuracy, keep these in FP32.
    Later you can change to FP16 if needed.
    """
    safe = sanitize(name)
    path = os.path.join(out_dir, f"{safe}_fp32.bin")

    arr = tensor.detach().cpu().float().numpy()
    arr.tofile(path)

    return path, arr.nbytes


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    config = Config()
    config.vocab_size = vocab_size()

    print("Loading:", CHECKPOINT)

    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).cpu()
    model = replace_linear_with_ternary(model, config).cpu()

    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)

    manifest = {
        "checkpoint": CHECKPOINT,
        "format": "full deployable ternary indexed export",
        "compressed_format": "5 ternary weights per uint8 index",
        "uncompressed_format": "FP32 binary",
        "compressed_layers": [],
        "uncompressed_tensors": [],
    }

    total_original_fp32_bytes = 0
    total_compressed_original_fp32_bytes = 0
    total_index_bytes = 0
    total_scale_bytes = 0
    total_uncompressed_bytes = 0

    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().cpu()
        original_fp32_bytes = tensor.numel() * 4
        total_original_fp32_bytes += original_fp32_bytes

        if should_compress(name, tensor):
            wt, beta = ternarize_weight(tensor)
            indices, original_numel, pad = encode_ternary_block5(wt)

            safe = sanitize(name)
            index_file = f"{safe}_idx_uint8.bin"
            index_path = os.path.join(OUT_DIR, index_file)
            indices.tofile(index_path)

            scale_file = f"{safe}_scale_fp32.bin"
            scale_path = os.path.join(OUT_DIR, scale_file)
            np.array([beta], dtype=np.float32).tofile(scale_path)

            total_compressed_original_fp32_bytes += original_fp32_bytes
            total_index_bytes += indices.nbytes
            total_scale_bytes += 4

            layer_info = {
                "name": name,
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
                "beta": beta,
                "index_file": index_file,
                "scale_file": scale_file,
                "original_numel": original_numel,
                "num_indices": int(indices.size),
                "pad": pad,
                "original_fp32_bytes": int(original_fp32_bytes),
                "index_bytes": int(indices.nbytes),
                "scale_bytes": 4,
                "compressed_bytes": int(indices.nbytes + 4),
                "compression_ratio_vs_fp32": float(original_fp32_bytes / max(indices.nbytes + 4, 1)),
            }

            manifest["compressed_layers"].append(layer_info)

            print(
                f"[COMPRESS] {name} | "
                f"FP32={original_fp32_bytes/1024:.2f} KB | "
                f"indexed={(indices.nbytes+4)/1024:.2f} KB"
            )

        else:
            path, nbytes = save_uncompressed_tensor(name, tensor, OUT_DIR)
            total_uncompressed_bytes += nbytes

            info = {
                "name": name,
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
                "file": os.path.basename(path),
                "original_fp32_bytes": int(original_fp32_bytes),
                "stored_bytes": int(nbytes),
                "stored_dtype": "fp32",
            }

            manifest["uncompressed_tensors"].append(info)

            print(
                f"[KEEP FP32] {name} | "
                f"size={nbytes/1024:.2f} KB"
            )

    total_compressed_bytes = total_index_bytes + total_scale_bytes
    total_deployable_bytes = total_compressed_bytes + total_uncompressed_bytes

    manifest["summary"] = {
        "total_original_fp32_bytes_all_tensors": int(total_original_fp32_bytes),
        "total_original_fp32_mb_all_tensors": total_original_fp32_bytes / (1024 * 1024),

        "compressed_layer_original_fp32_bytes": int(total_compressed_original_fp32_bytes),
        "compressed_layer_original_fp32_mb": total_compressed_original_fp32_bytes / (1024 * 1024),

        "total_index_bytes": int(total_index_bytes),
        "total_scale_bytes": int(total_scale_bytes),
        "total_compressed_weight_bytes": int(total_compressed_bytes),
        "total_compressed_weight_mb": total_compressed_bytes / (1024 * 1024),

        "total_uncompressed_tensor_bytes": int(total_uncompressed_bytes),
        "total_uncompressed_tensor_mb": total_uncompressed_bytes / (1024 * 1024),

        "total_full_deployable_bytes": int(total_deployable_bytes),
        "total_full_deployable_mb": total_deployable_bytes / (1024 * 1024),

        "overall_compression_ratio_vs_full_fp32": float(
            total_original_fp32_bytes / max(total_deployable_bytes, 1)
        ),

        "num_compressed_layers": len(manifest["compressed_layers"]),
        "num_uncompressed_tensors": len(manifest["uncompressed_tensors"]),
    }

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nSaved:", OUT_DIR)
    print("Manifest:", manifest_path)
    print("\nSummary:")
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()