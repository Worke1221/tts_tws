import os
import json
import torch
import numpy as np

from config_tts import Config
from data_libritts import vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_layers import replace_linear_with_ternary, replace_ternary_with_binary_tws


CHECKPOINT = "fastspeech2_binary_final.pth"
OUT_DIR = "binary_indexed_export"


def sanitize(name):
    return name.replace(".", "_").replace("/", "_")


def should_pack_binary(name, tensor):
    """
    Pack Binary TWS matrices and normal weight matrices.

    Binary TWS layers store their two binary matrices as:
        W_b1
        W_b2

    These are the important tensors to pack.
    """
    if tensor.ndim < 2:
        return False

    if name.endswith("W_b1") or name.endswith("W_b2"):
        return True

    if name.endswith("weight"):
        return True

    return False

def binarize_weight(w):
    """
    Convert FP32/latent weight to binary {-1, +1}.

    beta = mean(abs(W))
    B = sign(W)
    Stored bit:
        +1 -> 1
        -1 -> 0
    """
    w = w.detach().cpu().float()
    beta = w.abs().mean().clamp_min(1e-8)

    b = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
    bits = (b > 0).to(torch.uint8)

    return bits, float(beta.item())


def pack_bits_uint8(bits):
    """
    Pack 8 binary values into one uint8.

    bits shape: any shape, values 0 or 1.
    Output:
        packed uint8 array
        original_numel
        pad
    """
    flat = bits.reshape(-1).cpu().numpy().astype(np.uint8)
    original_numel = flat.size

    pad = (-original_numel) % 8
    if pad > 0:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])

    groups = flat.reshape(-1, 8)

    packed = (
        (groups[:, 0] << 0)
        | (groups[:, 1] << 1)
        | (groups[:, 2] << 2)
        | (groups[:, 3] << 3)
        | (groups[:, 4] << 4)
        | (groups[:, 5] << 5)
        | (groups[:, 6] << 6)
        | (groups[:, 7] << 7)
    ).astype(np.uint8)

    return packed, int(original_numel), int(pad)


def unpack_bits_uint8(packed, original_numel):
    """
    Decode packed uint8 back to binary bits.
    Useful for verification.
    """
    packed = packed.astype(np.uint8)
    bits = np.zeros((packed.size, 8), dtype=np.uint8)

    for i in range(8):
        bits[:, i] = (packed >> i) & 1

    return bits.reshape(-1)[:original_numel]


def save_uncompressed(name, tensor, out_dir):
    safe = sanitize(name)
    out_file = f"{safe}_fp32.bin"
    path = os.path.join(out_dir, out_file)

    arr = tensor.detach().cpu().float().numpy()
    arr.tofile(path)

    return out_file, arr.nbytes


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    config = Config()
    config.vocab_size = vocab_size()

    print("Loading binary TWS model:", CHECKPOINT)

    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).cpu()

    # Build same binary architecture used during evaluation/training
    model = replace_linear_with_ternary(model, config).cpu()
    model = replace_ternary_with_binary_tws(model, config).cpu()

    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)

    manifest = {
        "checkpoint": CHECKPOINT,
        "format": "binary bit-packed export",
        "packing": "8 binary weights per uint8",
        "bit_mapping": {
            "+1": 1,
            "-1": 0
        },
        "packed_layers": [],
        "uncompressed_tensors": []
    }

    total_original_fp32_bytes = 0
    total_packed_original_fp32_bytes = 0
    total_packed_bytes = 0
    total_scale_bytes = 0
    total_uncompressed_bytes = 0

    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().cpu()
        original_bytes = tensor.numel() * 4
        total_original_fp32_bytes += original_bytes

        if should_pack_binary(name, tensor):
            bits, beta = binarize_weight(tensor)
            packed, original_numel, pad = pack_bits_uint8(bits)

            # verification
            decoded = unpack_bits_uint8(packed, original_numel)
            ok = np.array_equal(decoded, bits.reshape(-1).numpy().astype(np.uint8))

            safe = sanitize(name)

            packed_file = f"{safe}_binary_packed_uint8.bin"
            scale_file = f"{safe}_scale_fp32.bin"

            packed.tofile(os.path.join(OUT_DIR, packed_file))
            np.array([beta], dtype=np.float32).tofile(os.path.join(OUT_DIR, scale_file))

            packed_bytes = packed.nbytes
            scale_bytes = 4
            compressed_bytes = packed_bytes + scale_bytes

            total_packed_original_fp32_bytes += original_bytes
            total_packed_bytes += packed_bytes
            total_scale_bytes += scale_bytes

            manifest["packed_layers"].append({
                "name": name,
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
                "original_fp32_bytes": int(original_bytes),
                "packed_bytes": int(packed_bytes),
                "scale_bytes": int(scale_bytes),
                "compressed_bytes": int(compressed_bytes),
                "beta": beta,
                "packed_file": packed_file,
                "scale_file": scale_file,
                "original_numel": int(original_numel),
                "pad": int(pad),
                "decode_check": bool(ok),
                "compression_ratio_vs_fp32": float(original_bytes / max(compressed_bytes, 1))
            })

            print(
                f"[PACK BINARY] {name}: "
                f"{original_bytes/1024:.2f} KB -> {compressed_bytes/1024:.2f} KB | "
                f"ratio={original_bytes/max(compressed_bytes,1):.2f}x | check={ok}"
            )

        else:
            out_file, nbytes = save_uncompressed(name, tensor, OUT_DIR)
            total_uncompressed_bytes += nbytes

            manifest["uncompressed_tensors"].append({
                "name": name,
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
                "original_fp32_bytes": int(original_bytes),
                "stored_bytes": int(nbytes),
                "stored_dtype": "fp32",
                "file": out_file
            })

            print(f"[KEEP FP32] {name}: {nbytes/1024:.2f} KB")

    total_binary_weight_bytes = total_packed_bytes + total_scale_bytes
    total_full_deployable_bytes = total_binary_weight_bytes + total_uncompressed_bytes

    manifest["summary"] = {
        "total_original_fp32_bytes_all_tensors": int(total_original_fp32_bytes),
        "total_original_fp32_mb_all_tensors": total_original_fp32_bytes / (1024 * 1024),

        "packed_layer_original_fp32_bytes": int(total_packed_original_fp32_bytes),
        "packed_layer_original_fp32_mb": total_packed_original_fp32_bytes / (1024 * 1024),

        "total_packed_binary_bytes": int(total_packed_bytes),
        "total_scale_bytes": int(total_scale_bytes),
        "total_binary_weight_bytes": int(total_binary_weight_bytes),
        "total_binary_weight_mb": total_binary_weight_bytes / (1024 * 1024),

        "total_uncompressed_tensor_bytes": int(total_uncompressed_bytes),
        "total_uncompressed_tensor_mb": total_uncompressed_bytes / (1024 * 1024),

        "total_full_deployable_bytes": int(total_full_deployable_bytes),
        "total_full_deployable_mb": total_full_deployable_bytes / (1024 * 1024),

        "overall_compression_ratio_vs_full_fp32": float(
            total_original_fp32_bytes / max(total_full_deployable_bytes, 1)
        ),

        "num_packed_layers": len(manifest["packed_layers"]),
        "num_uncompressed_tensors": len(manifest["uncompressed_tensors"])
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