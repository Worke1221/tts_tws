import os
import json
import torch
import numpy as np

from config_tts import Config
from data_libritts import vocab_size
from model_fastspeech2 import FastSpeech2Acoustic


# ============================================================
# INT4 PACKED EXPORT
# ============================================================
# Purpose:
#   Export INT4 deployable weights from your FastSpeech2 model.
#
# Meaning:
#   FP32 weight matrix
#       -> quantize to signed INT4 range [-8, 7]
#       -> pack two INT4 weights into one uint8 byte
#       -> keep bias / LayerNorm / 1D tensors as FP32
#
# Output:
#   int4_packed_export/
#       manifest.json
#       *_int4_packed_uint8.bin
#       *_scale_fp32.bin
#       *_fp32.bin
# ============================================================


CHECKPOINT = "fastspeech2_int4_qat.pth"
OUT_DIR = "int4_packed_export"


def sanitize(name: str) -> str:
    return name.replace(".", "_").replace("/", "_")


def should_pack_int4(name: str, tensor: torch.Tensor) -> bool:
    """
    Pack only large weight tensors.

    We keep:
      - bias
      - LayerNorm weights/biases
      - 1D tensors

    We pack:
      - Linear/embedding/mel weight matrices
      - tensor.ndim >= 2 and name ends with "weight"
    """
    if tensor.ndim < 2:
        return False

    if name.endswith("weight"):
        return True

    return False


def quantize_to_int4(w: torch.Tensor):
    """
    Symmetric signed INT4 quantization.

    INT4 signed range:
        -8 to +7

    Scale:
        scale = max(abs(W)) / 7

    Quantization:
        q = round(W / scale)
        q = clamp(q, -8, 7)

    Returns:
        q: int8 tensor containing INT4 values in [-8, 7]
        scale: FP32 scale value
    """
    w = w.detach().cpu().float()

    max_abs = w.abs().max().clamp_min(1e-8)
    scale = max_abs / 7.0

    q = torch.round(w / scale).clamp(-8, 7).to(torch.int8)

    return q, float(scale.item())


def pack_int4(q: torch.Tensor):
    """
    Pack two signed INT4 values into one uint8 byte.

    Input:
        q values in [-8, 7]

    Signed INT4 is represented using lower 4 bits:
        -8 -> 8
        -7 -> 9
        ...
        -1 -> 15
         0 -> 0
         1 -> 1
         ...
         7 -> 7

    Byte layout:
        low nibble  = first INT4
        high nibble = second INT4

    Example:
        q0, q1 -> byte = q0_unsigned | (q1_unsigned << 4)
    """
    flat = q.reshape(-1).cpu().numpy().astype(np.int8)
    original_numel = flat.size

    pad = (-original_numel) % 2
    if pad > 0:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int8)])

    # Convert signed INT4 [-8,7] into unsigned nibble [0,15]
    unsigned_nibble = (flat & 0x0F).astype(np.uint8)

    packed = (
        (unsigned_nibble[0::2] & 0x0F)
        | ((unsigned_nibble[1::2] & 0x0F) << 4)
    ).astype(np.uint8)

    return packed, int(original_numel), int(pad)


def unpack_int4(packed: np.ndarray, original_numel: int):
    """
    Decode packed uint8 back to signed INT4 values.

    This is used only to verify correctness of packing.
    """
    packed = packed.astype(np.uint8)

    low = packed & 0x0F
    high = (packed >> 4) & 0x0F

    vals = np.empty(packed.size * 2, dtype=np.int8)
    vals[0::2] = low.astype(np.int8)
    vals[1::2] = high.astype(np.int8)

    # Convert unsigned nibble [0,15] back to signed INT4 [-8,7]
    vals[vals >= 8] -= 16

    return vals[:original_numel]


def save_uncompressed(name: str, tensor: torch.Tensor, out_dir: str):
    """
    Save non-packed tensors as FP32 binary.
    """
    safe = sanitize(name)
    out_file = f"{safe}_fp32.bin"
    out_path = os.path.join(out_dir, out_file)

    arr = tensor.detach().cpu().float().numpy()
    arr.tofile(out_path)

    return out_file, arr.nbytes


def load_checkpoint_model():
    """
    Load your FastSpeech2 acoustic model.

    This script does not require replace_linear_with_ptq.
    It loads the checkpoint with strict=False so it can still continue
    if the checkpoint has some extra QAT-related keys.
    """
    config = Config()
    config.vocab_size = vocab_size()

    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).cpu()

    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}\n"
            f"Current folder: {os.getcwd()}\n"
            f"Please run from the folder containing {CHECKPOINT}, or edit CHECKPOINT path."
        )

    ckpt = torch.load(CHECKPOINT, map_location="cpu")

    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt

    missing, unexpected = model.load_state_dict(state, strict=False)

    print("Loaded checkpoint:", CHECKPOINT)
    print("Missing keys:", len(missing))
    print("Unexpected keys:", len(unexpected))

    if len(missing) > 0:
        print("First missing keys:", missing[:10])

    if len(unexpected) > 0:
        print("First unexpected keys:", unexpected[:10])

    return model


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("INT4 Packed Export")
    print("=" * 70)

    model = load_checkpoint_model()

    manifest = {
        "checkpoint": CHECKPOINT,
        "format": "signed INT4 packed export",
        "packing": "2 signed INT4 weights per uint8",
        "int4_range": [-8, 7],
        "packed_layers": [],
        "uncompressed_tensors": [],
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

        if should_pack_int4(name, tensor):
            q, scale = quantize_to_int4(tensor)
            packed, original_numel, pad = pack_int4(q)

            decoded = unpack_int4(packed, original_numel)
            q_flat = q.reshape(-1).cpu().numpy().astype(np.int8)
            decode_ok = np.array_equal(decoded, q_flat)

            safe = sanitize(name)

            packed_file = f"{safe}_int4_packed_uint8.bin"
            scale_file = f"{safe}_scale_fp32.bin"

            packed_path = os.path.join(OUT_DIR, packed_file)
            scale_path = os.path.join(OUT_DIR, scale_file)

            packed.tofile(packed_path)
            np.array([scale], dtype=np.float32).tofile(scale_path)

            packed_bytes = packed.nbytes
            scale_bytes = 4
            compressed_bytes = packed_bytes + scale_bytes

            total_packed_original_fp32_bytes += original_bytes
            total_packed_bytes += packed_bytes
            total_scale_bytes += scale_bytes

            layer_info = {
                "name": name,
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
                "original_fp32_bytes": int(original_bytes),
                "packed_bytes": int(packed_bytes),
                "scale_bytes": int(scale_bytes),
                "compressed_bytes": int(compressed_bytes),
                "scale": float(scale),
                "packed_file": packed_file,
                "scale_file": scale_file,
                "original_numel": int(original_numel),
                "pad": int(pad),
                "decode_check": bool(decode_ok),
                "compression_ratio_vs_fp32": float(
                    original_bytes / max(compressed_bytes, 1)
                ),
            }

            manifest["packed_layers"].append(layer_info)

            print(
                f"[PACK INT4] {name}: "
                f"{original_bytes / 1024:.2f} KB -> "
                f"{compressed_bytes / 1024:.2f} KB | "
                f"ratio={layer_info['compression_ratio_vs_fp32']:.2f}x | "
                f"check={decode_ok}"
            )

        else:
            out_file, stored_bytes = save_uncompressed(name, tensor, OUT_DIR)
            total_uncompressed_bytes += stored_bytes

            info = {
                "name": name,
                "shape": list(tensor.shape),
                "numel": int(tensor.numel()),
                "original_fp32_bytes": int(original_bytes),
                "stored_bytes": int(stored_bytes),
                "stored_dtype": "fp32",
                "file": out_file,
            }

            manifest["uncompressed_tensors"].append(info)

            print(
                f"[KEEP FP32] {name}: "
                f"{stored_bytes / 1024:.2f} KB"
            )

    total_int4_weight_bytes = total_packed_bytes + total_scale_bytes
    total_full_deployable_bytes = total_int4_weight_bytes + total_uncompressed_bytes

    manifest["summary"] = {
        "total_original_fp32_bytes_all_tensors": int(total_original_fp32_bytes),
        "total_original_fp32_mb_all_tensors": total_original_fp32_bytes / (1024 * 1024),

        "packed_layer_original_fp32_bytes": int(total_packed_original_fp32_bytes),
        "packed_layer_original_fp32_mb": total_packed_original_fp32_bytes / (1024 * 1024),

        "total_packed_int4_bytes": int(total_packed_bytes),
        "total_scale_bytes": int(total_scale_bytes),
        "total_int4_weight_bytes": int(total_int4_weight_bytes),
        "total_int4_weight_mb": total_int4_weight_bytes / (1024 * 1024),

        "total_uncompressed_tensor_bytes": int(total_uncompressed_bytes),
        "total_uncompressed_tensor_mb": total_uncompressed_bytes / (1024 * 1024),

        "total_full_deployable_bytes": int(total_full_deployable_bytes),
        "total_full_deployable_mb": total_full_deployable_bytes / (1024 * 1024),

        "overall_compression_ratio_vs_full_fp32": float(
            total_original_fp32_bytes / max(total_full_deployable_bytes, 1)
        ),

        "num_packed_layers": len(manifest["packed_layers"]),
        "num_uncompressed_tensors": len(manifest["uncompressed_tensors"]),
    }

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 70)
    print("Saved:", OUT_DIR)
    print("Manifest:", manifest_path)
    print("=" * 70)
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()