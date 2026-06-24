# pack_hifigan_int4.py
import os
import torch

CKPT_IN = "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal.pth.tar"
CKPT_OUT = "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal_conv_int4_packed.pth.tar"

PACK_ONLY_WEIGHTS = True
VERIFY = True
PER_CHANNEL = True


def pack_int4_signed(q: torch.Tensor) -> torch.Tensor:
    """
    Pack signed INT4 values [-8, 7] into uint8.
    First value goes in high nibble, second value in low nibble.
    """
    q = q.contiguous().view(-1).to(torch.int16)
    q = torch.clamp(q, -8, 7)

    # signed [-8, 7] -> unsigned [0, 15]
    u = (q + 8).to(torch.uint8)

    original_numel = u.numel()

    if original_numel % 2 == 1:
        u = torch.cat([u, torch.zeros(1, dtype=torch.uint8)])

    high = u[0::2] << 4
    low = u[1::2]
    packed = high | low

    return packed


def unpack_int4_signed(packed: torch.Tensor, shape, numel: int) -> torch.Tensor:
    """
    Unpack uint8-packed INT4 back to signed INT4 values [-8, 7].
    Must match pack_int4_signed.
    """
    packed = packed.contiguous().view(-1).to(torch.uint8)

    high = (packed >> 4) & 0x0F
    low = packed & 0x0F

    u = torch.empty(packed.numel() * 2, dtype=torch.uint8)
    u[0::2] = high
    u[1::2] = low

    u = u[:numel]

    q = u.to(torch.int16) - 8
    return q.to(torch.int8).view(*shape)


def should_quantize(name: str, tensor: torch.Tensor) -> bool:
    if not torch.is_tensor(tensor):
        return False

    if not tensor.is_floating_point():
        return False

    # Avoid packing bias, norm weights, etc.
    if PACK_ONLY_WEIGHTS and "weight" not in name:
        return False

    # Conv/linear weights are usually 2D or more.
    if tensor.ndim < 2:
        return False

    return True


def quantize_tensor_int4(w: torch.Tensor):
    """
    Symmetric INT4 quantization.

    Use per-output-channel scale for conv-like tensors. This is important for
    HiFi-GAN weight_norm tensors: per-tensor scaling can zero an entire
    weight_v output filter, and remove_weight_norm() then divides by zero.
    """
    w_fp32 = w.detach().cpu().float()

    if PER_CHANNEL and w_fp32.ndim >= 2:
        reduce_dims = tuple(range(1, w_fp32.ndim))
        max_abs = w_fp32.abs().amax(dim=reduce_dims, keepdim=True)
        scale = torch.where(
            max_abs > 0,
            max_abs / 7.0,
            torch.ones_like(max_abs),
        ).float()
    else:
        max_abs = w_fp32.abs().max()
        scale = (max_abs / 7.0).float() if max_abs.item() > 0 else torch.tensor(1.0)

    q = torch.round(w_fp32 / scale)
    q = torch.clamp(q, -8, 7).to(torch.int8)

    packed = pack_int4_signed(q)

    return packed, scale, list(w.shape), w.numel(), q


def main():
    print("Loading:", CKPT_IN)
    ckpt = torch.load(CKPT_IN, map_location="cpu")

    if isinstance(ckpt, dict) and "generator" in ckpt:
        state = ckpt["generator"]
        checkpoint_format = "wrapped_generator"
    else:
        state = ckpt
        checkpoint_format = "plain_state_dict"

    packed_state = {}
    quant_meta = {}

    original_weight_bytes = 0
    packed_weight_bytes = 0
    quantized_count = 0

    for name, value in state.items():
        if should_quantize(name, value):
            packed, scale, shape, numel, q_ref = quantize_tensor_int4(value)

            if VERIFY:
                q_restored = unpack_int4_signed(packed, shape, numel)
                if not torch.equal(q_ref, q_restored):
                    raise RuntimeError(f"Pack/unpack verification failed for {name}")

            packed_state[name] = packed

            quant_meta[name] = {
                "scale": scale,
                "shape": torch.tensor(shape, dtype=torch.int32),
                "numel": torch.tensor(numel, dtype=torch.int64),
                "original_dtype": str(value.dtype),
                "packed_dtype": "torch.uint8",
                "quantization": "symmetric_int4",
                "scale_mode": "per_output_channel" if PER_CHANNEL and value.ndim >= 2 else "per_tensor",
                "packing": "signed_int4_plus_8_high_low",
            }

            original_weight_bytes += value.numel() * value.element_size()
            packed_weight_bytes += packed.numel() * packed.element_size()
            quantized_count += 1

            print(
                f"packed {name}: "
                f"{tuple(shape)} {value.dtype} -> uint8[{packed.numel()}]"
            )
        else:
            packed_state[name] = value

    out = {
        "generator_int4_packed": packed_state,
        "quant_meta": quant_meta,
        "checkpoint_format": checkpoint_format,
        "source_checkpoint": CKPT_IN,
        "note": (
            "Packed signed INT4 weights. Normal PyTorch HiFi-GAN inference cannot load "
            "these weights directly. Unpack/dequantize first or use custom INT4 kernels."
        ),
    }

    torch.save(out, CKPT_OUT)

    print()
    print("Saved:", CKPT_OUT)
    print("Quantized tensors:", quantized_count)
    print("Original quantized weight bytes:", original_weight_bytes)
    print("Packed quantized weight bytes:", packed_weight_bytes)

    if original_weight_bytes > 0:
        ratio = packed_weight_bytes / original_weight_bytes
        print(f"Packed/original quantized-weight ratio: {ratio:.4f}")

    if os.path.exists(CKPT_IN):
        print(f"Input file size:  {os.path.getsize(CKPT_IN) / 1024 / 1024:.2f} MiB")

    if os.path.exists(CKPT_OUT):
        print(f"Output file size: {os.path.getsize(CKPT_OUT) / 1024 / 1024:.2f} MiB")


if __name__ == "__main__":
    main()
