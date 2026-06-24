#!/usr/bin/env python3
import argparse
import os

import torch


DEFAULT_CKPT_IN = "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal.pth.tar"
DEFAULT_CKPT_OUT = "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal_conv_binary_tws_packed.pth.tar"


def pack_sign_bits(sign_tensor: torch.Tensor) -> torch.Tensor:
    """
    Pack binary signs into bits.

    Mapping:
        +1 -> bit 1
        -1 -> bit 0

    Bit order inside each byte is little-endian:
        first value -> bit 0, second value -> bit 1, ...
    """
    flat = sign_tensor.contiguous().view(-1)
    bits = (flat > 0).to(torch.uint8)

    original_numel = bits.numel()
    pad_len = (-original_numel) % 8
    if pad_len:
        bits = torch.cat([bits, torch.zeros(pad_len, dtype=torch.uint8)])

    bits = bits.view(-1, 8)
    powers = torch.tensor([1 << i for i in range(8)], dtype=torch.uint8)
    packed = (bits * powers).sum(dim=1).to(torch.uint8)
    return packed


def unpack_sign_bits(packed: torch.Tensor, shape, numel: int) -> torch.Tensor:
    """Unpack bit-packed signs back to {-1, +1}."""
    packed = packed.contiguous().view(-1).to(torch.uint8)
    bits = []
    for i in range(8):
        bits.append((packed >> i) & 1)
    bits = torch.stack(bits, dim=1).reshape(-1)[:numel]
    signs = torch.where(bits > 0, torch.ones_like(bits, dtype=torch.int8), -torch.ones_like(bits, dtype=torch.int8))
    return signs.view(*shape)


def should_quantize(name: str, tensor: torch.Tensor) -> bool:
    if not torch.is_tensor(tensor):
        return False
    if not tensor.is_floating_point():
        return False
    if "weight" not in name:
        return False
    if tensor.ndim < 2:
        return False
    return True


def _mean_abs_scale(w: torch.Tensor, per_channel: bool, eps: float):
    if per_channel and w.ndim >= 2:
        reduce_dims = tuple(range(1, w.ndim))
        return w.abs().mean(dim=reduce_dims, keepdim=True).clamp_min(eps).float()
    return w.abs().mean().clamp_min(eps).float()


def quantize_tensor_binary_tws(w: torch.Tensor, per_channel: bool = True, eps: float = 1e-8):
    """
    PTQ Binary/TWS approximation with two binary bases:

        B1 = sign(W)
        alpha1 = mean(abs(W))
        R = W - alpha1 * B1
        B2 = sign(R)
        alpha2 = mean(abs(R))
        W_hat = alpha1 * B1 + alpha2 * B2

    This stores B1 and B2 bit-packed. For best quality, TWS usually benefits
    from KD/QAT fine-tuning, but this is a compact direct export.
    """
    w_fp32 = w.detach().cpu().float()

    b1 = torch.where(w_fp32 >= 0, torch.ones_like(w_fp32), -torch.ones_like(w_fp32))
    alpha1 = _mean_abs_scale(w_fp32, per_channel=per_channel, eps=eps)

    residual = w_fp32 - alpha1 * b1
    b2 = torch.where(residual >= 0, torch.ones_like(residual), -torch.ones_like(residual))
    alpha2 = _mean_abs_scale(residual, per_channel=per_channel, eps=eps)

    packed_b1 = pack_sign_bits(b1)
    packed_b2 = pack_sign_bits(b2)

    return packed_b1, packed_b2, alpha1, alpha2, list(w.shape), w.numel(), b1.to(torch.int8), b2.to(torch.int8)


def safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def extract_generator_state(ckpt):
    if isinstance(ckpt, dict) and "generator" in ckpt and isinstance(ckpt["generator"], dict):
        return ckpt["generator"], "wrapped_generator"
    return ckpt, "plain_state_dict"


def main():
    parser = argparse.ArgumentParser(
        description="Pack HiFi-GAN generator weights as Binary/TWS two-basis storage."
    )
    parser.add_argument("--input", default=DEFAULT_CKPT_IN, help="Input HiFi-GAN checkpoint.")
    parser.add_argument("--output", default=DEFAULT_CKPT_OUT, help="Output packed Binary/TWS checkpoint.")
    parser.add_argument(
        "--per-tensor",
        action="store_true",
        help="Use one alpha scale per tensor instead of per output channel.",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip pack/unpack verification.")
    args = parser.parse_args()

    print("Loading:", args.input)
    ckpt = safe_torch_load(args.input, map_location="cpu")
    state, checkpoint_format = extract_generator_state(ckpt)

    packed_state = {}
    quant_meta = {}

    original_weight_bytes = 0
    packed_weight_bytes = 0
    scale_bytes = 0
    quantized_count = 0
    total_positive_b1 = 0
    total_positive_b2 = 0
    total_values = 0

    for name, value in state.items():
        if should_quantize(name, value):
            packed_b1, packed_b2, alpha1, alpha2, shape, numel, b1_ref, b2_ref = quantize_tensor_binary_tws(
                value,
                per_channel=not args.per_tensor,
            )

            if not args.no_verify:
                b1_restored = unpack_sign_bits(packed_b1, shape, numel)
                b2_restored = unpack_sign_bits(packed_b2, shape, numel)
                if not torch.equal(b1_ref, b1_restored):
                    raise RuntimeError(f"B1 pack/unpack verification failed for {name}")
                if not torch.equal(b2_ref, b2_restored):
                    raise RuntimeError(f"B2 pack/unpack verification failed for {name}")

            packed_state[name] = {
                "b1_packed": packed_b1,
                "b2_packed": packed_b2,
            }

            alpha_bytes = alpha1.numel() * alpha1.element_size() + alpha2.numel() * alpha2.element_size()
            original_bytes = value.numel() * value.element_size()
            stored_bytes = packed_b1.numel() + packed_b2.numel()

            pos_b1 = int((b1_ref > 0).sum().item())
            pos_b2 = int((b2_ref > 0).sum().item())
            total_positive_b1 += pos_b1
            total_positive_b2 += pos_b2
            total_values += int(numel)

            quant_meta[name] = {
                "alpha1": alpha1,
                "alpha2": alpha2,
                "shape": torch.tensor(shape, dtype=torch.int32),
                "numel": torch.tensor(numel, dtype=torch.int64),
                "original_dtype": str(value.dtype),
                "packed_dtype": "torch.uint8",
                "quantization": "binary_tws_two_basis_residual_ptq",
                "scale_mode": "per_tensor" if args.per_tensor else "per_output_channel",
                "packing": "one_sign_per_bit_little_endian",
                "bit_mapping": {"+1": 1, "-1": 0},
                "counts": {
                    "b1_pos": pos_b1,
                    "b1_neg": int(numel - pos_b1),
                    "b2_pos": pos_b2,
                    "b2_neg": int(numel - pos_b2),
                },
            }

            original_weight_bytes += original_bytes
            packed_weight_bytes += stored_bytes
            scale_bytes += alpha_bytes
            quantized_count += 1

            print(
                f"packed {name}: "
                f"{tuple(shape)} {value.dtype} -> "
                f"b1_uint8[{packed_b1.numel()}] + b2_uint8[{packed_b2.numel()}], "
                f"alpha1[{alpha1.numel()}] alpha2[{alpha2.numel()}]"
            )
        else:
            packed_state[name] = value

    out = {
        "generator_binary_tws_packed": packed_state,
        "quant_meta": quant_meta,
        "checkpoint_format": checkpoint_format,
        "source_checkpoint": args.input,
        "note": (
            "Packed Binary/TWS weights. Normal PyTorch HiFi-GAN inference cannot load "
            "these weights directly. Unpack/reconstruct first or use custom Binary/TWS kernels."
        ),
    }

    torch.save(out, args.output)

    total_stored_quantized_bytes = packed_weight_bytes + scale_bytes

    print()
    print("Saved:", args.output)
    print("Quantized tensors:", quantized_count)
    print("Original quantized weight bytes:", original_weight_bytes)
    print("Packed binary basis bytes:", packed_weight_bytes)
    print("Scale alpha bytes:", scale_bytes)
    print("Packed + scale bytes:", total_stored_quantized_bytes)

    if original_weight_bytes > 0:
        print(
            "Packed-bases/original quantized-weight ratio: "
            f"{packed_weight_bytes / original_weight_bytes:.4f}"
        )
        print(
            "Packed+scale/original quantized-weight ratio: "
            f"{total_stored_quantized_bytes / original_weight_bytes:.4f}"
        )

    if total_values > 0:
        print(
            "Binary distribution: "
            f"B1(+1)={total_positive_b1 / total_values:.3%}, "
            f"B2(+1)={total_positive_b2 / total_values:.3%}"
        )

    if os.path.exists(args.input):
        print(f"Input file size:  {os.path.getsize(args.input) / 1024 / 1024:.2f} MiB")
    if os.path.exists(args.output):
        print(f"Output file size: {os.path.getsize(args.output) / 1024 / 1024:.2f} MiB")


if __name__ == "__main__":
    main()
