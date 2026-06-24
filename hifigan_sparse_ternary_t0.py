#!/usr/bin/env python3
import argparse
import os

import torch


DEFAULT_CKPT_IN = "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal.pth.tar"
DEFAULT_CKPT_OUT = "/data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal_conv_sparse_t0_packed.pth.tar"

BLOCK_SIZE = 5


def pack_ternary(q: torch.Tensor) -> tuple[torch.Tensor, int]:
    """
    Pack ternary values {-1, 0, +1} into uint8 indices.

    Mapping:
        0  -> digit 0
        +1 -> digit 1
        -1 -> digit 2

    Every 5 ternary values fit into one byte because 3^5 = 243.
    """
    q = q.contiguous().view(-1).to(torch.int8)
    original_numel = q.numel()

    pad_len = (-original_numel) % BLOCK_SIZE
    if pad_len:
        q = torch.cat([q, torch.zeros(pad_len, dtype=torch.int8)])

    digits = torch.zeros_like(q, dtype=torch.int64)
    digits[q == 1] = 1
    digits[q == -1] = 2
    digits = digits.view(-1, BLOCK_SIZE)

    powers = torch.tensor([3 ** i for i in range(BLOCK_SIZE)], dtype=torch.int64)
    packed = (digits * powers).sum(dim=1).to(torch.uint8)
    return packed, pad_len


def unpack_ternary(packed: torch.Tensor, shape, numel: int) -> torch.Tensor:
    idx = packed.contiguous().view(-1).to(torch.int64)

    digits = []
    for _ in range(BLOCK_SIZE):
        digits.append(idx % 3)
        idx = idx // 3

    digits = torch.stack(digits, dim=1).reshape(-1)[:numel]

    q = torch.zeros_like(digits, dtype=torch.int8)
    q[digits == 1] = 1
    q[digits == 2] = -1
    return q.view(*shape)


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


def sparse_ternarize_weight(
    w: torch.Tensor,
    threshold_mult: float = 0.0,
    per_channel: bool = True,
    eps: float = 1e-8,
):
    """
    Sparse ternary quantization:
        scale = mean(abs(W))
        threshold = threshold_mult * scale
        Q = +1 if W > threshold
        Q =  0 if abs(W) <= threshold
        Q = -1 if W < -threshold

    With threshold_mult=0, only exact zeros become ternary zero.
    """
    w_fp32 = w.detach().cpu().float()

    if per_channel and w_fp32.ndim >= 2:
        reduce_dims = tuple(range(1, w_fp32.ndim))
        scale = w_fp32.abs().mean(dim=reduce_dims, keepdim=True).clamp_min(eps).float()
    else:
        scale = w_fp32.abs().mean().clamp_min(eps).float()

    threshold = threshold_mult * scale

    q = torch.zeros_like(w_fp32, dtype=torch.int8)
    q[w_fp32 > threshold] = 1
    q[w_fp32 < -threshold] = -1

    packed, pad_len = pack_ternary(q)
    return packed, scale, list(w.shape), w.numel(), pad_len, q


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
        description="Pack HiFi-GAN generator weights as sparse ternary storage."
    )
    parser.add_argument("--input", default=DEFAULT_CKPT_IN, help="Input HiFi-GAN checkpoint.")
    parser.add_argument("--output", default=DEFAULT_CKPT_OUT, help="Output packed sparse ternary checkpoint.")
    parser.add_argument(
        "--threshold-mult",
        type=float,
        default=0.0,
        help="Sparse threshold multiplier t. threshold = t * mean(abs(weight)).",
    )
    parser.add_argument(
        "--per-tensor",
        action="store_true",
        help="Use one scale per tensor instead of per output channel.",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip pack/unpack verification.")
    args = parser.parse_args()

    print("Loading:", args.input)
    print("Sparse threshold multiplier t:", args.threshold_mult)

    ckpt = safe_torch_load(args.input, map_location="cpu")
    state, checkpoint_format = extract_generator_state(ckpt)

    packed_state = {}
    quant_meta = {}

    original_weight_bytes = 0
    packed_weight_bytes = 0
    scale_bytes = 0
    quantized_count = 0

    total_neg = 0
    total_zero = 0
    total_pos = 0

    for name, value in state.items():
        if should_quantize(name, value):
            packed, scale, shape, numel, pad_len, q_ref = sparse_ternarize_weight(
                value,
                threshold_mult=args.threshold_mult,
                per_channel=not args.per_tensor,
            )

            if not args.no_verify:
                q_restored = unpack_ternary(packed, shape, numel)
                if not torch.equal(q_ref, q_restored):
                    raise RuntimeError(f"Pack/unpack verification failed for {name}")

            packed_state[name] = packed

            neg = int((q_ref == -1).sum().item())
            zero = int((q_ref == 0).sum().item())
            pos = int((q_ref == 1).sum().item())

            scale_nbytes = scale.numel() * scale.element_size()
            original_nbytes = value.numel() * value.element_size()
            packed_nbytes = packed.numel() * packed.element_size()

            quant_meta[name] = {
                "scale": scale,
                "shape": torch.tensor(shape, dtype=torch.int32),
                "numel": torch.tensor(numel, dtype=torch.int64),
                "pad_len": torch.tensor(pad_len, dtype=torch.int32),
                "threshold_mult": torch.tensor(args.threshold_mult, dtype=torch.float32),
                "original_dtype": str(value.dtype),
                "packed_dtype": "torch.uint8",
                "quantization": "sparse_ternary_threshold_mean_abs",
                "scale_mode": "per_tensor" if args.per_tensor else "per_output_channel",
                "packing": "five_ternary_values_per_uint8_base3",
                "value_mapping": {"0": 0, "+1": 1, "-1": 2},
                "counts": {"neg": neg, "zero": zero, "pos": pos},
            }

            original_weight_bytes += original_nbytes
            packed_weight_bytes += packed_nbytes
            scale_bytes += scale_nbytes
            quantized_count += 1

            total_neg += neg
            total_zero += zero
            total_pos += pos

            print(
                f"packed {name}: "
                f"{tuple(shape)} {value.dtype} -> uint8[{packed.numel()}], "
                f"scale[{scale.numel()}], zero={zero / max(numel, 1):.3%}"
            )
        else:
            packed_state[name] = value

    out = {
        "generator_sparse_ternary_packed": packed_state,
        "quant_meta": quant_meta,
        "checkpoint_format": checkpoint_format,
        "source_checkpoint": args.input,
        "threshold_mult": args.threshold_mult,
        "note": (
            "Packed sparse ternary weights. Normal PyTorch HiFi-GAN inference cannot load "
            "these weights directly. Unpack/dequantize first or use custom sparse ternary kernels."
        ),
    }

    torch.save(out, args.output)

    total_stored_quantized_bytes = packed_weight_bytes + scale_bytes

    print()
    print("Saved:", args.output)
    print("Quantized tensors:", quantized_count)
    print("Original quantized weight bytes:", original_weight_bytes)
    print("Packed sparse ternary index bytes:", packed_weight_bytes)
    print("Scale bytes:", scale_bytes)
    print("Packed + scale bytes:", total_stored_quantized_bytes)

    if original_weight_bytes > 0:
        print(
            "Packed-index/original quantized-weight ratio: "
            f"{packed_weight_bytes / original_weight_bytes:.4f}"
        )
        print(
            "Packed+scale/original quantized-weight ratio: "
            f"{total_stored_quantized_bytes / original_weight_bytes:.4f}"
        )

    total_values = total_neg + total_zero + total_pos
    if total_values > 0:
        print(
            "Sparse ternary distribution: "
            f"-1={total_neg / total_values:.3%}, "
            f"0={total_zero / total_values:.3%}, "
            f"+1={total_pos / total_values:.3%}"
        )

    if os.path.exists(args.input):
        print(f"Input file size:  {os.path.getsize(args.input) / 1024 / 1024:.2f} MiB")
    if os.path.exists(args.output):
        print(f"Output file size: {os.path.getsize(args.output) / 1024 / 1024:.2f} MiB")


if __name__ == "__main__":
    main()
