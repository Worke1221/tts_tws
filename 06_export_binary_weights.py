# 06_export_binary_weights.py
"""
Export TWS binary weights for FPGA/HLS experiments.

Outputs:
- .pt file with binary buffers and scale factors
- .bin files for each W_b1/W_b2 buffer as raw uint8 values {0,1}

This is not RTL. It is the hardware-interface export step.
"""

import os
import re
import torch

from config_tts import Config
from data_libritts import vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_layers import replace_linear_with_ternary, replace_ternary_with_binary_tws, BinaryLinear


def safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name)


def main():
    config = Config()
    config.vocab_size = vocab_size()
    device = "cpu"

    out_dir = "fpga_binary_export"
    os.makedirs(out_dir, exist_ok=True)

    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    model = replace_linear_with_ternary(model, config).to(device)
    model = replace_ternary_with_binary_tws(model, config).to(device)

    ckpt = torch.load("fastspeech2_binary_final.pth", map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    export = {}

    for name, module in model.named_modules():
        if isinstance(module, BinaryLinear):
            key = safe_name(name)
            W1 = module.W_b1.cpu().contiguous()
            W2 = module.W_b2.cpu().contiguous()

            W1.numpy().astype("uint8").tofile(os.path.join(out_dir, f"{key}_Wb1_uint1_as_uint8.bin"))
            W2.numpy().astype("uint8").tofile(os.path.join(out_dir, f"{key}_Wb2_uint1_as_uint8.bin"))

            export[name] = {
                "shape": list(W1.shape),
                "W_b1_file": f"{key}_Wb1_uint1_as_uint8.bin",
                "W_b2_file": f"{key}_Wb2_uint1_as_uint8.bin",
                "alpha1": float(module.alpha1.detach().cpu().item()),
                "alpha2": float(module.alpha2.detach().cpu().item()),
                "has_bias": module.bias is not None,
            }
            if module.bias is not None:
                bias = module.bias.detach().cpu().contiguous()
                bias.numpy().astype("float32").tofile(os.path.join(out_dir, f"{key}_bias_fp32.bin"))
                export[name]["bias_file"] = f"{key}_bias_fp32.bin"

    torch.save(export, os.path.join(out_dir, "binary_export_manifest.pt"))
    print(f"Exported {len(export)} binary layers to: {out_dir}")
    print("Saved manifest: fpga_binary_export/binary_export_manifest.pt")


if __name__ == "__main__":
    main()
