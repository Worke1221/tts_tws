# 03_convert_tws_binary.py

import torch

from config_tts import Config
from data_libritts import vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_layers import replace_linear_with_ternary, replace_ternary_with_binary_tws


def main():
    config = Config()
    config.vocab_size = vocab_size()
    device = config.device

    print("=" * 70)
    print("STEP 3: Convert ternary student to TWS binary model")
    print("=" * 70)

    ckpt = torch.load("student_ternary_distilled.pth", map_location=device)

    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    model = replace_linear_with_ternary(model, config).to(device)
    model.load_state_dict(ckpt["model"], strict=True)

    model = replace_ternary_with_binary_tws(model, config).to(device)

    torch.save({
        "model": model.state_dict(),
        "config": vars(config),
        "vocab_size": config.vocab_size,
    }, "fastspeech2_binary_tws_init.pth")

    print("Saved: fastspeech2_binary_tws_init.pth")
    print("This checkpoint is initialized from ternary weights using TWS.")


if __name__ == "__main__":
    main()
