# 08_apply_int_ptq.py
import torch
from config_tts import Config
from data_libritts import vocab_size
from model_fastspeech2 import FastSpeech2Acoustic
from quant_int import replace_linear_with_ptq


def build_and_save(num_bits: int):
    config = Config(); config.vocab_size = vocab_size(); device = config.device
    ckpt = torch.load("fastspeech2_teacher_fp32.pth", map_location=device)
    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model = replace_linear_with_ptq(model, config, num_bits=num_bits).to(device)
    out = f"fastspeech2_int{num_bits}_ptq.pth"
    torch.save({"model": model.state_dict(), "config": vars(config), "vocab_size": config.vocab_size, "quant_type": f"INT{num_bits}_PTQ_weight_only"}, out)
    print(f"Saved: {out}")

if __name__ == "__main__":
    build_and_save(8); build_and_save(4)
