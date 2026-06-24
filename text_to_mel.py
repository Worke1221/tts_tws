import torch
import os
import argparse

from config_tts import Config
from model_fastspeech2 import FastSpeech2Acoustic
from data_libritts import vocab_size, text_to_sequence


def load_model(checkpoint_path, device):
    config = Config()
    config.vocab_size = vocab_size()

    model = FastSpeech2Acoustic(config, vocab_size=config.vocab_size).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(ckpt["model"])
    model.eval()

    return model


def synthesize(model, text, device):
    text_ids = torch.LongTensor(text_to_sequence(text)).unsqueeze(0).to(device)

    text_mask = torch.ones_like(text_ids).bool()

    with torch.no_grad():
        # ✅ Let model predict duration internally
        mel_pred, _ = model.inference(text_ids, text_mask)

    return mel_pred.squeeze(0).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="vocoder_mel_exports")
    parser.add_argument("--checkpoint", type=str, default="fastspeech2_teacher_fp32.pth")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.checkpoint, device)

    mel = synthesize(model, args.text, device)

    out_path = os.path.join(args.out_dir, "sample.pt")
    torch.save(mel, out_path)

    print(f"Saved mel: {out_path}")


if __name__ == "__main__":
    main()