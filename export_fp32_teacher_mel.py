import torch
from model_fastspeech2 import FastSpeech2Acoustic
from config_tts import Config
from data_libritts import text_to_sequence
import os

# ensure folder exists
os.makedirs("vocoder_mel_exports/fp32", exist_ok=True)

# Load config and device
config = Config()
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load FP32 teacher
teacher_ckpt = "fastspeech2_teacher_fp32.pth"
teacher = FastSpeech2Acoustic(config, config.vocab_size).to(device)
checkpoint = torch.load(teacher_ckpt, map_location=device)
teacher.load_state_dict(checkpoint["model"])
teacher.eval()

# Sample text
text_sample = "This is a test for mel-to-wav conversion."
text_ids = torch.tensor(text_to_sequence(text_sample)).unsqueeze(0).to(device)

# Generate mel
mel_pred, dur_pred = teacher.inference(text_ids, alpha=1.0)  # [1, 80, T]

# Save mel
torch.save({
    "mel_pred": mel_pred.cpu(),
    "mel_gt": mel_pred.cpu(),
    "mel_mask": torch.ones(mel_pred.shape[0], mel_pred.shape[2])
}, "vocoder_mel_exports/fp32/sample_test.pt")

print("Saved sample mel to vocoder_mel_exports/fp32/sample_test.pt")