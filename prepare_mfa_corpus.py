import os
import shutil
from pathlib import Path

LIBRITTS_ROOT = "/data/disk0/Home/worke/miniconda3/envs/whisper/ternary/LibriTTS/train-clean-100"
OUT_DIR = "/tmp/worke/mfa_corpus"
MAX_UTTS = 3000

os.makedirs(OUT_DIR, exist_ok=True)

count = 0

for wav_path in sorted(Path(LIBRITTS_ROOT).rglob("*.wav")):
    base = wav_path.with_suffix("")
    text_path = Path(str(base) + ".normalized.txt")

    if not text_path.exists():
        text_path = Path(str(base) + ".original.txt")

    if not text_path.exists():
        continue

    text = text_path.read_text(encoding="utf-8").strip()
    if not text:
        continue

    speaker = wav_path.parts[-3]
    speaker_dir = Path(OUT_DIR) / speaker
    speaker_dir.mkdir(parents=True, exist_ok=True)

    utt_id = wav_path.stem

    shutil.copy2(wav_path, speaker_dir / f"{utt_id}.wav")
    (speaker_dir / f"{utt_id}.lab").write_text(text, encoding="utf-8")

    count += 1
    if MAX_UTTS is not None and count >= MAX_UTTS:
        break

print(f"Prepared {count} utterances for MFA at {OUT_DIR}")
