from pathlib import Path
import soundfile as sf

CORPUS = Path("/tmp/worke/mfa_corpus")
bad = []

for wav in sorted(CORPUS.rglob("*.wav")):
    try:
        info = sf.info(str(wav))
        if info.frames <= 0:
            bad.append((wav, "zero frames"))
    except Exception as e:
        bad.append((wav, str(e)))

print(f"Found {len(bad)} bad wav files")

bad_list = CORPUS / "bad_wavs.txt"
with open(bad_list, "w", encoding="utf-8") as f:
    for wav, err in bad:
        f.write(f"{wav}\t{err}\n")

for wav, err in bad:
    lab = wav.with_suffix(".lab")
    print("Removing:", wav)
    wav.unlink(missing_ok=True)
    lab.unlink(missing_ok=True)

print(f"Saved bad wav list to: {bad_list}")
print("Remaining wavs:", len(list(CORPUS.rglob('*.wav'))))
print("Remaining labs:", len(list(CORPUS.rglob('*.lab'))))
