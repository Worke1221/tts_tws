import os
import json
from pathlib import Path
import textgrid
import soundfile as sf

MFA_CORPUS = Path("/tmp/worke/mfa_corpus")
MFA_ALIGNED = Path("/tmp/worke/mfa_aligned")
OUT_JSON = Path("/tmp/worke/preprocessed_libritts_clean/metadata_mfa_train_clean_100.json")

SAMPLE_RATE = 22050
HOP_LENGTH = 256

SILENCE_LABELS = {
    "",
    "sil",
    "sp",
    "spn",
    "<eps>",
}

def find_tier(tg, possible_names):
    names = [n.lower() for n in possible_names]
    for tier in tg.tiers:
        if tier.name.lower() in names:
            return tier
    return None

def interval_label(interval):
    mark = getattr(interval, "mark", "")
    if mark is None:
        return ""
    return str(mark).strip()

def interval_start(interval):
    return float(getattr(interval, "minTime"))

def interval_end(interval):
    return float(getattr(interval, "maxTime"))

def duration_to_frames(start, end):
    dur_sec = max(0.0, end - start)
    frames = int(round(dur_sec * SAMPLE_RATE / HOP_LENGTH))
    return max(frames, 0)

def read_text(lab_path):
    if not lab_path.exists():
        return ""
    return lab_path.read_text(encoding="utf-8").strip()

def main():
    data = []
    skipped = 0
    no_phone_tier = 0
    empty_phone = 0
    missing_wav = 0

    textgrids = sorted(MFA_ALIGNED.rglob("*.TextGrid"))
    print("Found TextGrids:", len(textgrids))

    for tg_path in textgrids:
        rel = tg_path.relative_to(MFA_ALIGNED)
        speaker = rel.parts[0]
        utt_id = tg_path.stem

        wav_path = MFA_CORPUS / speaker / f"{utt_id}.wav"
        lab_path = MFA_CORPUS / speaker / f"{utt_id}.lab"

        if not wav_path.exists():
            missing_wav += 1
            skipped += 1
            continue

        try:
            tg = textgrid.TextGrid.fromFile(str(tg_path))
        except Exception as e:
            print("Bad TextGrid:", tg_path, e)
            skipped += 1
            continue

        phone_tier = find_tier(tg, ["phones", "phone"])
        if phone_tier is None:
            no_phone_tier += 1
            skipped += 1
            continue

        phones = []
        durations = []

        for interval in phone_tier.intervals:
            p = interval_label(interval)

            if p.lower() in SILENCE_LABELS:
                continue

            start = interval_start(interval)
            end = interval_end(interval)
            frames = duration_to_frames(start, end)

            if frames <= 0:
                continue

            phones.append(p)
            durations.append(frames)

        if len(phones) == 0 or sum(durations) == 0:
            empty_phone += 1
            skipped += 1
            continue

        try:
            info = sf.info(str(wav_path))
            audio_duration = info.frames / info.samplerate
        except Exception:
            audio_duration = None

        item = {
            "utt_id": utt_id,
            "speaker_id": speaker,
            "wav_path": str(wav_path),
            "text": read_text(lab_path),
            "phones": phones,
            "durations": durations,
            "duration_sum": int(sum(durations)),
            "audio_duration": audio_duration,
            "textgrid_path": str(tg_path),
        }

        data.append(item)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"data": data}, f, indent=2, ensure_ascii=False)

    print("Saved:", OUT_JSON)
    print("Usable items:", len(data))
    print("Skipped:", skipped)
    print("Missing wav:", missing_wav)
    print("No phone tier:", no_phone_tier)
    print("Empty phone:", empty_phone)

    # Build phone vocab
    phones = sorted({p for item in data for p in item["phones"]})
    vocab = {"<pad>": 0, "<unk>": 1}
    for p in phones:
        vocab[p] = len(vocab)

    vocab_path = OUT_JSON.parent / "phone_vocab_mfa.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)

    print("Saved vocab:", vocab_path)
    print("Phone vocab size:", len(vocab))

    if data:
        print("Example:")
        print(json.dumps(data[0], indent=2)[:1000])

if __name__ == "__main__":
    main()
