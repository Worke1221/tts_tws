import json
from pathlib import Path
import textgrid
import soundfile as sf

MFA_CORPUS = Path("/tmp/worke/mfa_corpus")
MFA_ALIGNED = Path("/tmp/worke/mfa_aligned")

OUT_JSON = Path("/tmp/worke/preprocessed_libritts_clean/metadata_mfa_sil_train_clean_100.json")
VOCAB_JSON = Path("/tmp/worke/preprocessed_libritts_clean/phone_vocab_mfa_sil.json")

SAMPLE_RATE = 22050
HOP_LENGTH = 256

# MFA silence labels are often empty string, sil, sp, etc.
SILENCE_LABELS = {"", "sil", "sp", "<eps>"}
SPN_LABELS = {"spn"}


def find_tier(tg, names):
    names = [x.lower() for x in names]
    for tier in tg.tiers:
        if tier.name.lower() in names:
            return tier
    return None


def label_of(interval):
    mark = getattr(interval, "mark", "")
    if mark is None:
        return ""
    return str(mark).strip()


def frames(start, end):
    dur = max(0.0, float(end) - float(start))
    return int(round(dur * SAMPLE_RATE / HOP_LENGTH))


def read_lab(path):
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return ""


def merge_consecutive_same(phones, durations):
    new_p = []
    new_d = []

    for p, d in zip(phones, durations):
        if d <= 0:
            continue

        if len(new_p) > 0 and new_p[-1] == p:
            new_d[-1] += d
        else:
            new_p.append(p)
            new_d.append(d)

    return new_p, new_d


def main():
    data = []
    skipped = 0
    empty = 0
    no_phone = 0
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
            no_phone += 1
            skipped += 1
            continue

        phones = []
        durations = []

        for interval in phone_tier.intervals:
            raw = label_of(interval)
            raw_lower = raw.lower()

            if raw_lower in SILENCE_LABELS:
                p = "SIL"
            elif raw_lower in SPN_LABELS:
                p = "SPN"
            else:
                p = raw

            d = frames(interval.minTime, interval.maxTime)

            if d <= 0:
                continue

            phones.append(p)
            durations.append(d)

        phones, durations = merge_consecutive_same(phones, durations)

        if len(phones) == 0 or sum(durations) == 0:
            empty += 1
            skipped += 1
            continue

        try:
            info = sf.info(str(wav_path))
            audio_duration = info.frames / info.samplerate
        except Exception:
            audio_duration = None

        data.append({
            "utt_id": utt_id,
            "speaker_id": speaker,
            "wav_path": str(wav_path),
            "text": read_lab(lab_path),
            "phones": phones,
            "durations": durations,
            "duration_sum": int(sum(durations)),
            "audio_duration": audio_duration,
            "textgrid_path": str(tg_path),
        })

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"data": data}, f, indent=2, ensure_ascii=False)

    vocab = {"<pad>": 0, "<unk>": 1}
    all_phones = sorted({p for item in data for p in item["phones"]})

    for p in all_phones:
        if p not in vocab:
            vocab[p] = len(vocab)

    with open(VOCAB_JSON, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)

    print("Saved:", OUT_JSON)
    print("Saved vocab:", VOCAB_JSON)
    print("Usable items:", len(data))
    print("Skipped:", skipped)
    print("Missing wav:", missing_wav)
    print("No phone tier:", no_phone)
    print("Empty:", empty)
    print("Vocab size:", len(vocab))

    if data:
        x = data[0]
        print("\nExample:")
        print("utt:", x["utt_id"])
        print("phones:", x["phones"][:40])
        print("durations:", x["durations"][:40])
        print("duration sum:", sum(x["durations"]))
        print("audio duration:", x["audio_duration"])


if __name__ == "__main__":
    main()
