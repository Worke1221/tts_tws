#!/usr/bin/env python3
import json
import sqlite3
from pathlib import Path

DB = Path("/data/disk0/Home/worke/Documents/MFA/mfa_corpus_libritts_5000/mfa_corpus_libritts_5000.db")
WAV_ROOTS = [
    Path("/data/disk0/Home/worke/miniconda3/envs/whisper/LibriTTS/dev-clean"),
]
OUT_DIR = Path("/tmp/worke/preprocessed_libritts_clean")
OUT_META = OUT_DIR / "metadata_mfa_sil_train_clean_100.json"
OUT_VOCAB = OUT_DIR / "phone_vocab_mfa_sil.json"

SR = 22050
HOP = 256
MAX_ITEMS = 5000

def find_wav(name):
    for root in WAV_ROOTS:
        hits = list(root.glob(f"**/{name}.wav"))
        if hits:
            return str(hits[0])
    return None

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB))
    con.row_factory = sqlite3.Row

    # phone vocab
    phone_rows = con.execute(
        "SELECT id, phone, phone_type FROM phone ORDER BY id"
    ).fetchall()

    vocab = {"<pad>": 0, "<unk>": 1}
    id_to_phone = {}
    for r in phone_rows:
        ph = str(r["phone"]).lower()
        if ph == "<eps>":
            continue
        vocab.setdefault(ph, len(vocab))
        id_to_phone[int(r["id"])] = ph

    # utterances + file names
    utts = con.execute("""
        SELECT u.id, u.text, u.normalized_text, u.begin, u.end, u.duration,
               u.num_frames, f.name, f.relative_path
        FROM utterance u
        JOIN file f ON u.file_id = f.id
        WHERE u.ignored = 0
        ORDER BY u.id
        LIMIT ?
    """, (MAX_ITEMS,)).fetchall()

    data = []
    missing_wav = 0
    empty_phone = 0

    for u in utts:
        utt_id = str(u["name"])
        wav_path = find_wav(utt_id)
        if wav_path is None:
            missing_wav += 1
            continue

        prs = con.execute("""
            SELECT pi.begin, pi.end, pi.phone_id
            FROM phone_interval pi
            WHERE pi.utterance_id = ?
            ORDER BY pi.begin
        """, (int(u["id"]),)).fetchall()

        phones = []
        phone_durations = []
        for p in prs:
            ph = id_to_phone.get(int(p["phone_id"]), "<unk>")
            if ph == "<eps>":
                continue
            dur_sec = max(0.0, float(p["end"]) - float(p["begin"]))
            dur_frames = max(1, int(round(dur_sec * SR / HOP)))
            phones.append(ph)
            phone_durations.append(dur_frames)

        if not phones:
            empty_phone += 1
            continue

        mel_len = int(sum(phone_durations))
        phone_ids = [vocab.get(ph, vocab["<unk>"]) for ph in phones]

        item = {
            "utt_id": utt_id,
            "wav_path": wav_path,
            "text": u["normalized_text"] or u["text"] or "",
            "phones": phones,
            "phone_ids": phone_ids,
            "phone_durations": phone_durations,
            "text_len": len(phone_ids),
            "phone_len": len(phone_ids),
            "mel_len": mel_len,
        }
        data.append(item)

    json.dump({"data": data}, open(OUT_META, "w", encoding="utf-8"), indent=2)
    json.dump(vocab, open(OUT_VOCAB, "w", encoding="utf-8"), indent=2)

    print("saved metadata:", OUT_META)
    print("saved vocab:", OUT_VOCAB)
    print("items:", len(data))
    print("missing_wav:", missing_wav)
    print("empty_phone:", empty_phone)
    print("vocab_size:", len(vocab))

if __name__ == "__main__":
    main()
