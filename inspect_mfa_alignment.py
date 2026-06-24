import textgrid
from pathlib import Path

SAMPLE_001 = "/tmp/worke/mfa_aligned/103/103_1241_000004_000002.TextGrid"
SAMPLE_004 = "/tmp/worke/mfa_aligned/103/103_1241_000012_000002.TextGrid"

SAMPLE_RATE = 22050
HOP = 256

def sec_to_frames(x):
    return round(x * SAMPLE_RATE / HOP)

def inspect(path):
    path = Path(path)
    print("=" * 80)
    print("TextGrid:", path)

    tg = textgrid.TextGrid.fromFile(str(path))

    phone_tier = None
    for tier in tg.tiers:
        print("Tier:", tier.name, "intervals:", len(tier.intervals))
        if tier.name.lower() in ["phones", "phone"]:
            phone_tier = tier

    if phone_tier is None:
        print("No phone tier found")
        return

    total_frames = 0
    short_count = 0
    silence_count = 0

    print("\nPhones:")
    for i, interval in enumerate(phone_tier.intervals):
        label = str(interval.mark).strip()
        start = float(interval.minTime)
        end = float(interval.maxTime)
        dur = end - start
        frames = sec_to_frames(dur)

        total_frames += max(frames, 0)

        is_sil = label.lower() in ["", "sil", "sp", "spn", "<eps>"]
        if is_sil:
            silence_count += 1

        if frames <= 1:
            short_count += 1

        print(
            f"{i:03d} label='{label}' "
            f"start={start:.3f} end={end:.3f} "
            f"sec={dur:.3f} frames={frames}"
        )

    print("\nSummary")
    print("Total phone-tier frames:", total_frames)
    print("Very short intervals <=1 frame:", short_count)
    print("Silence intervals:", silence_count)
    print("TextGrid duration sec:", phone_tier.maxTime)
    print("Expected mel frames from total sec:", sec_to_frames(phone_tier.maxTime))

inspect(SAMPLE_001)
inspect(SAMPLE_004)
