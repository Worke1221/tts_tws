import os
import json
import argparse
import torch

from config_tts import Config
from data_libritts import LibriTTSDataset
from model_fastspeech2 import FastSpeech2Acoustic


def ensure_mel_b80t(mel):
    """
    Convert mel to [B, 80, T].
    Dataset mel is usually [T, 80].
    HiFi-GAN usually needs [B, 80, T].
    """
    if mel.dim() == 2:
        if mel.shape[1] == 80:
            mel = mel.transpose(0, 1).unsqueeze(0)
        elif mel.shape[0] == 80:
            mel = mel.unsqueeze(0)
        else:
            raise RuntimeError(f"Bad 2D mel shape: {mel.shape}")

    elif mel.dim() == 3:
        if mel.shape[2] == 80:
            mel = mel.transpose(1, 2)
        elif mel.shape[1] == 80:
            pass
        else:
            raise RuntimeError(f"Bad 3D mel shape: {mel.shape}")
    else:
        raise RuntimeError(f"Bad mel dim: {mel.dim()}, shape={mel.shape}")

    return mel.contiguous().float()


def prepare_text_and_duration(text_ids, duration_log, mel_len):
    """
    Your metadata duration is log(duration_frames + 1).
    Convert it back to real frame-level duration.

    Example:
        2.07944 = log(8)
        expm1(2.07944) = 7.999 ≈ 8 frames
    """
    L = min(len(text_ids), len(duration_log))

    text_ids = text_ids[:L]
    duration_log = duration_log[:L].float()

    duration = torch.expm1(duration_log).round().long()
    duration = torch.clamp(duration, min=1)

    # Force duration sum to match mel_len exactly
    diff = int(mel_len) - int(duration.sum().item())

    if diff > 0:
        duration[-1] += diff

    elif diff < 0:
        remaining = -diff
        for i in range(len(duration) - 1, -1, -1):
            removable = int(duration[i].item()) - 1
            take = min(removable, remaining)
            duration[i] -= take
            remaining -= take
            if remaining == 0:
                break

    return text_ids, duration


def load_model(checkpoint_path, device):
    config = Config()

    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["model"]
    vocab_size = ckpt.get("vocab_size", state_dict["phoneme_emb.weight"].shape[0])

    model_mel_mean = float(ckpt.get("mel_mean", 0.0))
    model_mel_std = float(ckpt.get("mel_std", 1.0))
    normalized_mel_training = bool(ckpt.get("normalized_mel_training", False))

    print("Checkpoint epoch:", ckpt.get("epoch", "unknown"))
    print("Checkpoint loss:", ckpt.get("loss", "unknown"))
    print("Using vocab_size:", vocab_size)
    print("Embedding shape:", state_dict["phoneme_emb.weight"].shape)
    print("normalized_mel_training:", normalized_mel_training)
    print("mel_mean:", model_mel_mean)
    print("mel_std:", model_mel_std)

    model = FastSpeech2Acoustic(config, vocab_size=vocab_size).to(device)

    model.load_state_dict(state_dict, strict=True)
    print("Checkpoint loaded with strict=True")

    model.mel_mean_value = model_mel_mean
    model.mel_std_value = model_mel_std
    model.normalized_mel_training = normalized_mel_training

    model.eval()
    return model


def run_model(model, text_ids, duration_target, use_gt_duration):
    if use_gt_duration:
        return model(text_ids, duration_target=duration_target)
    else:
        return model(text_ids)

def extract_mel_pred(output):
    if torch.is_tensor(output):
        return output

    if isinstance(output, dict):
        for key in ["mel_pred", "mel", "mel_out", "output", "decoder_output"]:
            if key in output:
                return output[key]
        raise RuntimeError(f"Could not find mel in output dict. Keys: {output.keys()}")

    if isinstance(output, (tuple, list)):
        return output[0]

    raise RuntimeError(f"Unsupported model output type: {type(output)}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="fastspeech2_teacher_fp32.pth")
    parser.add_argument(
        "--metadata",
        default="/tmp/worke/preprocessed_libritts_clean/dev-clean/metadata_mfa_pitch_energy_max5000.json",
    )
    parser.add_argument("--out_dir", default="vocoder_mel_exports/fp32")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--use_gt_duration", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    print("Loading metadata:", args.metadata)
    with open(args.metadata, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    dataset = LibriTTSDataset(metadata)
    print("Dataset length:", len(dataset))

    model = load_model(args.checkpoint, device)

    saved = 0

    for i in range(len(dataset)):
        if saved >= args.num_samples:
            break

        sample = dataset[i]

        utt_id = sample["utt_id"]
        text_ids = sample["text_ids"]
        duration_log = sample["duration"]
        mel_gt = sample["mel"]
        mel_len = int(sample["mel_len"])

        text_ids, duration_frames = prepare_text_and_duration(
            text_ids=text_ids,
            duration_log=duration_log,
            mel_len=mel_len,
        )

        # Crop log-duration to the same valid length.
        duration_log = duration_log[:len(text_ids)].float()

        text_ids = text_ids.unsqueeze(0).long().to(device)

        # IMPORTANT:
        # This model's LengthRegulator likely expects log-duration,
        # not integer frame-duration.
        duration_for_model = duration_log.unsqueeze(0).float().to(device)

        # Keep recovered frame-duration only for printing/saving.
        duration_frames = duration_frames.unsqueeze(0).long().to(device)

        mel_gt = mel_gt[:mel_len].float()
        mel_gt = ensure_mel_b80t(mel_gt)

        print("=" * 80)
        print("Sample:", saved)
        print("utt_id:", utt_id)
        print("text_ids:", text_ids.shape)
        print("duration_log:", duration_for_model.shape)
        print("duration_frames:", duration_frames.shape)
        print("duration_frames sum:", int(duration_frames.sum().item()))
        print("mel_len:", mel_len)
        print("mel_gt:", mel_gt.shape)

        output = run_model(model, text_ids, duration_for_model, args.use_gt_duration)
        mel_pred = extract_mel_pred(output)
        mel_pred = ensure_mel_b80t(mel_pred.detach().cpu())

        # If checkpoint was trained using normalized mel,
        # convert prediction back to raw log-mel scale.
        if getattr(model, "normalized_mel_training", False):
            mel_pred = mel_pred * float(model.mel_std_value) + float(model.mel_mean_value)

        min_t = min(mel_gt.shape[-1], mel_pred.shape[-1])
        mel_gt_crop = mel_gt[..., :min_t]
        mel_pred_crop = mel_pred[..., :min_t]

        mse = torch.mean((mel_gt_crop - mel_pred_crop) ** 2).item()
        mae = torch.mean(torch.abs(mel_gt_crop - mel_pred_crop)).item()

        print("mel_pred:", mel_pred.shape)
        print(
            "mel_gt min/max/mean/std:",
            float(mel_gt.min()),
            float(mel_gt.max()),
            float(mel_gt.mean()),
            float(mel_gt.std()),
        )
        print(
            "mel_pred min/max/mean/std:",
            float(mel_pred.min()),
            float(mel_pred.max()),
            float(mel_pred.mean()),
            float(mel_pred.std()),
        )
        print("MSE:", mse)
        print("MAE:", mae)

        save_path = os.path.join(args.out_dir, f"sample_{saved:03d}.pt")

        torch.save(
            {
                "utt_id": utt_id,
                "text_ids": text_ids.detach().cpu(),
                "duration_log": duration_for_model.detach().cpu(),
                "duration_gt": duration_frames.detach().cpu(),
                "mel_gt": mel_gt.detach().cpu(),
                "mel_pred": mel_pred.detach().cpu(),
                "mel_len": mel_len,
                "mse": mse,
                "mae": mae,
                "used_gt_duration": args.use_gt_duration,
            },
            save_path,
        )

        print("Saved:", save_path)
        saved += 1

    print("=" * 80)
    print("Done. Saved samples:", saved)


if __name__ == "__main__":
    main()
