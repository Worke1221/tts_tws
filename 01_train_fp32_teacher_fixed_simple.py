import os
import json
import argparse
import random
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config_tts import Config
from data_libritts import LibriTTSDataset
from model_fastspeech2 import FastSpeech2Acoustic


def set_seed(seed=1234):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_mel_b80t(mel):
    # [T, 80] -> [1, 80, T]
    if mel.dim() == 2:
        if mel.shape[1] == 80:
            mel = mel.transpose(0, 1).unsqueeze(0)
        elif mel.shape[0] == 80:
            mel = mel.unsqueeze(0)
        else:
            raise RuntimeError(f"Bad mel shape: {mel.shape}")
    elif mel.dim() == 3:
        if mel.shape[2] == 80:
            mel = mel.transpose(1, 2)
        elif mel.shape[1] == 80:
            pass
        else:
            raise RuntimeError(f"Bad mel shape: {mel.shape}")
    else:
        raise RuntimeError(f"Bad mel dim: {mel.dim()}")

    return mel.float().contiguous()


def extract_mel_pred(output):
    if torch.is_tensor(output):
        return output

    if isinstance(output, dict):
        for k in ["mel_pred", "mel", "mel_out", "output", "decoder_output"]:
            if k in output:
                return output[k]
        raise RuntimeError(f"No mel prediction found. Output keys: {output.keys()}")

    if isinstance(output, (tuple, list)):
        return output[0]

    raise RuntimeError(f"Unsupported model output type: {type(output)}")


def match_length(pred, target):
    min_t = min(pred.shape[-1], target.shape[-1])
    return pred[..., :min_t], target[..., :min_t]


def compute_mel_stats(dataset, max_items=1000):
    vals = []
    n = min(len(dataset), max_items)

    print(f"Computing mel mean/std from {n} samples...")
    for i in tqdm(range(n)):
        mel = dataset[i]["mel"].float()
        vals.append(mel.reshape(-1))

    vals = torch.cat(vals)
    mean = vals.mean()
    std = vals.std().clamp_min(1e-6)

    print("mel_mean:", float(mean))
    print("mel_std:", float(std))

    return mean, std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata",
        default="/tmp/worke/preprocessed_libritts_clean/dev-clean/metadata_mfa_pitch_energy_max5000.json",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--save_path", default="fastspeech2_teacher_fp32_retrained.pth")
    parser.add_argument("--max_items", type=int, default=0)
    parser.add_argument("--stats_items", type=int, default=1000)
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    set_seed()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    print("Loading metadata:", args.metadata)
    with open(args.metadata, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    dataset = LibriTTSDataset(metadata)
    print("Dataset length:", len(dataset))

    if args.max_items > 0:
        indices = list(range(min(args.max_items, len(dataset))))
    else:
        indices = list(range(len(dataset)))

    config = Config()

    # Your existing checkpoint vocab size was 39.
    vocab_size = 39
    model = FastSpeech2Acoustic(config, vocab_size=vocab_size).to(device)

    if args.resume and os.path.exists(args.resume):
        print("Resuming:", args.resume)
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
        mel_mean = torch.tensor(float(ckpt["mel_mean"]), device=device)
        mel_std = torch.tensor(float(ckpt["mel_std"]), device=device)
    else:
        mel_mean, mel_std = compute_mel_stats(dataset, args.stats_items)
        mel_mean = mel_mean.to(device)
        mel_std = mel_std.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)

    best_loss = 1e9

    for epoch in range(1, args.epochs + 1):
        random.shuffle(indices)
        model.train()

        total_loss = 0.0
        total_l1 = 0.0
        total_mse = 0.0
        count = 0

        pbar = tqdm(indices, desc=f"Epoch {epoch}")

        for idx in pbar:
            sample = dataset[idx]

            text_ids = sample["text_ids"].long().unsqueeze(0).to(device)

            # IMPORTANT:
            # Your model expects log-duration, not recovered frame duration.
            duration_log = sample["duration"].float().unsqueeze(0).to(device)

            mel_gt_raw = sample["mel"][: int(sample["mel_len"])].float()
            mel_gt_raw = ensure_mel_b80t(mel_gt_raw).to(device)

            # Normalize mel target for easier training.
            mel_gt = (mel_gt_raw - mel_mean) / mel_std

            output = model(text_ids, duration_target=duration_log)
            mel_pred = extract_mel_pred(output)

            if mel_pred.dim() == 3 and mel_pred.shape[2] == 80:
                mel_pred = mel_pred.transpose(1, 2)

            mel_pred, mel_gt = match_length(mel_pred, mel_gt)

            l1 = F.l1_loss(mel_pred, mel_gt)
            mse = F.mse_loss(mel_pred, mel_gt)
            loss = l1 + 0.5 * mse

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            total_l1 += float(l1.item())
            total_mse += float(mse.item())
            count += 1

            pbar.set_postfix(
                loss=total_loss / count,
                l1=total_l1 / count,
                mse=total_mse / count,
            )

        avg_loss = total_loss / count
        avg_l1 = total_l1 / count
        avg_mse = total_mse / count

        print("=" * 80)
        print(f"Epoch {epoch}")
        print("avg_loss:", avg_loss)
        print("avg_l1:", avg_l1)
        print("avg_mse:", avg_mse)

        save_obj = {
            "model": model.state_dict(),
            "config": vars(config) if hasattr(config, "__dict__") else {},
            "vocab_size": vocab_size,
            "epoch": epoch,
            "loss": avg_loss,
            "mel_mean": float(mel_mean.detach().cpu()),
            "mel_std": float(mel_std.detach().cpu()),
            "normalized_mel_training": True,
        }

        torch.save(save_obj, args.save_path)
        print("Saved latest:", args.save_path)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = args.save_path.replace(".pth", "_best.pth")
            torch.save(save_obj, best_path)
            print("Saved best:", best_path)


if __name__ == "__main__":
    main()
