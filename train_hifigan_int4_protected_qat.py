#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


HIFIGAN_DIR = Path("/data/disk0/Home/worke/FastSpeech2/hifigan")
PROTECTED_PREFIXES = ("conv_pre", "ups.", "conv_post")


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def fake_quant_int4_per_output_channel(w: torch.Tensor) -> torch.Tensor:
    if w.ndim < 2:
        max_abs = w.detach().abs().max()
        scale = torch.where(max_abs > 0, max_abs / 7.0, torch.ones_like(max_abs))
    else:
        reduce_dims = tuple(range(1, w.ndim))
        max_abs = w.detach().abs().amax(dim=reduce_dims, keepdim=True)
        scale = torch.where(max_abs > 0, max_abs / 7.0, torch.ones_like(max_abs))
    q = torch.clamp(RoundSTE.apply(w / scale), -8.0, 7.0)
    return q * scale


class Int4QATWeightNormConv1d(nn.Module):
    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.padding_mode = conv.padding_mode

        self.weight_g = nn.Parameter(conv.weight_g.detach().clone())
        self.weight_v = nn.Parameter(conv.weight_v.detach().clone())
        if conv.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(conv.bias.detach().clone())

    def quantized_weight_g_v(self):
        return (
            fake_quant_int4_per_output_channel(self.weight_g),
            fake_quant_int4_per_output_channel(self.weight_v),
        )

    def effective_weight(self):
        weight_g, weight_v = self.quantized_weight_g_v()
        reduce_dims = tuple(range(1, weight_v.ndim))
        norm = weight_v.norm(2, dim=reduce_dims, keepdim=True).clamp_min(1e-8)
        return weight_v * (weight_g / norm)

    def forward(self, x):
        if self.padding_mode != "zeros":
            x = F.pad(x, (self.padding[0], self.padding[0]), mode=self.padding_mode)
            padding = 0
        else:
            padding = self.padding
        return F.conv1d(
            x,
            self.effective_weight(),
            self.bias,
            self.stride,
            padding,
            self.dilation,
            self.groups,
        )


def safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_json(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_generator(config_json: str | Path) -> nn.Module:
    if str(HIFIGAN_DIR) not in sys.path:
        sys.path.insert(0, str(HIFIGAN_DIR))

    class AttrDict(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__

    h = AttrDict(load_json(config_json))
    for mod_name in ("models", "hifigan.models"):
        try:
            mod = importlib.import_module(mod_name)
            return mod.Generator(h)
        except Exception:
            continue
    raise ImportError("Could not import HiFi-GAN Generator.")


def load_generator(ckpt_path: str | Path, config_json: str | Path, device: torch.device) -> nn.Module:
    gen = build_generator(config_json)
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    state = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
    gen.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()})
    return gen.to(device)


def module_parent(root: nn.Module, name: str):
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def replace_resblock_convs_with_int4_qat(gen: nn.Module):
    replaced = []
    for name, module in list(gen.named_modules()):
        if not name.startswith("resblocks."):
            continue
        if isinstance(module, nn.Conv1d) and hasattr(module, "weight_g") and hasattr(module, "weight_v"):
            parent, child = module_parent(gen, name)
            setattr(parent, child, Int4QATWeightNormConv1d(module))
            replaced.append(name)
    return replaced


def extract_mel_tensor(obj, preferred_key: str) -> torch.Tensor:
    if torch.is_tensor(obj):
        mel = obj
    elif isinstance(obj, dict):
        keys = [preferred_key] if preferred_key != "auto" else []
        keys += ["mel_pred", "mel_gt", "mel", "spectrogram", "spec"]
        mel = None
        for key in keys:
            if key in obj and torch.is_tensor(obj[key]):
                mel = obj[key]
                break
        if mel is None:
            raise KeyError(f"No mel tensor found; keys={list(obj.keys())}")
    else:
        raise TypeError(type(obj))

    mel = mel.float()
    if mel.ndim == 2:
        if mel.shape[0] == 80:
            mel = mel.unsqueeze(0)
        elif mel.shape[1] == 80:
            mel = mel.transpose(0, 1).unsqueeze(0)
        else:
            raise ValueError(tuple(mel.shape))
    elif mel.ndim == 3:
        if mel.shape[1] == 80:
            pass
        elif mel.shape[-1] == 80:
            mel = mel.transpose(1, 2)
        else:
            raise ValueError(tuple(mel.shape))
    else:
        raise ValueError(tuple(mel.shape))
    return torch.nan_to_num(mel, nan=0.0, posinf=10.0, neginf=-10.0)


@dataclass
class ManifestItem:
    mel_path: str


class MelDataset(Dataset):
    def __init__(self, manifest: str | Path, mel_key: str):
        with open(manifest, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.items = [ManifestItem(row["mel_path"]) for row in rows if row.get("mel_path")]
        self.mel_key = mel_key
        if not self.items:
            raise ValueError(f"No items in {manifest}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        mel = extract_mel_tensor(safe_torch_load(item.mel_path, map_location="cpu"), self.mel_key).squeeze(0)
        return {"mel": mel, "mel_path": item.mel_path}


def collate(batch: Sequence[Dict]):
    max_t = max(x["mel"].shape[-1] for x in batch)
    mels = []
    for item in batch:
        mel = item["mel"]
        if mel.shape[-1] < max_t:
            mel = F.pad(mel, (0, max_t - mel.shape[-1]))
        mels.append(mel)
    return {"mel": torch.stack(mels, dim=0)}


def align(a, b):
    n = min(a.shape[-1], b.shape[-1])
    return a[..., :n], b[..., :n]


def stft_mag_l1(a, b, n_fft=1024, hop=256, win=1024):
    a, b = align(a, b)
    a = a.squeeze(1)
    b = b.squeeze(1)
    window = torch.hann_window(win, device=a.device)
    A = torch.stft(a, n_fft=n_fft, hop_length=hop, win_length=win, window=window, return_complex=True)
    B = torch.stft(b, n_fft=n_fft, hop_length=hop, win_length=win, window=window, return_complex=True)
    return F.l1_loss(A.abs(), B.abs())


def wav_l1(a, b):
    a, b = align(a, b)
    return F.l1_loss(a, b)


@torch.no_grad()
def validate(student, teacher, loader, device, lambda_stft):
    student.eval()
    total = wav = stft = 0.0
    n = 0
    for batch in loader:
        mel = batch["mel"].to(device)
        teacher_wav = teacher(mel)
        student_wav = student(mel)
        loss_wav = wav_l1(student_wav, teacher_wav)
        loss_stft = stft_mag_l1(student_wav, teacher_wav) if lambda_stft > 0 else torch.zeros((), device=device)
        loss = loss_wav + lambda_stft * loss_stft
        total += float(loss.item())
        wav += float(loss_wav.item())
        stft += float(loss_stft.item())
        n += 1
    n = max(n, 1)
    student.train()
    return {"val_total": total / n, "val_wav_l1": wav / n, "val_stft": stft / n}


def export_dequantized_checkpoint(student: nn.Module, teacher_ckpt: str | Path, output: str | Path, args, replaced):
    base = safe_torch_load(teacher_ckpt, map_location="cpu")
    base_state = base["generator"] if isinstance(base, dict) and "generator" in base else base
    out_state = {k: v.detach().cpu().clone() if torch.is_tensor(v) else v for k, v in base_state.items()}

    for name, module in student.named_modules():
        if isinstance(module, Int4QATWeightNormConv1d):
            qg, qv = module.quantized_weight_g_v()
            out_state[f"{name}.weight_g"] = qg.detach().cpu()
            out_state[f"{name}.weight_v"] = qv.detach().cpu()
            if module.bias is not None:
                out_state[f"{name}.bias"] = module.bias.detach().cpu()

    torch.save(
        {
            "generator": out_state,
            "source_checkpoint": str(teacher_ckpt),
            "qat": "protected_int4_resblocks",
            "protected_prefixes": list(PROTECTED_PREFIXES),
            "replaced_modules": replaced,
            "args": vars(args),
        },
        output,
    )


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    teacher = load_generator(args.teacher_ckpt, args.config_json, device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = load_generator(args.teacher_ckpt, args.config_json, device)
    replaced = replace_resblock_convs_with_int4_qat(student)
    print("[INFO] Replaced resblock convs:", len(replaced))

    train_loader = DataLoader(
        MelDataset(args.train_manifest, args.mel_key),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        MelDataset(args.val_manifest, args.mel_key),
        batch_size=1,
        shuffle=False,
        num_workers=max(0, args.num_workers // 2),
        collate_fn=collate,
    )

    trainable = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.csv"
    best = float("inf")
    step = 0

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "step", "train_total", "train_wav_l1", "train_stft", "val_total", "val_wav_l1", "val_stft"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            running = {"total": 0.0, "wav": 0.0, "stft": 0.0, "n": 0}
            student.train()
            for batch in train_loader:
                mel = batch["mel"].to(device)
                with torch.no_grad():
                    teacher_wav = teacher(mel)
                student_wav = student(mel)
                loss_wav = wav_l1(student_wav, teacher_wav)
                loss_stft = stft_mag_l1(student_wav, teacher_wav) if args.lambda_stft > 0 else torch.zeros((), device=device)
                loss = args.lambda_teacher_wav * loss_wav + args.lambda_stft * loss_stft

                opt.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                opt.step()

                step += 1
                running["total"] += float(loss.item())
                running["wav"] += float(loss_wav.item())
                running["stft"] += float(loss_stft.item())
                running["n"] += 1

                if args.log_every > 0 and step % args.log_every == 0:
                    n = max(running["n"], 1)
                    print(f"[TRAIN] epoch={epoch} step={step} total={running['total']/n:.6f} wav={running['wav']/n:.6f} stft={running['stft']/n:.6f}")
                if args.max_steps > 0 and step >= args.max_steps:
                    break

            val = validate(student, teacher, val_loader, device, args.lambda_stft)
            n = max(running["n"], 1)
            row = {
                "epoch": epoch,
                "step": step,
                "train_total": running["total"] / n,
                "train_wav_l1": running["wav"] / n,
                "train_stft": running["stft"] / n,
                **val,
            }
            writer.writerow(row)
            f.flush()
            print("[VAL]", row)

            torch.save({"student": student.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "step": step, "best": best, "args": vars(args), "replaced": replaced}, out_dir / "last.pth")
            export_dequantized_checkpoint(student, args.teacher_ckpt, out_dir / "hifigan_int4_qat_protected_last_dequant.pth.tar", args, replaced)
            if val["val_total"] < best:
                best = val["val_total"]
                torch.save({"student": student.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "step": step, "best": best, "args": vars(args), "replaced": replaced}, out_dir / "best.pth")
                export_dequantized_checkpoint(student, args.teacher_ckpt, out_dir / "hifigan_int4_qat_protected_best_dequant.pth.tar", args, replaced)
                print("[SAVE] best", best)

            if args.max_steps > 0 and step >= args.max_steps:
                break

    print("[DONE] best val_total", best)


def parse_args():
    p = argparse.ArgumentParser(description="Protected INT4 QAT for HiFi-GAN resblock Conv1d layers.")
    p.add_argument("--teacher_ckpt", default=str(HIFIGAN_DIR / "generator_universal.pth.tar"))
    p.add_argument("--config_json", default=str(HIFIGAN_DIR / "config.json"))
    p.add_argument("--train_manifest", required=True)
    p.add_argument("--val_manifest", required=True)
    p.add_argument("--output_dir", default="hifigan_int4_protected_qat")
    p.add_argument("--mel_key", default="mel_pred")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--lambda_teacher_wav", type=float, default=1.0)
    p.add_argument("--lambda_stft", type=float, default=0.25)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="auto")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
