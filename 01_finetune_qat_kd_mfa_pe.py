import argparse
import json
import os
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc=None):
        if desc:
            print(desc)
        return iterable

from config_tts import Config
from data_libritts_mfa_pitch_energy import (
    LibriTTSMFAPitchEnergyDataset,
    collate_fn,
    vocab_size,
)
from fastspeech2_model_variance import FastSpeech2Variance
from losses_tts import masked_mse

from quant_layers_ternary_qat import replace_linear_conv_with_ternary_qat
from quant_layers_sparse_ternary_qat import replace_linear_conv_with_sparse_ternary_qat
from quant_layers_binary_tws import replace_linear_conv_with_binary_tws
from quant_layers_int4_qat import replace_linear_conv_with_int4_qat


METRIC_KEYS = [
    "loss",
    "gt_mel",
    "kd_mel",
    "hidden_kd",
    "gt_mel_mse",
    "gt_mel_mae",
    "kd_mel_mse",
    "kd_mel_mae",
    "dur",
    "pitch",
    "energy",
]


def apply_saved_config(config, ckpt_config):
    if not isinstance(ckpt_config, dict):
        return config
    for key, value in ckpt_config.items():
        if hasattr(config, key):
            try:
                setattr(config, key, value)
            except Exception:
                pass
    return config


def load_checkpoint(path, device):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def print_load_report(name, missing, unexpected, limit=30):
    missing = list(missing)
    unexpected = list(unexpected)
    print(f"{name} load_state_dict:")
    print(f"  missing keys: {len(missing)}")
    for key in missing[:limit]:
        print(f"    missing: {key}")
    if len(missing) > limit:
        print(f"    ... {len(missing) - limit} more")
    print(f"  unexpected keys: {len(unexpected)}")
    for key in unexpected[:limit]:
        print(f"    unexpected: {key}")
    if len(unexpected) > limit:
        print(f"    ... {len(unexpected) - limit} more")


def select_hidden_layers(n_layers, mode):
    """Return list of layer indices to use for intermediate feature KD."""
    if mode == "all":
        return list(range(n_layers))
    if mode == "last":
        return [n_layers - 1] if n_layers > 0 else []
    if mode == "first":
        return [0] if n_layers > 0 else []
    # Comma-separated integer list, e.g. "0,2,4"
    indices = [int(x.strip()) for x in mode.split(",") if x.strip().isdigit()]
    indices = [i for i in indices if 0 <= i < n_layers]
    return indices if indices else ([n_layers - 1] if n_layers > 0 else [])


def freeze_parameters(model, patterns):
    """Freeze parameters whose names match any of the regex patterns."""
    if not patterns:
        return 0
    compiled = [re.compile(p) for p in patterns]
    frozen = 0
    for name, param in model.named_parameters():
        if any(c.search(name) for c in compiled):
            param.requires_grad = False
            frozen += 1
    return frozen


def get_sensitive_layer_patterns(student_type):
    """Default parameter-name regexes to freeze during Binary/TWS KD."""
    patterns = [
        r"phoneme_emb",
        r"\.norm\.",
        r"norm\d+",
        r"layer_norm",
        r"mel_proj",
        r"pitch_embed",
        r"energy_embed",
        r"duration_predictor\.linear",
        r"pitch_predictor\.linear",
        r"energy_predictor\.linear",
    ]
    return patterns


def apply_freezing(model, args):
    patterns = list(args.freeze_regex) if args.freeze_regex else []
    if args.freeze_sensitive_layers:
        patterns.extend(get_sensitive_layer_patterns(args.student_type))
    if not patterns:
        return
    frozen = freeze_parameters(model, patterns)
    trainable = sum(p.requires_grad for p in model.parameters())
    total = sum(1 for _ in model.parameters())
    print(f"Frozen {frozen} parameter tensors matching patterns: {patterns}")
    print(f"Trainable parameters: {trainable} / {total}")


def checkpoint_vocab_size(ckpt, default):
    state = ckpt.get("model", {})
    if "phoneme_emb.weight" in state:
        return int(state["phoneme_emb.weight"].shape[0])
    return int(ckpt.get("vocab_size", default))


def checkpoint_mel_stats(ckpt, device):
    mean = torch.tensor(float(ckpt.get("mel_mean", 0.0)), device=device)
    std = torch.tensor(float(ckpt.get("mel_std", 1.0)), device=device).clamp_min(1e-6)
    normalized = bool(ckpt.get("normalized_mel_training", False))
    return mean, std, normalized


def normalize_mel_if_needed(mel, mel_mean, mel_std, normalized):
    if not normalized:
        return mel
    return (mel - mel_mean) / mel_std


def build_teacher(teacher_ckpt_path, device):
    ckpt = load_checkpoint(teacher_ckpt_path, device)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = checkpoint_vocab_size(ckpt, vocab_size())

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print_load_report("teacher", missing, unexpected)

    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    mel_mean, mel_std, normalized = checkpoint_mel_stats(ckpt, device)
    print("Teacher normalized_mel_training:", normalized)
    print("Teacher mel_mean/mel_std:", float(mel_mean), float(mel_std))
    return model, config, ckpt, mel_mean, mel_std, normalized


def apply_student_quantization(model, args):
    qtype = args.student_type.lower()

    if qtype == "ternary":
        return replace_linear_conv_with_ternary_qat(
            model,
            quantize_mel_proj=args.quantize_mel_proj,
            per_channel=True,
        )

    if qtype == "sparse_ternary":
        return replace_linear_conv_with_sparse_ternary_qat(
            model,
            quantize_mel_proj=args.quantize_mel_proj,
            per_channel=True,
            threshold_mult=args.threshold_mult,
        )

    if qtype == "binary_tws":
        return replace_linear_conv_with_binary_tws(
            model,
            quantize_mel_proj=args.quantize_mel_proj,
            per_channel=True,
        )

    if qtype == "int4":
        return replace_linear_conv_with_int4_qat(
            model,
            quantize_mel_proj=args.quantize_mel_proj,
            per_channel=True,
        )

    raise ValueError(f"Unknown student_type: {args.student_type}")


def build_student(args, teacher_config, device):
    ckpt = load_checkpoint(args.student_init_ckpt, device)

    config = Config()
    config = apply_saved_config(config, ckpt.get("config", vars(teacher_config)))
    config.vocab_size = checkpoint_vocab_size(ckpt, getattr(teacher_config, "vocab_size", vocab_size()))
    config.batch_size = args.batch_size
    config.NUM_WORKERS = args.num_workers

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)

    # Safer default: if the init checkpoint is FP32, load it before QAT replacement.
    # Only use --init_is_quantized when the checkpoint was saved from the exact same
    # quantized module structure.
    if args.init_is_quantized:
        model, replaced = apply_student_quantization(model, args)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        print_load_report("quantized student init", missing, unexpected)
    else:
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        print_load_report("fp32 student init", missing, unexpected)
        model, replaced = apply_student_quantization(model, args)

    model.to(device)
    model.train()
    return model, config, replaced


def unpack_model_output(output):
    if isinstance(output, dict):
        return {
            "mel_pred": output.get("mel_after", output.get("mel", output.get("mel_pred"))),
            "dur_pred": output.get("log_duration", output.get("dur_pred")),
            "pitch_pred": output.get("pitch", output.get("pitch_pred")),
            "energy_pred": output.get("energy", output.get("energy_pred")),
            "encoder_hidden": output.get("encoder_hidden"),
            "decoder_hidden": output.get("decoder_hidden"),
        }

    if isinstance(output, (tuple, list)):
        if len(output) == 5:
            mel_before, mel_after, dur_pred, pitch_pred, energy_pred = output
            return {
                "mel_pred": mel_after,
                "dur_pred": dur_pred,
                "pitch_pred": pitch_pred,
                "energy_pred": energy_pred,
            }
        if len(output) == 4:
            mel_pred, dur_pred, pitch_pred, energy_pred = output
            return {
                "mel_pred": mel_pred,
                "dur_pred": dur_pred,
                "pitch_pred": pitch_pred,
                "energy_pred": energy_pred,
            }

    raise RuntimeError(f"Unsupported model output type/shape: {type(output)}")


def get_batch_value(batch, keys, required=True):
    for key in keys:
        if key in batch:
            return batch[key]
    if required:
        raise KeyError(f"Batch missing keys {keys}. Available: {list(batch.keys())}")
    return None


def forward_model(model, batch, device, mel_mean, mel_std, normalized_mel_training, return_hidden=False):
    text_ids = get_batch_value(batch, ["text_ids"]).to(device)
    duration = get_batch_value(batch, ["duration", "durations"]).to(device)
    pitch = get_batch_value(batch, ["pitch", "pitch_target"], required=False)
    energy = get_batch_value(batch, ["energy", "energy_target"], required=False)
    text_mask = get_batch_value(batch, ["text_mask"]).to(device)
    text_pad_mask = get_batch_value(batch, ["text_pad_mask"], required=False)
    mel = get_batch_value(batch, ["mel"]).to(device)
    mel_mask = get_batch_value(batch, ["mel_mask"]).to(device)

    pitch = pitch.to(device) if pitch is not None else None
    energy = energy.to(device) if energy is not None else None
    text_pad_mask = text_pad_mask.to(device) if text_pad_mask is not None else None

    mel_for_loss = normalize_mel_if_needed(mel, mel_mean, mel_std, normalized_mel_training)

    kwargs = {
        "text_ids": text_ids,
        "duration": duration,
        "pitch_target": pitch,
        "energy_target": energy,
        "mel_max_len": mel.size(1),
        "text_mask": text_mask,
        "return_hidden": return_hidden,
    }
    if text_pad_mask is not None:
        kwargs["text_pad_mask"] = text_pad_mask

    try:
        output = model(**kwargs)
    except TypeError:
        # Some local variants use duration_target instead of duration.
        kwargs["duration_target"] = kwargs.pop("duration")
        output = model(**kwargs)

    pred = unpack_model_output(output)
    pred.update(
        {
            "mel": mel_for_loss,
            "raw_mel": mel,
            "mel_mask": mel_mask,
            "duration": duration,
            "pitch": pitch,
            "energy": energy,
            "text_mask": text_mask,
        }
    )
    return pred


def make_duration_target(duration, dur_pred, mode):
    mode = mode.lower()
    if mode == "auto":
        # Heuristic: small values are usually already log durations.
        mode = "log" if float(duration.detach().max().cpu()) < 20.0 else "frames_log1p"

    if mode == "log":
        return duration.float()
    if mode == "frames_log1p":
        return torch.log1p(duration.float().clamp(min=0.0))
    if mode == "frames_log":
        return torch.log(duration.float().clamp(min=1.0))

    raise ValueError(f"Unknown duration_target_mode: {mode}")


def masked_optional_mse(pred, target, text_mask, mel_mask, name, args):
    if pred is None or target is None:
        return None

    if pred.shape == target.shape:
        if pred.dim() == 2 and pred.size(1) == text_mask.size(1):
            return masked_mse(pred, target, text_mask)
        if pred.dim() == 2 and pred.size(1) == mel_mask.size(1):
            return masked_mse(pred, target, mel_mask)
        return torch.mean((pred - target) ** 2)

    if args.pitch_energy_mismatch == "zero":
        return pred.new_tensor(0.0)

    raise RuntimeError(
        f"{name} shape mismatch: pred={tuple(pred.shape)}, target={tuple(target.shape)}. "
        "Use --pitch_energy_mismatch zero to ignore mismatched pitch/energy losses."
    )


def masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float()
    if pred.dim() == 3:
        mask_f = mask_f.unsqueeze(-1)

    loss = (pred - target).abs() * mask_f
    denom = mask_f.sum().clamp_min(1.0)
    if pred.dim() == 3:
        denom = denom * pred.size(-1)
    return loss.sum() / denom


def compute_losses(student_out, teacher_out, args):
    gt_mel_loss = masked_mse(student_out["mel_pred"], student_out["mel"], student_out["mel_mask"])
    kd_mel_loss = masked_mse(student_out["mel_pred"], teacher_out["mel_pred"].detach(), student_out["mel_mask"])
    gt_mel_mae = masked_mae(student_out["mel_pred"], student_out["mel"], student_out["mel_mask"])
    kd_mel_mae = masked_mae(student_out["mel_pred"], teacher_out["mel_pred"].detach(), student_out["mel_mask"])

    dur_target = make_duration_target(student_out["duration"], student_out["dur_pred"], args.duration_target_mode)
    dur_loss = masked_mse(student_out["dur_pred"], dur_target, student_out["text_mask"])

    pitch_loss = masked_optional_mse(
        student_out["pitch_pred"],
        student_out["pitch"],
        student_out["text_mask"],
        student_out["mel_mask"],
        "pitch",
        args,
    )
    energy_loss = masked_optional_mse(
        student_out["energy_pred"],
        student_out["energy"],
        student_out["text_mask"],
        student_out["mel_mask"],
        "energy",
        args,
    )

    zero = student_out["mel_pred"].new_tensor(0.0)
    pitch_loss = zero if pitch_loss is None else pitch_loss
    energy_loss = zero if energy_loss is None else energy_loss

    hidden_kd_loss = zero
    if args.hidden_kd_lambda > 0:
        s_enc = student_out.get("encoder_hidden")
        t_enc = teacher_out.get("encoder_hidden")
        s_dec = student_out.get("decoder_hidden")
        t_dec = teacher_out.get("decoder_hidden")

        if s_enc is not None and t_enc is not None and s_dec is not None and t_dec is not None:
            text_mask = student_out["text_mask"]
            mel_mask = student_out["mel_mask"]

            enc_layers = select_hidden_layers(len(s_enc), args.hidden_kd_layers)
            dec_layers = select_hidden_layers(len(s_dec), args.hidden_kd_layers)

            hidden_sum = zero
            hidden_count = 0
            for i in enc_layers:
                hidden_sum = hidden_sum + masked_mse(s_enc[i], t_enc[i].detach(), text_mask)
                hidden_count += 1
            for i in dec_layers:
                hidden_sum = hidden_sum + masked_mse(s_dec[i], t_dec[i].detach(), mel_mask)
                hidden_count += 1

            if hidden_count > 0:
                hidden_kd_loss = hidden_sum / hidden_count

    total = (
        args.gt_mel_lambda * gt_mel_loss
        + args.kd_lambda * kd_mel_loss
        + args.hidden_kd_lambda * hidden_kd_loss
        + args.dur_lambda * dur_loss
        + args.pitch_lambda * pitch_loss
        + args.energy_lambda * energy_loss
    )

    return {
        "loss": total,
        "gt_mel": gt_mel_loss.detach(),
        "kd_mel": kd_mel_loss.detach(),
        "hidden_kd": hidden_kd_loss.detach(),
        "gt_mel_mse": gt_mel_loss.detach(),
        "gt_mel_mae": gt_mel_mae.detach(),
        "kd_mel_mse": kd_mel_loss.detach(),
        "kd_mel_mae": kd_mel_mae.detach(),
        "dur": dur_loss.detach(),
        "pitch": pitch_loss.detach(),
        "energy": energy_loss.detach(),
    }


def average_meter():
    meter = {key: 0.0 for key in METRIC_KEYS}
    meter["n"] = 0
    return meter


def update_meter(meter, losses):
    for key in METRIC_KEYS:
        meter[key] += float(losses[key].item())
    meter["n"] += 1


def finalize_meter(meter):
    n = max(1, meter["n"])
    return {key: meter[key] / n for key in METRIC_KEYS}


def print_kd_comparison(label, metrics):
    print(f"{label}:")
    print(f"  Student vs teacher mel MSE: {metrics['kd_mel_mse']:.8e}")
    print(f"  Student vs teacher mel MAE: {metrics['kd_mel_mae']:.8e}")
    print(f"  Student vs GT mel MSE:      {metrics['gt_mel_mse']:.8e}")
    print(f"  Student vs GT mel MAE:      {metrics['gt_mel_mae']:.8e}")


def run_epoch(model, teacher, loader, optimizer, args, config, device, mel_mean, mel_std, normalized, train):
    model.train(train)
    teacher.eval()
    meter = average_meter()
    desc = "train" if train else "val"

    for batch in tqdm(loader, desc=desc):
        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            student_out = forward_model(model, batch, device, mel_mean, mel_std, normalized)
            with torch.no_grad():
                teacher_out = forward_model(teacher, batch, device, mel_mean, mel_std, normalized)

            losses = compute_losses(student_out, teacher_out, args)

            if train:
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_thresh)
                optimizer.step()

        update_meter(meter, losses)

    return finalize_meter(meter)


def save_best(path, student, config, args, epoch, best_val, val_metrics, before_kd_metrics, replaced):
    save_obj = {
        "model": student.state_dict(),
        "config": vars(config),
        "vocab_size": config.vocab_size,
        "teacher_ckpt": args.teacher_ckpt,
        "student_init_ckpt": args.student_init_ckpt,
        "quantization": {
            "type": f"{args.student_type} KD fine-tuned",
            "student_type": args.student_type,
            "kd_lambda": args.kd_lambda,
            "gt_mel_lambda": args.gt_mel_lambda,
            "dur_lambda": args.dur_lambda,
            "pitch_lambda": args.pitch_lambda,
            "energy_lambda": args.energy_lambda,
            "threshold_mult": args.threshold_mult,
            "activations": "FP32",
            "vocoder_quantized": False,
            "mel_proj_quantized": args.quantize_mel_proj,
            "duration_target_mode": args.duration_target_mode,
        },
        "mel_mean": getattr(config, "mel_mean", 0.0),
        "mel_std": getattr(config, "mel_std", 1.0),
        "normalized_mel_training": getattr(config, "normalized_mel_training", False),
        "epoch": epoch,
        "best_val": best_val,
        "best_metric": args.best_metric,
        "val_metrics": val_metrics,
        "before_kd_metrics": before_kd_metrics,
        "replaced_modules": replaced,
    }
    torch.save(save_obj, path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--teacher_ckpt", default="fastspeech2_teacher_fp32_mfa_sil_norm_pe_best.pth")
    parser.add_argument("--student_init_ckpt", required=True)
    parser.add_argument("--student_type", required=True, choices=["ternary", "sparse_ternary", "binary_tws", "int4"])
    parser.add_argument("--out_ckpt", required=True)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--max_utts", type=int, default=0, help="0 uses config.MAX_UTTS.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)

    parser.add_argument("--kd_lambda", type=float, default=0.5)
    parser.add_argument("--gt_mel_lambda", type=float, default=1.0)
    parser.add_argument("--hidden_kd_lambda", type=float, default=0.0)
    parser.add_argument("--dur_lambda", type=float, default=0.01)
    parser.add_argument("--pitch_lambda", type=float, default=0.1)
    parser.add_argument("--energy_lambda", type=float, default=0.1)
    parser.add_argument(
        "--best_metric",
        choices=METRIC_KEYS,
        default="loss",
        help="Validation metric used for best-checkpoint selection. Use gt_mel_mse to prevent KD-only improvement from hiding GT mel regression.",
    )

    parser.add_argument("--threshold_mult", type=float, default=0.9)
    parser.add_argument("--quantize_mel_proj", action="store_true")
    parser.add_argument("--init_is_quantized", action="store_true")
    parser.add_argument(
        "--duration_target_mode",
        choices=["auto", "log", "frames_log1p", "frames_log"],
        default="auto",
        help="Use log if dataset duration is already log-duration; frames_log1p if it stores frame counts.",
    )
    parser.add_argument(
        "--pitch_energy_mismatch",
        choices=["error", "zero"],
        default="error",
        help="Use zero to ignore pitch/energy losses when target and prediction shapes differ.",
    )

    args = parser.parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False.")
        device = "cuda"
    else:
        device = "cpu"

    print("=" * 90)
    print("KD fine-tuning for low-bit FastSpeech2")
    print("=" * 90)
    print("Device:", device)
    print("Teacher:", args.teacher_ckpt)
    print("Student init:", args.student_init_ckpt)
    print("Student type:", args.student_type)
    print("Output:", args.out_ckpt)

    teacher, teacher_config, teacher_ckpt, mel_mean, mel_std, normalized = build_teacher(args.teacher_ckpt, device)
    student, config, replaced = build_student(args, teacher_config, device)

    config.mel_mean = float(mel_mean.detach().cpu())
    config.mel_std = float(mel_std.detach().cpu())
    config.normalized_mel_training = bool(normalized)

    print("Student replaced modules:", len(replaced))
    for name in replaced[:20]:
        print(" ", name)

    max_utts = args.max_utts if args.max_utts and args.max_utts > 0 else config.MAX_UTTS
    dataset = LibriTTSMFAPitchEnergyDataset(config=config, max_utts=max_utts)
    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(1234),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-6)

    best_val = float("inf")
    no_improve = 0
    best_val_metrics = None
    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print()
    print("Running before-KD validation...")
    before_kd_metrics = run_epoch(
        student, teacher, val_loader, optimizer, args, config, device, mel_mean, mel_std, normalized, train=False
    )
    print_kd_comparison("Before KD validation", before_kd_metrics)

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            student, teacher, train_loader, optimizer, args, config, device, mel_mean, mel_std, normalized, train=True
        )
        val_metrics = run_epoch(
            student, teacher, val_loader, optimizer, args, config, device, mel_mean, mel_std, normalized, train=False
        )

        print()
        print(f"Epoch {epoch}")
        print(f"Train: {train_metrics}")
        print(f"Val:   {val_metrics}")
        print_kd_comparison("After KD validation", val_metrics)

        current_val = val_metrics[args.best_metric]
        if current_val < best_val:
            best_val = current_val
            best_val_metrics = val_metrics
            no_improve = 0
            save_best(args.out_ckpt, student, config, args, epoch, best_val, val_metrics, before_kd_metrics, replaced)

            report_path = str(out_path).replace(".pth", "_report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "best_epoch": epoch,
                        "best_val": best_val,
                        "best_metric": args.best_metric,
                        "before_kd_metrics": before_kd_metrics,
                        "after_kd_best_metrics": val_metrics,
                        "val_metrics": val_metrics,
                        "student_type": args.student_type,
                        "teacher_ckpt": args.teacher_ckpt,
                        "student_init_ckpt": args.student_init_ckpt,
                        "out_ckpt": args.out_ckpt,
                    },
                    f,
                    indent=2,
                )

            print("Saved best:", args.out_ckpt)
            print("Saved report:", report_path)
        else:
            no_improve += 1
            print(f"No improvement: {no_improve}/{args.patience}")
            if no_improve >= args.patience:
                print("Early stopping triggered.")
                break

    if best_val_metrics is not None:
        print()
        print_kd_comparison("Before KD summary", before_kd_metrics)
        print_kd_comparison("Best after KD summary", best_val_metrics)

    print("KD fine-tuning done.")


if __name__ == "__main__":
    main()
