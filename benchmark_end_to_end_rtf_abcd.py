#!/usr/bin/env python3
"""
Final end-to-end A/B/C/D RTF benchmark for the quantized TTS system.

Measures:
    phone/text-side dataset sample
        -> acoustic model mel prediction
        -> HiFi-GAN vocoder waveform generation

Systems
-------
A: FP32 acoustic + FP32 vocoder
B: Binary/TWS acoustic + FP32 vocoder
C: FP32 acoustic + Binary/TWS vocoder
D: Binary/TWS acoustic + Binary/TWS vocoder

Designed for the user's final thesis-scale experiment:
- FP32 acoustic checkpoint:
    fastspeech2_teacher_fp32_mfa_sil_norm_pe_best.pth
- Binary/TWS acoustic KD checkpoint:
    kd_results/checkpoints/fastspeech2_binary_tws_kd.pth
- FP32 HiFi-GAN:
    /home/worke/FastSpeech2/hifigan/generator_universal.pth.tar
- Final Binary/TWS HiFi-GAN:
    checkpoints_vocoder_tws_resblocks_final/hifigan_binary_tws_kd_best.pth

Evaluation set
--------------
By default, the script uses utterance IDs from the already-created final
held-out MOS/evaluation mel folder:
    vocoder_mel_exports/fp32_mfa_pe_test297

Each .pt bundle in that folder contains 'utt_id'; the script maps those IDs
back to LibriTTSMFAPitchEnergyDataset items, so the timing is truly
acoustic-model + vocoder, not only mel-to-WAV.

Timing
------
- Data loading is not timed.
- CUDA is synchronized before/after timed inference.
- Warm-up is performed before measurement.
- Multiple repeated runs can be used.
- RTF = full compute seconds / generated audio seconds.

Duration mode
-------------
--duration_mode gt:
    matches the current controlled export/evaluation style that uses aligned
    duration targets for stable comparison.
--duration_mode pred:
    attempts free acoustic inference without passing duration targets.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from statistics import mean, median
from typing import Dict, List, Tuple

import torch

from config_tts import Config
from data_libritts_mfa_pitch_energy import (
    LibriTTSMFAPitchEnergyDataset,
    collate_fn,
    vocab_size,
)
from fastspeech2_model_variance import FastSpeech2Variance
from quant_layers_binary_tws import replace_linear_conv_with_binary_tws

# Reuse the already-working vocoder loaders from the user's joint evaluator.
from evaluate_joint_binary_tws_tts_vocoder import (
    load_fp32_generator,
    load_quant_generator,
)


SYSTEMS = [
    ("A", "FP32ac_FP32voc"),
    ("B", "TWSac_FP32voc"),
    ("C", "FP32ac_TWSvoc"),
    ("D", "TWSac_TWSvoc"),
]


def safe_torch_load(path: str | Path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def apply_saved_config(config: Config, saved: dict) -> Config:
    if not isinstance(saved, dict):
        return config
    for key, value in saved.items():
        if hasattr(config, key):
            try:
                setattr(config, key, value)
            except Exception:
                pass
    return config


def checkpoint_vocab_size(ckpt: dict, default: int) -> int:
    state = ckpt.get("model", {})
    if "phoneme_emb.weight" in state:
        return int(state["phoneme_emb.weight"].shape[0])
    return int(ckpt.get("vocab_size", default))


def print_load_report(name: str, missing, unexpected, limit: int = 12) -> None:
    missing = list(missing)
    unexpected = list(unexpected)
    print(f"{name} load_state_dict:")
    print("  missing keys:", len(missing))
    if missing:
        print("  first missing:", missing[:limit])
    print("  unexpected keys:", len(unexpected))
    if unexpected:
        print("  first unexpected:", unexpected[:limit])


def build_fp32_acoustic(ckpt_path: str | Path, device: torch.device):
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = checkpoint_vocab_size(ckpt, vocab_size())

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print_load_report("FP32 acoustic", missing, unexpected)
    model.to(device).eval()

    return model, config


def build_binary_tws_acoustic(ckpt_path: str | Path, device: torch.device):
    ckpt = safe_torch_load(ckpt_path, map_location=device)
    config = Config()
    config = apply_saved_config(config, ckpt.get("config", {}))
    config.vocab_size = checkpoint_vocab_size(ckpt, vocab_size())

    model = FastSpeech2Variance(config, vocab_size=config.vocab_size)
    model, replaced = replace_linear_conv_with_binary_tws(
        model,
        quantize_mel_proj=False,
        per_channel=True,
    )
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print_load_report("Binary/TWS acoustic", missing, unexpected)
    print("Binary/TWS acoustic replaced modules:", len(replaced))
    model.to(device).eval()

    return model, config


def extract_utt_ids_from_bundle_dir(bundle_dir: Path) -> List[str]:
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Bundle folder not found: {bundle_dir}")
    utt_ids = []
    for path in sorted(bundle_dir.glob("*.pt")):
        obj = safe_torch_load(path, map_location="cpu")
        if not isinstance(obj, dict) or "utt_id" not in obj:
            raise RuntimeError(f"Missing utt_id in test bundle: {path}")
        utt_ids.append(str(obj["utt_id"]))
    if not utt_ids:
        raise RuntimeError(f"No .pt bundles with utt_id found in {bundle_dir}")
    return utt_ids


def build_selected_batches(
    dataset: LibriTTSMFAPitchEnergyDataset,
    utt_ids: List[str],
    max_samples: int,
) -> List[Dict[str, torch.Tensor]]:
    index_by_utt = {}
    for idx, item in enumerate(dataset.data):
        index_by_utt[str(item["utt_id"])] = idx

    selected = utt_ids[: max_samples if max_samples > 0 else len(utt_ids)]
    batches = []
    missing = []

    for utt_id in selected:
        if utt_id not in index_by_utt:
            missing.append(utt_id)
            continue
        sample = dataset[index_by_utt[utt_id]]
        batch = collate_fn([sample])
        batch["_utt_id"] = utt_id
        batches.append(batch)

    if missing:
        print("[WARN] Missing utterance IDs in dataset:", len(missing))
        print("[WARN] First missing:", missing[:10])

    if not batches:
        raise RuntimeError("No usable held-out batches were built.")
    return batches


def to_device(batch: Dict, device: torch.device) -> Dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def unpack_mel(output) -> torch.Tensor:
    """
    Robustly extract the mel prediction from the acoustic model output.

    The FastSpeech2Variance forward output may be a dict or tuple/list
    containing mel, duration, pitch, and energy predictions. Duration-like
    tensors can have shape [B, N_phone], e.g. [1, 23], so we select the tensor
    that clearly contains the 80-bin mel dimension.
    """
    if isinstance(output, dict):
        for key in ["mel_after", "mel_pred", "mel", "mel_out", "mel_output"]:
            value = output.get(key)
            if torch.is_tensor(value):
                if value.ndim >= 2 and 80 in value.shape:
                    return value

        # Fallback: find any tensor with an 80-bin mel dimension
        for key, value in output.items():
            if torch.is_tensor(value) and value.ndim >= 2 and 80 in value.shape:
                return value

        raise RuntimeError(
            f"Could not find mel tensor in dict output. "
            f"Available tensor shapes: "
            f"{ {k: tuple(v.shape) for k, v in output.items() if torch.is_tensor(v)} }"
        )

    if isinstance(output, (tuple, list)):
        # Select the first tensor that clearly has an 80-bin mel dimension.
        for value in output:
            if torch.is_tensor(value) and value.ndim >= 2 and 80 in value.shape:
                return value

        shapes = [tuple(v.shape) for v in output if torch.is_tensor(v)]
        raise RuntimeError(
            f"Could not find mel tensor in tuple/list output. "
            f"Tensor shapes were: {shapes}"
        )

    if torch.is_tensor(output):
        if output.ndim >= 2 and 80 in output.shape:
            return output
        raise RuntimeError(f"Single tensor output is not mel-shaped: {tuple(output.shape)}")

    raise RuntimeError(f"Unsupported acoustic output type: {type(output)}")


def acoustic_forward(model, batch: Dict, duration_mode: str) -> torch.Tensor:
    text_ids = batch["text_ids"]
    duration = batch.get("duration")
    text_mask = batch.get("text_mask")
    mel = batch.get("mel")
    mel_max_len = int(mel.size(1)) if torch.is_tensor(mel) and mel.ndim >= 2 else None

    attempts = []
    if duration_mode == "gt":
        attempts.extend([
            lambda: model(text_ids, duration, mel_max_len, text_mask),
            lambda: model(text_ids, duration, mel_max_len),
            lambda: model(text_ids, duration),
            lambda: model(text_ids, duration_target=duration),
            lambda: model(text_ids, durations=duration),
        ])
    elif duration_mode == "pred":
        attempts.extend([
            lambda: model(text_ids, None, None, text_mask),
            lambda: model(text_ids, None),
            lambda: model(text_ids),
        ])
    else:
        raise ValueError(f"Unknown duration mode: {duration_mode}")

    last_error = None
    for fn in attempts:
        try:
            return unpack_mel(fn())
        except Exception as e:
            last_error = e
    raise RuntimeError(f"All acoustic forward attempts failed. Last error: {last_error}")


def ensure_mel_b80t(mel: torch.Tensor) -> torch.Tensor:
    if mel.ndim == 2:
        if mel.shape[1] == 80:
            mel = mel.transpose(0, 1).unsqueeze(0)
        elif mel.shape[0] == 80:
            mel = mel.unsqueeze(0)
        else:
            raise RuntimeError(f"Bad 2D mel shape: {tuple(mel.shape)}")
    elif mel.ndim == 3:
        if mel.shape[-1] == 80 and mel.shape[1] != 80:
            mel = mel.transpose(1, 2)
        elif mel.shape[1] == 80:
            pass
        else:
            raise RuntimeError(f"Bad 3D mel shape: {tuple(mel.shape)}")
    else:
        raise RuntimeError(f"Bad mel rank: {mel.ndim}, shape={tuple(mel.shape)}")
    return mel.contiguous().float()


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def run_one(
    acoustic,
    vocoder,
    batch: Dict,
    duration_mode: str,
    sample_rate: int,
    device: torch.device,
) -> Tuple[float, float, int]:
    synchronize_if_cuda(device)
    t0 = time.perf_counter()

    mel = acoustic_forward(acoustic, batch, duration_mode=duration_mode)
    mel_b80t = ensure_mel_b80t(mel)
    wav = vocoder(mel_b80t)

    synchronize_if_cuda(device)
    elapsed = time.perf_counter() - t0

    num_samples = int(wav.shape[-1])
    audio_seconds = num_samples / float(sample_rate)
    return elapsed, audio_seconds, num_samples


def summarize(rows: List[Dict]) -> Dict[str, Dict]:
    by_system = {}
    for system_id, system_name in SYSTEMS:
        srows = [r for r in rows if r["system_id"] == system_id]
        total_compute = sum(float(r["compute_seconds"]) for r in srows)
        total_audio = sum(float(r["audio_seconds"]) for r in srows)
        rtfs = [float(r["rtf"]) for r in srows]
        by_system[system_id] = {
            "system_name": system_name,
            "n_timed_runs": len(srows),
            "total_compute_seconds": total_compute,
            "total_audio_seconds": total_audio,
            "global_rtf": total_compute / max(total_audio, 1e-12),
            "mean_per_run_rtf": mean(rtfs) if rtfs else None,
            "median_per_run_rtf": median(rtfs) if rtfs else None,
        }
    return by_system


def main() -> None:
    parser = argparse.ArgumentParser(description="Final full text/phone-to-WAV RTF A/B/C/D benchmark.")
    parser.add_argument("--fp32_acoustic_ckpt", default="fastspeech2_teacher_fp32_mfa_sil_norm_pe_best.pth")
    parser.add_argument("--tws_acoustic_ckpt", default="kd_results/checkpoints/fastspeech2_binary_tws_kd.pth")
    parser.add_argument("--fp32_vocoder_ckpt", default="/home/worke/FastSpeech2/hifigan/generator_universal.pth.tar")
    parser.add_argument("--tws_vocoder_ckpt", default="checkpoints_vocoder_tws_resblocks_final/hifigan_binary_tws_kd_best.pth")
    parser.add_argument("--hifigan_config_json", default="/home/worke/FastSpeech2/hifigan/config.json")
    parser.add_argument("--replace_mode", default="resblocks")
    parser.add_argument("--alpha_init", default="mean_abs_half")
    parser.add_argument(
        "--heldout_bundle_dir",
        type=Path,
        default=Path("vocoder_mel_exports/fp32_mfa_pe_test297"),
        help="Folder of held-out exported FP32 mel bundles used only to recover utt_id selection.",
    )
    parser.add_argument("--max_samples", type=int, default=297)
    parser.add_argument("--warmup_samples", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--duration_mode", choices=["gt", "pred"], default="gt")
    parser.add_argument("--sample_rate", type=int, default=22050)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out_dir", type=Path, default=Path("rtf_end_to_end_abcd_final"))
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available.")
    device = torch.device(args.device)
    print("Device:", device)
    print("Duration mode:", args.duration_mode)

    print("[1/5] Loading acoustic models...")
    fp32_acoustic, acoustic_config = build_fp32_acoustic(args.fp32_acoustic_ckpt, device)
    tws_acoustic, _ = build_binary_tws_acoustic(args.tws_acoustic_ckpt, device)

    print("[2/5] Loading vocoders...")
    fp32_vocoder = load_fp32_generator(args.fp32_vocoder_ckpt, args.hifigan_config_json, device)
    tws_vocoder = load_quant_generator(
        args.tws_vocoder_ckpt,
        args.hifigan_config_json,
        args.replace_mode,
        args.alpha_init,
        device,
    )

    print("[3/5] Building held-out batches...")
    dataset = LibriTTSMFAPitchEnergyDataset(config=acoustic_config, max_utts=None)
    utt_ids = extract_utt_ids_from_bundle_dir(args.heldout_bundle_dir)
    batches_cpu = build_selected_batches(dataset, utt_ids, args.max_samples)
    batches = [to_device(b, device) for b in batches_cpu]
    print("Held-out batches:", len(batches))

    system_models = {
        "A": (fp32_acoustic, fp32_vocoder),
        "B": (tws_acoustic, fp32_vocoder),
        "C": (fp32_acoustic, tws_vocoder),
        "D": (tws_acoustic, tws_vocoder),
    }

    print("[4/5] Warm-up...")
    warmup = batches[: max(0, min(args.warmup_samples, len(batches)))]
    for system_id, _ in SYSTEMS:
        acoustic, vocoder = system_models[system_id]
        for batch in warmup:
            run_one(acoustic, vocoder, batch, args.duration_mode, args.sample_rate, device)
    print("Warm-up complete.")

    print("[5/5] Timed RTF benchmark...")
    rows = []
    for repeat_idx in range(1, args.repeats + 1):
        print(f"Repeat {repeat_idx}/{args.repeats}")
        for system_id, system_name in SYSTEMS:
            acoustic, vocoder = system_models[system_id]
            for sample_idx, batch in enumerate(batches):
                elapsed, audio_sec, wav_samples = run_one(
                    acoustic, vocoder, batch, args.duration_mode, args.sample_rate, device
                )
                utt_id = str(batch.get("_utt_id", sample_idx))
                row = {
                    "repeat": repeat_idx,
                    "system_id": system_id,
                    "system_name": system_name,
                    "sample_index": sample_idx,
                    "utt_id": utt_id,
                    "compute_seconds": elapsed,
                    "audio_seconds": audio_sec,
                    "wav_samples": wav_samples,
                    "rtf": elapsed / max(audio_sec, 1e-12),
                    "duration_mode": args.duration_mode,
                }
                rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    detail_csv = args.out_dir / "rtf_end_to_end_abcd_detail.csv"
    with detail_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    summary_json = args.out_dir / "rtf_end_to_end_abcd_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary_csv = args.out_dir / "rtf_end_to_end_abcd_summary.csv"
    summary_rows = []
    for system_id, metrics in summary.items():
        summary_rows.append({"system_id": system_id, **metrics})
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("[DONE] Final end-to-end RTF benchmark complete")
    print("Detail CSV:", detail_csv)
    print("Summary CSV:", summary_csv)
    print("Summary JSON:", summary_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
