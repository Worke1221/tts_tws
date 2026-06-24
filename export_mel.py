# export_mel.py

import os
import argparse
import torch
from torch.utils.data import DataLoader

from config_tts import Config
from data_libritts import (
    preprocess_libritts,
    LibriTTSDataset,
    collate_fn,
    vocab_size
)
from fastspeech2_model import FastSpeech2Acoustic


def build_model(config, device, name="fp32"):
    if name != "fp32":
        raise NotImplementedError("Only FP32 model is supported in this export script.")

    path = "fastspeech2_teacher_fp32.pth"

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            f"Train first using: python 01_train_fp32_teacher.py"
        )

    ckpt = torch.load(path, map_location=device)

    ckpt_vocab_size = ckpt.get("vocab_size", config.vocab_size)
    print(f"Using checkpoint vocab size: {ckpt_vocab_size}")

    model = FastSpeech2Acoustic(
        config,
        vocab_size=ckpt_vocab_size
    ).to(device)

    state_dict = ckpt["model"]

    # Positional-encoding buffers may differ in sequence length when
    # metadata is rebuilt. They are deterministic buffers, so skip them
    # if checkpoint/model shapes do not match.
    for pe_key in ["pos_enc_text.pe", "pos_enc_mel.pe"]:
        if pe_key in state_dict:
            model_tensor = model.state_dict().get(pe_key, None)
            if model_tensor is not None and state_dict[pe_key].shape != model_tensor.shape:
                print(
                    f"Skipping {pe_key}: checkpoint {tuple(state_dict[pe_key].shape)} "
                    f"!= current model {tuple(model_tensor.shape)}"
                )
                state_dict.pop(pe_key)

    model.load_state_dict(state_dict, strict=False)
    model.eval()

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="fp32")
    parser.add_argument("--num_batches", type=int, default=5)
    parser.add_argument("--out_dir", default="vocoder_mel_exports/fp32")
    parser.add_argument("--force_rebuild_metadata", action="store_true")
    args = parser.parse_args()

    config = Config()
    config.vocab_size = vocab_size()
    device = config.device

    print("=" * 70)
    print("Export mel predictions")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Output dir: {args.out_dir}")

    metadata = preprocess_libritts(
        config,
        split=config.SPLIT,
        max_utts=config.MAX_UTTS,
        force_rebuild=args.force_rebuild_metadata
    )

    dataset = LibriTTSDataset(metadata, config=config)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS
    )

    model = build_model(config, device, args.model)

    os.makedirs(args.out_dir, exist_ok=True)

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= args.num_batches:
                break

            text_ids = batch["text_ids"].to(device)
            duration = batch["duration"].to(device)
            text_mask = batch["text_mask"].to(device)
            text_pad_mask = batch["text_pad_mask"].to(device)
            mel = batch["mel"].to(device)
            mel_mask = batch["mel_mask"].to(device)

            mel_max_len = mel.size(1)

            # Debug safety check before model forward
            text_min = int(text_ids.min().item())
            text_max = int(text_ids.max().item())
            embed_vocab_size = model.phoneme_emb.num_embeddings
            print(f"[DEBUG] text_ids min={text_min}, max={text_max}, vocab_size={embed_vocab_size}")

            if text_min < 0 or text_max >= embed_vocab_size:
                raise ValueError(
                    f"Invalid text_ids before model forward: min={text_min}, max={text_max}, "
                    f"but embedding vocab_size={embed_vocab_size}. "
                    "This indicates metadata/vocabulary mismatch."
                )

            mel_pred, dur_pred = model(
                text_ids=text_ids,
                duration=duration,
                mel_max_len=mel_max_len,
                text_mask=text_mask,
                text_pad_mask=text_pad_mask
            )

            save_path = os.path.join(args.out_dir, f"sample_{i:03d}.pt")

            torch.save({
                "utt_id": batch["utt_ids"][0],
                "text": batch["texts"][0],
                "wav_path": batch["wav_paths"][0],

                # [T, 80]
                "mel_pred": mel_pred[0].detach().cpu(),
                "mel_gt": mel[0].detach().cpu(),

                # [T]
                "mel_mask": mel_mask[0].detach().cpu(),

                "duration_pred": dur_pred[0].detach().cpu(),
                "duration_gt": duration[0].detach().cpu(),

                "note": (
                    "mel_pred and mel_gt are [T, 80]. "
                    "For HiFi-GAN, transpose to [1, 80, T] if needed."
                )
            }, save_path)

            print(f"Saved: {save_path}")
            print(f"  utt_id: {batch['utt_ids'][0]}")
            print(f"  text:   {batch['texts'][0][:120]}")
            print(f"  mel_pred shape: {tuple(mel_pred[0].shape)}")
            print(f"  mel_gt shape:   {tuple(mel[0].shape)}")

    print(f"Saved mel files to: {args.out_dir}")


if __name__ == "__main__":
    main()