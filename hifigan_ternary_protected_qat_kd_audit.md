# Ternary Protected QAT/KD Audit

The trained checkpoint `hifigan_ternary_kd/hifigan_ternary_kd_best_dequant.pth.tar` is the combined ternary protection + QAT + KD recipe.

Checkpoint metadata:

| Field | Value |
|---|---|
| Quantization recipe | `protected_ternary_kd_resblocks` |
| Teacher | `fp32_hifigan_output` |
| Loss | `wav_l1_loss + stft_loss` |
| Protected prefixes | `conv_pre`, `ups.`, `conv_post` |
| Replaced modules | 72 HiFi-GAN `resblocks.*` Conv1d layers |

Implementation evidence:

- `hifigan_qat_kd_common.py` defines `PROTECTED_PREFIXES = ("conv_pre", "ups.", "conv_post")`.
- The replacement function only replaces modules whose names start with `resblocks.`.
- Therefore the upsampling stack `ups.*`, `conv_pre`, and `conv_post` stay in FP32.
- The ternary script uses the same training loop as INT4 QAT/KD, with fake quantization active during training and a dequantized checkpoint exported for normal HiFi-GAN inference.

Result on 50 FP32-mel samples against `ground_truth_refs_fp32mel_50`:

| Method | PESQ-WB | STOI | ESTOI |
|---|---:|---:|---:|
| Ternary PTQ | 1.0964 | 0.4270 | 0.1009 |
| Ternary protected QAT/KD | 1.1914 | 0.7386 | 0.5169 |

Conclusion: the combined ternary protection + QAT + KD experiment has already been run. It strongly recovers intelligibility but does not close the remaining quality gap to protected INT4 QAT.
