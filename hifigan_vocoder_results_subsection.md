# HiFi-GAN Vocoder Quantization Results

The HiFi-GAN vocoder results show a clear separation between the practical low-bit tier and the ultra-low-bit exploratory tier. All methods are evaluated on the same 50 FP32-mel samples against `ground_truth_refs_fp32mel_50`.

| Vocoder tier | PESQ-WB ↑ | STOI ↑ | ESTOI ↑ | Interpretation |
|---|---:|---:|---:|---|
| FP32 HiFi-GAN | 1.6720 | 0.8319 | 0.6911 | Reference vocoder |
| INT4 protected + QAT | 1.6025 | 0.8298 | 0.6882 | Near-lossless intelligibility |
| Ternary protected + KD/QAT | 1.1914 | 0.7386 | 0.5169 | Intelligible, but perceptually degraded |
| Ternary PTQ | 1.0964 | 0.4270 | 0.1009 | Collapsed ultra-low-bit baseline |

The strongest vocoder result is protected INT4 QAT. Keeping the sensitive HiFi-GAN front/end and upsampling layers in FP32 (`conv_pre`, `ups.*`, `conv_post`) while quantizing the residual-block convolutions to INT4 recovers almost all intelligibility relative to FP32, with only a small gap in STOI and ESTOI. This makes protected INT4 QAT the practical deployment target for the vocoder.

The ternary ablation shows that distillation is still useful for the vocoder, but not sufficient to make ternary competitive with INT4. Protected ternary teacher-wav KD/QAT improves STOI from 0.4270 to 0.7386 and ESTOI from 0.1009 to 0.5169, confirming that KD recovers much of the intelligibility lost by ternary PTQ. However, PESQ only improves from 1.0964 to 1.1914, so the recovered ternary vocoder remains audibly degraded even though speech intelligibility improves substantially.

Overall, the vocoder result should be framed as a two-tier finding: protected INT4 QAT is near-lossless and ready to feature as the headline result, while ternary KD/QAT demonstrates meaningful ultra-low-bit recovery but remains future work for perceptual quality.
