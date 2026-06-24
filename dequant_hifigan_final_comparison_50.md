# HiFi-GAN Quantization Comparison (50 Samples)

References are ground-truth WAVs from `ground_truth_refs_fp32mel_50`.
Waveform-distance columns compare each method against the generated FP32 HiFi-GAN WAV on the same mel input.

| Method | N | PESQ-WB ↑ | ΔPESQ vs FP32 | STOI ↑ | ΔSTOI | ESTOI ↑ | ΔESTOI | SNR vs FP32 WAV ↑ | MAE vs FP32 WAV ↓ | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fp32 | 50 | 1.6765 | 0.0000 | 0.8319 | 0.0000 | 0.6910 | 0.0000 | inf | 0.0000 | Reference vocoder |
| int8_dequant | 50 | 1.6717 | -0.0048 | 0.8295 | -0.0025 | 0.6874 | -0.0036 | 4.84 | 0.0062 | INT8 weight-only sanity check |
| int4_dequant | 50 | 1.3063 | -0.3702 | 0.8007 | -0.0312 | 0.6362 | -0.0549 | 0.34 | 0.0127 | All conv weights INT4 PTQ |
| int4_protected_dequant | 50 | 1.4933 | -0.1832 | 0.8231 | -0.0088 | 0.6799 | -0.0111 | 4.78 | 0.0071 | INT4 PTQ, sensitive layers FP32 |
| int4_qat_protected_dequant | 50 | 1.5914 | -0.0851 | 0.8285 | -0.0034 | 0.6870 | -0.0040 | 7.05 | 0.0055 | Protected INT4 QAT, 40 steps |
| int4_qat_protected_long_dequant | 50 | 1.5982 | -0.0783 | 0.8298 | -0.0021 | 0.6882 | -0.0029 | 9.17 | 0.0042 | Protected INT4 QAT, best of 400-step run |
| ternary_dequant | 50 | 1.0944 | -0.5820 | 0.4269 | -0.4050 | 0.1005 | -0.5906 | -0.00 | 0.0132 | Ternary PTQ/dequant ablation |
| ternary_kd_dequant | 50 | 1.1914 | -0.4850 | 0.7386 | -0.0933 | 0.5169 | -0.1741 | 0.08 | 0.0131 | Protected ternary teacher-wav KD/QAT, 400 steps |
| sparse_t0_dequant | 50 | 1.0550 | -0.6215 | 0.3716 | -0.4604 | -0.0827 | -0.7738 | -0.01 | 0.0132 | Sparse ternary PTQ/dequant ablation |
| binary_tws_dequant | 50 | 1.0910 | -0.5855 | 0.5010 | -0.3310 | 0.1227 | -0.5683 | -0.01 | 0.0133 | Binary/TWS PTQ/dequant ablation |

Main takeaway: protected INT4 QAT is the headline vocoder result, nearly closing the intelligibility gap to FP32 (`STOI -0.0021`, `ESTOI -0.0029`) while leaving PESQ as the main residual quality gap. Protected teacher-wav KD/QAT substantially improves ternary over ternary PTQ (`STOI +0.3116`, `ESTOI +0.4160`), but it still remains well below protected INT4 QAT and should be framed as intelligible but perceptually degraded.
