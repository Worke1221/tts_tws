# Low-Bit TTS Quantization Pipeline: FP32 → Ternary → TWS Binary

This code implements a clean research pipeline for applying ternary/binary quantization to a FastSpeech2-style TTS acoustic model.

## Run order

```bash
python 01_train_fp32_teacher.py
python 02_train_ternary_distill.py
python 03_convert_tws_binary.py
python 04_finetune_binary.py
python 05_evaluate_tts.py
python 06_export_binary_weights.py
```

## Important first edit

Open `config_tts.py` and set:

```python
LIBRITTS_ROOT = "/your/path/to/LibriTTS"
```

## Files

- `config_tts.py`: shared configuration
- `data_libritts.py`: LibriTTS discovery, soundfile loading, mel extraction, character IDs
- `model_fastspeech2.py`: clean FastSpeech2-style acoustic model
- `quant_layers.py`: TernaryLinear, BinaryLinear, TWS conversion
- `losses_tts.py`: masked MSE and distillation loss
- `01_train_fp32_teacher.py`: train FP32 teacher
- `02_train_ternary_distill.py`: train ternary student with teacher distillation
- `03_convert_tws_binary.py`: convert ternary model to TWS binary model
- `04_finetune_binary.py`: fine-tune binary model
- `05_evaluate_tts.py`: compare FP32, ternary, binary
- `06_export_binary_weights.py`: export binary buffers for FPGA/HLS experiments

## FPGA deployment workflow (Appendix A)

The following scripts organize the trained quantized weights and generate
per-operator golden vectors for VCU128 FPGA bring-up:

```bash
# 1. Create TTS_weights/ folder layout and populate it from existing exports
python prepare_tts_weights_for_fpga.py \
    --fs2-ckpt fastspeech2_ternary_qat_mfa_sil_norm_pe.pth \
    --hifigan-ckpt /data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal.pth.tar \
    --hifigan-config /data/disk0/Home/worke/FastSpeech2/hifigan/config.json \
    --out-dir TTS_weights \
    --copy

# 2. Generate per-operator golden test vectors
python generate_fpga_golden_vectors.py \
    --fs2-ckpt fastspeech2_ternary_qat_mfa_sil_norm_pe.pth \
    --hifigan-ckpt /data/disk0/Home/worke/FastSpeech2/hifigan/generator_universal.pth.tar \
    --hifigan-config /data/disk0/Home/worke/FastSpeech2/hifigan/config.json \
    --tts-weights TTS_weights \
    --out-dir FPGA_demo_TTS/test_data \
    --mel-frames 64

# 3. Build and run the host test harness
cd FPGA_demo_TTS
make
./tts_fpga_demo --model FastSpeech2 --component encoder --layer encoder_layers__0__ffn__0 --test-data test_data --mode cpu
./tts_throughput --test-data test_data --iterations 10
```

New artifacts:

- `TTS_weights/` — FPGA-readable weight layout:
  - `FastSpeech2/{embedding,encoder,variance_adaptor,decoder,mel_projection}`
  - `HiFi-GAN/{pre_conv,upsample_layers,mrf_blocks,final_conv}`
  - `manifest.json` — unified layer inventory.
- `prepare_tts_weights_for_fpga.py` — maps existing ternary exports and exports
  protected FP32 layers (embedding, mel projection, conv_pre, ups, conv_post).
- `generate_fpga_golden_vectors.py` — records per-operator input/weight/scale/
  bias/output golden vectors.
- `FPGA_demo_TTS/` — C++ host skeleton (`tts_fpga_demo`, `tts_throughput`).

## Research notes

This is a clean baseline for algorithm-level research. For publication-level TTS results, replace approximate duration labels with forced-alignment durations from Montreal Forced Aligner or a trained aligner.

The binary layer is a PyTorch simulation, not final FPGA RTL. The export scripts create binary/ternary buffer files and CIM manifests for hardware mapping.
