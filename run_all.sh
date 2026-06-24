#!/usr/bin/env bash
set -e

python 01_train_fp32_teacher.py
python 02_train_ternary_distill.py
python 03_convert_tws_binary.py
python 04_finetune_binary.py
python 05_evaluate_tts.py
python 06_export_binary_weights.py
