#!/usr/bin/env python3
import sys

from importlib.machinery import SourceFileLoader


def main():
    mod = SourceFileLoader("finetune_qat_kd", "01_finetune_qat_kd_mfa_pe.py").load_module()
    sys.argv = [
        sys.argv[0],
        "--student_type",
        "int4",
        "--student_init_ckpt",
        "fastspeech2_teacher_fp32_mfa_sil_norm_pe_best.pth",
        "--out_ckpt",
        "kd_results/checkpoints/fastspeech2_int4_kd.pth",
        *sys.argv[1:],
    ]
    mod.main()


if __name__ == "__main__":
    main()
