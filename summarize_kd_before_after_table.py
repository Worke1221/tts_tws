#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


DEFAULT_E2E_MODELS = [
    {
        "label": "Ternary",
        "path": "dequant_hifigan_quality_ternary_kd_compare_50.json",
        "before": "ternary_dequant",
        "after": "ternary_kd_dequant",
    },
    {
        "label": "Binary/TWS",
        "path": "dequant_hifigan_quality_binary_tws_kd_eval_50.json",
        "before": "binary_tws_dequant",
        "after": "binary_tws_kd_dequant",
    },
]

DEFAULT_KD_REPORTS = [
    {
        "label": "Ternary",
        "path": "ternary_kd_best_report.json",
    },
]


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def percent_reduction(before, after):
    if before == 0:
        return 0.0
    return 100.0 * (before - after) / before


def format_float(value):
    return f"{value:.4e}"


def format_percent(value):
    return f"{value:.1f}%"


def e2e_rows(model_specs):
    rows = []
    for spec in model_specs:
        data = read_json(spec["path"])
        summary = data["summary"]
        before = summary[spec["before"]]
        after = summary[spec["after"]]

        mse_before = float(before["avg_mse_vs_fp32_wav"])
        mse_after = float(after["avg_mse_vs_fp32_wav"])
        mae_before = float(before["avg_mae_vs_fp32_wav"])
        mae_after = float(after["avg_mae_vs_fp32_wav"])

        rows.append(
            {
                "Result type": "End-to-end wav",
                "Model": spec["label"],
                "MSE before KD": mse_before,
                "MSE after KD": mse_after,
                "MSE reduction": percent_reduction(mse_before, mse_after),
                "MAE before KD": mae_before,
                "MAE after KD": mae_after,
                "MAE reduction": percent_reduction(mae_before, mae_after),
                "Source": spec["path"],
                "Before method": spec["before"],
                "After method": spec["after"],
            }
        )
    return rows


def kd_report_rows(model_specs, metric_prefix):
    rows = []
    for spec in model_specs:
        data = read_json(spec["path"])
        before = data["before_kd_metrics"]
        after = data.get("after_kd_best_metrics", data["val_metrics"])

        mse_key = f"{metric_prefix}_mse"
        mae_key = f"{metric_prefix}_mae"
        mse_before = float(before[mse_key])
        mse_after = float(after[mse_key])
        mae_before = float(before[mae_key])
        mae_after = float(after[mae_key])

        rows.append(
            {
                "Result type": f"FastSpeech2 {metric_prefix}",
                "Model": spec["label"],
                "MSE before KD": mse_before,
                "MSE after KD": mse_after,
                "MSE reduction": percent_reduction(mse_before, mse_after),
                "MAE before KD": mae_before,
                "MAE after KD": mae_after,
                "MAE reduction": percent_reduction(mae_before, mae_after),
                "Source": spec["path"],
                "Before method": "before_kd_metrics",
                "After method": "after_kd_best_metrics",
            }
        )
    return rows


def print_markdown(rows):
    headers = [
        "Result type",
        "Model",
        "MSE before KD",
        "MSE after KD",
        "MSE reduction",
        "MAE before KD",
        "MAE after KD",
        "MAE reduction",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print(
            "| "
            + " | ".join(
                [
                    row["Result type"],
                    row["Model"],
                    format_float(row["MSE before KD"]),
                    format_float(row["MSE after KD"]),
                    format_percent(row["MSE reduction"]),
                    format_float(row["MAE before KD"]),
                    format_float(row["MAE after KD"]),
                    format_percent(row["MAE reduction"]),
                ]
            )
            + " |"
        )


def print_latex(rows):
    print(r"\begin{tabular}{llrrrrrr}")
    print(r"\toprule")
    print(
        "Result type & Model & MSE before KD & MSE after KD & MSE reduction & "
        r"MAE before KD & MAE after KD & MAE reduction \\"
    )
    print(r"\midrule")
    for row in rows:
        print(
            f"{row['Result type']} & "
            f"{row['Model']} & "
            f"{format_float(row['MSE before KD'])} & "
            f"{format_float(row['MSE after KD'])} & "
            f"{format_percent(row['MSE reduction'])} & "
            f"{format_float(row['MAE before KD'])} & "
            f"{format_float(row['MAE after KD'])} & "
            f"{format_percent(row['MAE reduction'])} \\\\"
        )
    print(r"\bottomrule")
    print(r"\end{tabular}")


def write_csv(rows, path):
    if not path:
        return
    fieldnames = [
        "Result type",
        "Model",
        "MSE before KD",
        "MSE after KD",
        "MSE reduction",
        "MAE before KD",
        "MAE after KD",
        "MAE reduction",
        "Source",
        "Before method",
        "After method",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Create before/after KD MSE and MAE reduction tables."
    )
    parser.add_argument(
        "--mode",
        choices=["both", "e2e_wav", "kd_report"],
        default="both",
        help=(
            "both prints FastSpeech2 KD validation and end-to-end waveform KD; "
            "e2e_wav uses generated waveform quality JSONs; "
            "kd_report uses KD validation reports."
        ),
    )
    parser.add_argument(
        "--metric_prefix",
        choices=["kd_mel", "gt_mel"],
        default="kd_mel",
        help="For --mode kd_report only: compare student against teacher mel or ground-truth mel.",
    )
    parser.add_argument("--csv", default="", help="Optional CSV output path.")
    parser.add_argument("--latex", action="store_true", help="Print LaTeX table instead of Markdown.")
    args = parser.parse_args()

    if args.mode == "both":
        rows = kd_report_rows(DEFAULT_KD_REPORTS, args.metric_prefix)
        rows.extend(e2e_rows(DEFAULT_E2E_MODELS))
    elif args.mode == "e2e_wav":
        rows = e2e_rows(DEFAULT_E2E_MODELS)
    else:
        rows = kd_report_rows(DEFAULT_KD_REPORTS, args.metric_prefix)

    if args.latex:
        print_latex(rows)
    else:
        print_markdown(rows)

    write_csv(rows, args.csv)
    if args.csv:
        print(f"\nSaved CSV: {args.csv}")


if __name__ == "__main__":
    main()
