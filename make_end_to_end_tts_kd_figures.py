#!/usr/bin/env python3
import argparse
import html
import json
from pathlib import Path


MODELS = [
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


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def percent_reduction(before, after):
    if before == 0:
        return 0.0
    return 100.0 * (before - after) / before


def collect_rows():
    rows = []
    for spec in MODELS:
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
                "model": spec["label"],
                "mse_before": mse_before,
                "mse_after": mse_after,
                "mse_reduction": percent_reduction(mse_before, mse_after),
                "mae_before": mae_before,
                "mae_after": mae_after,
                "mae_reduction": percent_reduction(mae_before, mae_after),
                "num_files": int(before["num_files"]),
            }
        )
    return rows


def svg_text(x, y, text, size=18, weight="400", fill="#172026", anchor="middle"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}">{html.escape(text)}</text>'
    )


def svg_multiline(x, y, lines, size=16, weight="400", fill="#172026", anchor="middle", line_gap=22):
    out = []
    for i, line in enumerate(lines):
        out.append(svg_text(x, y + i * line_gap, line, size=size, weight=weight, fill=fill, anchor=anchor))
    return "\n".join(out)


def svg_box(x, y, w, h, title, subtitle="", fill="#f6f8fb", stroke="#9aa8b4"):
    lines = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>',
        svg_text(x + w / 2, y + 35, title, size=18, weight="700"),
    ]
    if subtitle:
        lines.append(svg_multiline(x + w / 2, y + 64, subtitle.split("\n"), size=13, fill="#43505a", line_gap=17))
    return "\n".join(lines)


def svg_arrow(x1, y1, x2, y2, stroke="#52616c"):
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{stroke}" stroke-width="2.2" marker-end="url(#arrow)"/>'
    )


def write_method_figure(path):
    w, h = 1250, 560
    boxes = [
        (50, 180, 150, 95, "Input text", "phonemes\nMFA durations"),
        (255, 165, 190, 125, "FP32 teacher", "FastSpeech2\nmel, duration,\npitch, energy"),
        (510, 165, 210, 125, "Low-bit student", "Ternary or\nBinary/TWS\nQAT modules"),
        (785, 165, 170, 125, "KD output", "student mel\nbefore/after KD"),
        (1010, 165, 190, 125, "HiFi-GAN", "waveform\nsynthesis"),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<defs>",
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#52616c"/>',
        "</marker>",
        "</defs>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(w / 2, 55, "End-to-End TTS Knowledge Distillation Evaluation", size=28, weight="700"),
        svg_text(
            w / 2,
            88,
            "Compare low-bit TTS output before and after KD against the FP32 end-to-end waveform reference",
            size=16,
            fill="#52616c",
        ),
    ]
    for box in boxes:
        parts.append(svg_box(*box))
    for x1, x2 in [(200, 255), (445, 510), (720, 785), (955, 1010)]:
        parts.append(svg_arrow(x1, 227, x2, 227))
    parts.extend(
        [
            svg_arrow(350, 165, 610, 125, stroke="#2b7a78"),
            svg_text(480, 112, "KD target", size=15, weight="700", fill="#2b7a78"),
            svg_box(332, 345, 250, 105, "Training objective", "GT mel MSE + teacher mel MSE\n+ duration, pitch, energy losses", fill="#eef7f6", stroke="#64a6a2"),
            svg_arrow(615, 345, 615, 290, stroke="#2b7a78"),
            svg_box(750, 345, 290, 105, "Reported metrics", "MSE and MAE before KD\nMSE and MAE after KD\npercentage reduction", fill="#fff7e8", stroke="#d7a642"),
            svg_arrow(900, 345, 900, 290, stroke="#b47d09"),
            svg_text(106, 512, "Models: Ternary and Binary/TWS", size=15, weight="700", fill="#43505a", anchor="start"),
            svg_text(106, 535, "Metric source: generated waveform vs FP32 generated waveform", size=15, fill="#43505a", anchor="start"),
            "</svg>",
        ]
    )
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def bar(x, y, width, height, fill, label=None):
    label_part = "" if label is None else svg_text(x + width / 2, y - 8, label, size=13, weight="700")
    return f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}" rx="3"/>\n{label_part}'


def write_results_figure(path, rows):
    w, h = 1250, 660
    plot_x, plot_y, plot_w, plot_h = 110, 145, 980, 390
    max_mse = max(max(r["mse_before"], r["mse_after"]) for r in rows) * 1.12
    max_mae = max(max(r["mae_before"], r["mae_after"]) for r in rows) * 1.12
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(w / 2, 50, "End-to-End TTS Error Before and After KD", size=28, weight="700"),
        svg_text(w / 2, 82, "Waveform MSE and MAE relative to FP32 end-to-end TTS output", size=16, fill="#52616c"),
        f'<line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" stroke="#263238" stroke-width="1.4"/>',
        f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" stroke="#263238" stroke-width="1.4"/>',
    ]
    for i in range(5):
        y = plot_y + plot_h - i * plot_h / 4
        parts.append(f'<line x1="{plot_x}" y1="{y}" x2="{plot_x + plot_w}" y2="{y}" stroke="#e3e8ee" stroke-width="1"/>')
    colors = {
        "mse_before": "#7a9cc6",
        "mse_after": "#244f7a",
        "mae_before": "#e3b15a",
        "mae_after": "#9a6512",
    }
    group_w = plot_w / len(rows)
    for idx, row in enumerate(rows):
        cx = plot_x + group_w * idx + group_w / 2
        base = plot_y + plot_h
        bar_w = 48
        offsets = [-90, -34, 34, 90]
        values = [
            ("mse_before", row["mse_before"], max_mse),
            ("mse_after", row["mse_after"], max_mse),
            ("mae_before", row["mae_before"], max_mae),
            ("mae_after", row["mae_after"], max_mae),
        ]
        for (key, value, denom), offset in zip(values, offsets):
            bh = (value / denom) * plot_h
            parts.append(bar(cx + offset - bar_w / 2, base - bh, bar_w, bh, colors[key], f"{value:.2e}"))
        parts.append(svg_text(cx, base + 34, row["model"], size=18, weight="700"))
        parts.append(svg_text(cx - 62, base + 60, f"MSE red. {row['mse_reduction']:.1f}%", size=14, fill="#244f7a"))
        parts.append(svg_text(cx + 73, base + 60, f"MAE red. {row['mae_reduction']:.1f}%", size=14, fill="#9a6512"))
    legend_x, legend_y = 845, 575
    legend_items = [
        ("MSE before KD", colors["mse_before"]),
        ("MSE after KD", colors["mse_after"]),
        ("MAE before KD", colors["mae_before"]),
        ("MAE after KD", colors["mae_after"]),
    ]
    for i, (label, color) in enumerate(legend_items):
        x = legend_x + (i % 2) * 190
        y = legend_y + (i // 2) * 26
        parts.append(f'<rect x="{x}" y="{y - 14}" width="18" height="18" rx="3" fill="{color}"/>')
        parts.append(svg_text(x + 28, y, label, size=14, fill="#263238", anchor="start"))
    parts.append(svg_text(110, 585, f"Evaluation set: 50 utterances", size=15, weight="700", anchor="start", fill="#43505a"))
    parts.append(svg_text(110, 612, "Negative reduction means KD increased the waveform error for that metric.", size=14, anchor="start", fill="#66737c"))
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def write_table(path, rows):
    lines = [
        "Model,MSE before KD,MSE after KD,MSE reduction,MAE before KD,MAE after KD,MAE reduction,num_files"
    ]
    for row in rows:
        lines.append(
            ",".join(
                [
                    row["model"],
                    f"{row['mse_before']:.8e}",
                    f"{row['mse_after']:.8e}",
                    f"{row['mse_reduction']:.1f}%",
                    f"{row['mae_before']:.8e}",
                    f"{row['mae_after']:.8e}",
                    f"{row['mae_reduction']:.1f}%",
                    str(row["num_files"]),
                ]
            )
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Make end-to-end TTS KD method/result SVG figures.")
    parser.add_argument("--out_dir", default="figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_rows()

    method_path = out_dir / "end_to_end_tts_kd_method.svg"
    result_path = out_dir / "end_to_end_tts_kd_results.svg"
    table_path = out_dir / "end_to_end_tts_kd_results.csv"
    write_method_figure(method_path)
    write_results_figure(result_path, rows)
    write_table(table_path, rows)

    print("Saved:", method_path)
    print("Saved:", result_path)
    print("Saved:", table_path)


if __name__ == "__main__":
    main()
