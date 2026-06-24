#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


OUT_DIR = Path("tts_ternary_hardware_package")


RUNS = [
    {
        "label": "FP32 baseline",
        "weights": "FP32",
        "activations": "FP32",
        "path": "full_rtf_fp32.json",
        "benchmark_group": "legacy_5_sample",
        "status": "Baseline timing",
    },
    {
        "label": "INT8 PTQ FastSpeech2",
        "weights": "INT8 acoustic",
        "activations": "FP32",
        "path": "full_rtf_int8_ptq.json",
        "benchmark_group": "legacy_5_sample",
        "status": "PTQ acoustic timing",
    },
    {
        "label": "INT4 PTQ FastSpeech2",
        "weights": "INT4 acoustic",
        "activations": "FP32",
        "path": "full_rtf_int4_ptq.json",
        "benchmark_group": "legacy_5_sample",
        "status": "PTQ acoustic timing",
    },
    {
        "label": "Ternary QAT FastSpeech2",
        "weights": "Ternary acoustic",
        "activations": "FP32",
        "path": "full_rtf_ternary_qat.json",
        "benchmark_group": "legacy_5_sample",
        "status": "QAT acoustic timing",
    },
    {
        "label": "Ternary KD FastSpeech2",
        "weights": "Ternary acoustic",
        "activations": "FP32",
        "path": "full_rtf_ternary_kd.json",
        "benchmark_group": "legacy_5_sample",
        "status": "KD acoustic timing",
    },
    {
        "label": "Sparse ternary KD FastSpeech2",
        "weights": "Sparse ternary acoustic",
        "activations": "FP32",
        "path": "full_rtf_sparse_ternary_t0p9_kd.json",
        "benchmark_group": "legacy_5_sample",
        "status": "Sparse KD acoustic timing",
    },
    {
        "label": "Binary/TWS KD FastSpeech2",
        "weights": "Binary/TWS acoustic",
        "activations": "FP32",
        "path": "full_rtf_binary_tws_kd.json",
        "benchmark_group": "legacy_5_sample",
        "status": "Binary/TWS KD acoustic timing",
    },
    {
        "label": "Ternary KD FastSpeech2, 50-sample run",
        "weights": "Ternary acoustic",
        "activations": "FP32",
        "path": "full_rtf_ternary_kd_50.json",
        "benchmark_group": "new_50_sample",
        "status": "Fast 50-sample timing run",
    },
]


def load_summary(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    summary = data.get("summary", {})
    return summary if isinstance(summary, dict) else {}


def real_time_status(rtf: Any) -> str:
    if rtf == "" or rtf is None:
        return ""
    rtf = float(rtf)
    if rtf < 1.0:
        return "Real-time"
    return "Slower than real-time"


def build_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    raw_rows: List[Dict[str, Any]] = []
    for spec in RUNS:
        s = load_summary(spec["path"])
        if not s:
            continue
        raw_rows.append({
            "system": spec["label"],
            "weights": spec["weights"],
            "activations": spec["activations"],
            "benchmark_group": spec["benchmark_group"],
            "N": s.get("num_files", ""),
            "avg_synthesis_time_sec": s.get("avg_synthesis_time_sec", ""),
            "avg_audio_duration_sec": s.get("avg_audio_duration_sec", ""),
            "avg_rtf": s.get("avg_rtf", ""),
            "real_time": real_time_status(s.get("avg_rtf", "")),
            "speedup_vs_fp32_same_group": "",
            "status": spec["status"],
            "source": spec["path"],
            "note": s.get("note", ""),
        })

    fp32_by_group = {
        r["benchmark_group"]: float(r["avg_rtf"])
        for r in raw_rows
        if r["system"] == "FP32 baseline" and r["avg_rtf"] != ""
    }
    for r in raw_rows:
        fp32 = fp32_by_group.get(r["benchmark_group"])
        if fp32 is not None and r["avg_rtf"] != "":
            r["speedup_vs_fp32_same_group"] = fp32 / float(r["avg_rtf"])
        rows.append(r)
    return rows


def fmt(value: Any, digits: int = 4) -> str:
    if value == "" or value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(path: Path, rows: List[Dict[str, Any]]) -> None:
    lines = [
        "# RTF Deployment Speed Table",
        "",
        "RTF is real-time factor: lower is faster. `RTF < 1` means faster than real-time synthesis.",
        "",
        "## Legacy 5-Sample Full-Pipeline Timing",
        "",
        "| System | Weights | N | Avg synth sec | Avg audio sec | RTF | Speedup vs FP32 | Real-time |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if r["benchmark_group"] != "legacy_5_sample":
            continue
        lines.append(
            "| "
            + " | ".join([
                r["system"],
                r["weights"],
                str(r["N"]),
                fmt(r["avg_synthesis_time_sec"]),
                fmt(r["avg_audio_duration_sec"]),
                fmt(r["avg_rtf"]),
                fmt(r["speedup_vs_fp32_same_group"]),
                r["real_time"],
            ])
            + " |"
        )

    lines += [
        "",
        "## 50-Sample Ternary Timing",
        "",
        "| System | Weights | N | Avg synth sec | Avg audio sec | RTF | Real-time |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if r["benchmark_group"] != "new_50_sample":
            continue
        lines.append(
            "| "
            + " | ".join([
                r["system"],
                r["weights"],
                str(r["N"]),
                fmt(r["avg_synthesis_time_sec"]),
                fmt(r["avg_audio_duration_sec"]),
                fmt(r["avg_rtf"]),
                r["real_time"],
            ])
            + " |"
        )

    lines += [
        "",
        "## Interpretation",
        "",
        "- The 5-sample timing table is the fair same-script comparison against FP32.",
        "- The 50-sample ternary timing shows the best current ternary deployment run, but should not be directly compared to the older 5-sample shell-style timings unless the timing harness is identical.",
        "- Hardware usefulness should be reported together with the quality table: ternary keeps STOI/ESTOI close to the FP32-activation ternary result while having verified 119-layer ternary export.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    csv_path = OUT_DIR / "RTF_DEPLOYMENT_TABLE.csv"
    json_path = OUT_DIR / "RTF_DEPLOYMENT_TABLE.json"
    md_path = OUT_DIR / "RTF_DEPLOYMENT_TABLE.md"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    write_markdown(md_path, rows)

    print("[DONE] wrote:", csv_path)
    print("[DONE] wrote:", json_path)
    print("[DONE] wrote:", md_path)
    print()
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
