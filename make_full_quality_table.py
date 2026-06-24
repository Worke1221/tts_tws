#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional


OUT_DIR = Path("tts_ternary_hardware_package")


def load_json(path: str | Path) -> Optional[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def first_summary(path: str | Path) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    data = load_json(path)
    if not data or "summary" not in data:
        return None, None
    summary = data["summary"]
    if isinstance(summary, dict) and "avg_pesq_wb" in summary:
        return summary.get("method"), summary
    if isinstance(summary, dict):
        for method, values in summary.items():
            if isinstance(values, dict) and "avg_pesq_wb" in values:
                return method, values
    return None, None


def rtf(path: str | Path) -> Optional[float]:
    data = load_json(path)
    if not data:
        return None
    summary = data.get("summary", {})
    value = summary.get("avg_rtf")
    return float(value) if value is not None else None


def quality(path: str | Path) -> Dict[str, Any]:
    data = load_json(path)
    if not data:
        return {}
    summary = data.get("summary", {})
    return summary if isinstance(summary, dict) else {}


def row(
    system: str,
    weights: str,
    activations: str,
    layers: str,
    metric_path: str | Path | None = None,
    rtf_path: str | Path | None = None,
    status: str = "",
    source: str = "",
    manual: Optional[Dict[str, Any]] = None,
    quality_path: str | Path | None = None,
) -> Dict[str, Any]:
    metrics = manual or {}
    method = ""
    if metric_path:
        method, loaded = first_summary(metric_path)
        if loaded:
            metrics = loaded

    q = quality(quality_path) if quality_path else {}
    return {
        "system": system,
        "weights": weights,
        "activations": activations,
        "layers_exported": layers,
        "N": metrics.get("num_files", ""),
        "PESQ_WB": metrics.get("avg_pesq_wb", ""),
        "STOI": metrics.get("avg_stoi", ""),
        "ESTOI": metrics.get("avg_estoi", ""),
        "RTF": rtf(rtf_path) if rtf_path else "",
        "wav_snr_db_vs_fp32": q.get("avg_snr_db_vs_fp32_wav", ""),
        "wav_mae_vs_fp32": q.get("avg_mae_vs_fp32_wav", ""),
        "bad_audio_values": q.get("total_quant_bad_audio_values", ""),
        "status": status,
        "metric_method": method,
        "source": source or str(metric_path or ""),
    }


def fmt(value: Any, digits: int = 4) -> str:
    if value == "" or value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(path: Path, rows: list[Dict[str, Any]]) -> None:
    headers = [
        "System",
        "Weights",
        "Activations",
        "Layers",
        "N",
        "PESQ-WB",
        "STOI",
        "ESTOI",
        "RTF",
        "Status",
    ]
    lines = [
        "# Full TTS Quality Table",
        "",
        "| " + " | ".join(headers) + " |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    r["system"],
                    r["weights"],
                    r["activations"],
                    str(r["layers_exported"]),
                    str(r["N"]),
                    fmt(r["PESQ_WB"]),
                    fmt(r["STOI"]),
                    fmt(r["ESTOI"]),
                    fmt(r["RTF"]),
                    r["status"],
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Ternary hardware export covers 47 FastSpeech2 layers and 72 HiFi-GAN layers, total 119.",
        "- INT8 activation ternary result uses the exact ternary retrain checkpoint and matched references.",
        "- INT4 end-to-end row is included from the previously reported aggregate because no matching aggregate JSON was found in this folder.",
        "- RTF values come from available `full_rtf_*.json` timing files; some older RTF runs used smaller sample counts.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        row(
            "INT4 FastSpeech2 + INT4 HiFi-GAN",
            "INT4",
            "FP32",
            "not packaged here",
            rtf_path="full_rtf_int4_ptq.json",
            status="Best quality reported",
            source="reported aggregate",
            manual={
                "num_files": 50,
                "avg_pesq_wb": 1.5982,
                "avg_stoi": 0.8298,
                "avg_estoi": 0.6882,
            },
        ),
        row(
            "Ternary FastSpeech2 + Ternary HiFi-GAN",
            "Ternary",
            "FP32",
            "119",
            metric_path="e2e_fs2_ternary_retrain_metrics.json",
            rtf_path="full_rtf_ternary_kd_50.json",
            status="Hardware exported + 128x128 tile PASS",
        ),
        row(
            "Ternary FastSpeech2 + Ternary HiFi-GAN",
            "Ternary",
            "INT8",
            "119",
            metric_path="/tmp/worke/ternary_retrain_exact_int8act/pesq_stoi.json",
            rtf_path="full_rtf_ternary_kd_50.json",
            quality_path="/tmp/worke/ternary_retrain_exact_int8act/quality.json",
            status="Best ternary hardware candidate",
        ),
        row(
            "Binary/TWS FastSpeech2 + Binary/TWS HiFi-GAN",
            "Binary/TWS",
            "FP32",
            "119",
            metric_path="e2e_fs2_binary_hifigan_binary_metrics_clean.json",
            rtf_path="full_rtf_binary_tws_kd.json",
            status="Most aggressive compression",
        ),
        row(
            "Binary/TWS HiFi-GAN activation stress",
            "Binary/TWS vocoder",
            "INT8",
            "72 vocoder",
            metric_path="/tmp/worke/hifigan_activation_quant_quality/metrics/hifigan_binary_tws_kd_int8_act_pesq_stoi.json",
            quality_path="/tmp/worke/hifigan_activation_quant_quality/metrics/hifigan_binary_tws_kd_int8_act_quality.json",
            status="Vocoder activation check",
        ),
        row(
            "Binary/TWS HiFi-GAN activation stress",
            "Binary/TWS vocoder",
            "INT4",
            "72 vocoder",
            metric_path="/tmp/worke/hifigan_activation_quant_quality/metrics/hifigan_binary_tws_kd_int4_act_pesq_stoi.json",
            quality_path="/tmp/worke/hifigan_activation_quant_quality/metrics/hifigan_binary_tws_kd_int4_act_quality.json",
            status="Ultra-low-bit stress test",
        ),
    ]

    csv_path = OUT_DIR / "FULL_QUALITY_TABLE.csv"
    md_path = OUT_DIR / "FULL_QUALITY_TABLE.md"
    json_path = OUT_DIR / "FULL_QUALITY_TABLE.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(md_path, rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("[DONE] wrote:", csv_path)
    print("[DONE] wrote:", md_path)
    print("[DONE] wrote:", json_path)
    print()
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
