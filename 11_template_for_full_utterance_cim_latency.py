#!/usr/bin/env python3
"""
11_template_for_full_utterance_cim_latency.py

Template for the NEXT stage after architecture-level scheduling.

Why this exists
---------------
The current design-point analysis quantifies:
- logical tile count,
- reconfiguration passes,
- one structural frame-sweep scheduling rounds.

A true end-to-end TTS ASIC latency model must multiply each layer's mapped
tile schedule by actual invocation counts:
- FastSpeech2 token/frame lengths,
- duration expansion effects,
- HiFi-GAN Conv1d temporal output positions.

This script is intentionally a template. It records the quantities you need
to collect from inference traces before claiming utterance-level ASIC latency.
"""

from pathlib import Path

TEXT = """
Needed for utterance-level TTS ASIC latency
===========================================

1. Acoustic model runtime trace per utterance
---------------------------------------------
For each quantized FastSpeech2 Binary/TWS layer:
- layer_name
- matrix shape M x N
- number of times the layer is invoked
- sequence length / token count for that invocation
- any padding length used

2. Vocoder Conv1d runtime trace per utterance
---------------------------------------------
For each quantized HiFi-GAN Binary/TWS Conv1d layer:
- layer_name
- output temporal length T_out
- number of Conv1d windows processed
- whether dilation/padding changes output length

3. Hardware schedule parameters
-------------------------------
- physical PE groups G
- serial vs paired-parallel TWS basis
- reference cycles per tile frame
- weight update/reconfiguration cycles
- buffer/fifo overlap assumptions

4. True latency calculation skeleton
------------------------------------
latency_cycles =
    sum_over_layers(
        invocation_count(layer)
        * temporal_positions(layer)
        * compute_rounds_per_position(layer)
    )
    + weight_reconfiguration_cycles
    + explicit non-CIM overheads

Do not claim full utterance ASIC latency until these traces are collected.
"""

def main():
    out = Path("cim_tts_asic_reports/full_utterance_latency_trace_requirements.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEXT.strip() + "\n", encoding="utf-8")
    print("[DONE] Wrote:", out)
    print(TEXT)

if __name__ == "__main__":
    main()
