"""Simulated Raspberry Pi 3 report (no Pi hardware needed).

Builds results/pi_simulation_report.md from the benchmark files you already have.
Every number is labelled: MEASURED ON THIS PC, or SIMULATED (an assumption about
a Raspberry Pi 3). It makes NO claim about Pi speed.

What it does
  * memory fit: compares each model's measured memory (from scripts/12 and
    scripts/13) with the RAM a 1 GB Pi has left after the OS;
  * selector: asks the project's resource-aware selector what it would choose
    on that simulated device, for every priority mode;
  * lists the PC-measured quality / latency, and a limitations statement.

Usage (project root, venv active), after scripts 12 (and optionally 13):
    python scripts/14_simulated_pi_report.py
    python scripts/14_simulated_pi_report.py --ram-total 1024 --os-reserve 150 --cores 4
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PYTORCH_RESULTS = [
    ("baseline.json", "SmolVLM-256M FP32 (PyTorch)"),
    ("quantized_dynamic.json", "SmolVLM-256M INT8 (PyTorch)"),
    ("smolvlm2_baseline.json", "SmolVLM2-256M FP32 (PyTorch)"),
    ("smolvlm2_quantized.json", "SmolVLM2-256M INT8 (PyTorch)"),
]
PRIORITIES = ["fast", "balanced", "accuracy", "memory", "auto"]

LIMITATIONS = """\
* No Raspberry Pi hardware was used. Memory numbers are measured on a PC (x86-64);
  a Pi (ARM) uses a similar but not identical amount.
* Latency is NOT reported for the Pi. A Pi 3 CPU is much slower than a PC CPU and no
  conversion factor has been measured, so PC latencies are shown for reference only.
* The operating-system reserve is an assumption (see the table above), not a measurement.
* The PyTorch rows are listed for comparison; on a 1 GB Pi the intended runtime is the
  GGUF model in llama.cpp, which does not need PyTorch.
* Camera, thermal behaviour and power supply are not covered by this simulation.
"""


def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def fit_verdict(needed_mb, available_mb):
    if needed_mb is None:
        return "no measurement"
    if needed_mb <= available_mb:
        return f"FITS (headroom {available_mb - needed_mb:.0f} MB)"
    return f"DOES NOT FIT (needs {needed_mb - available_mb:.0f} MB more)"


def memory_rows(results_dir, available_mb, runner_mb):
    rows = []
    for filename, label in PYTORCH_RESULTS:
        data = load_json(Path(results_dir) / filename)
        if data is None:
            continue
        if "isolated_footprint_mb" in data:
            needed, note = data["isolated_footprint_mb"], "isolated measurement"
        elif "model_footprint_mb" in data:
            needed = data["model_footprint_mb"]
            note = "OLD measurement, not isolated - re-run scripts/12 for a trustworthy value"
        else:
            needed, note = None, ""
        rows.append((label, needed, note))
    for path in sorted(Path(results_dir).glob("gguf_*.json")):
        data = load_json(path)
        if not data:
            continue
        server = data.get("server_peak_rss_mb")
        needed = None if server is None else server + runner_mb
        note = (f"llama-server peak {server} MB + {runner_mb:.0f} MB assumed for the Python runner"
                if server is not None else "server memory was not measured (pass --server-pid)")
        rows.append((f"GGUF '{data.get('name', path.stem)}' (llama.cpp)", needed, note))
    return [(label, needed, fit_verdict(needed, available_mb), note)
            for label, needed, note in rows]


def selector_rows(select_fn, available_mb, cores):
    rows = []
    for priority in PRIORITIES:
        result = select_fn(ram_available_mb=available_mb, cpu_cores=cores, priority=priority)
        if not result.get("selected"):
            rows.append((priority, "none", result.get("explanation", "")))
            continue
        profile = result["profile"]
        text = f"{profile.get('display_name', result['selected'])}"
        if result.get("fallback_used"):
            text += " (smallest available; nothing fits comfortably)"
        rows.append((priority, text, result.get("explanation", "")))
    return rows


def measured_rows(results_dir):
    rows = []
    for filename, label in PYTORCH_RESULTS:
        data = load_json(Path(results_dir) / filename)
        if data:
            rows.append((label, data))
    for path in sorted(Path(results_dir).glob("gguf_*.json")):
        data = load_json(path)
        if data:
            rows.append((f"GGUF '{data.get('name', path.stem)}'", data))
    return rows


def fmt(value, spec="{:.0f}", missing="-"):
    return missing if value is None else spec.format(value)


def build_report(results_dir, ram_total=1024, os_reserve=150, cores=4, runner_mb=60,
                 select_fn=None, today=None):
    available = ram_total - os_reserve
    today = today or date.today().isoformat()
    lines = [
        "# Simulated Raspberry Pi 3 evaluation",
        "",
        f"Generated {today}. **This is a simulation, not a hardware measurement.**",
        "",
        "## Simulated device (assumptions)",
        "",
        "| Item | Value | Basis |",
        "|---|---|---|",
        f"| Total RAM | {ram_total} MB | Raspberry Pi 3 specification |",
        f"| OS and services reserve | {os_reserve} MB | **assumption** (Raspberry Pi OS Lite) |",
        f"| RAM available to the model | {available} MB | total minus reserve |",
        f"| CPU cores | {cores} | Raspberry Pi 3 specification |",
        "",
        "## Memory fit (MEASURED ON THIS PC vs the simulated budget)",
        "",
    ]
    memory = memory_rows(results_dir, available, runner_mb)
    if memory:
        lines += ["| Model | Memory needed | Verdict | Note |", "|---|---|---|---|"]
        for label, needed, verdict, note in memory:
            lines.append(f"| {label} | {fmt(needed)} MB | {verdict} | {note} |")
    else:
        lines.append("No result files found. Run `scripts/12_benchmark_variants.py` first.")
    lines += ["", "## What the resource-aware selector chooses on this simulated device", ""]
    if select_fn is None:
        from utils.model_selector import select_model as select_fn
    lines += ["| Priority | Selected model | Reason |", "|---|---|---|"]
    for priority, model, reason in selector_rows(select_fn, available, cores):
        lines.append(f"| {priority} | {model} | {reason} |")
    lines += ["", "## Quality and speed (MEASURED ON THIS PC; not Pi figures)", ""]
    measured = measured_rows(results_dir)
    if measured:
        lines += ["| Model | Mean latency (PC) | BLEU-4 | Invalid captions |", "|---|---|---|---|"]
        for label, data in measured:
            invalid = data.get("invalid_caption_rate")
            lines.append(
                f"| {label} | {fmt(data.get('mean_latency_ms'))} ms | "
                f"{fmt(data.get('bleu4'), '{:.3f}')} | "
                f"{fmt(None if invalid is None else 100 * invalid, '{:.1f}%')} |")
    else:
        lines.append("No measurements found.")
    lines += ["", "## Limitations", "", LIMITATIONS]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ram-total", type=float, default=1024)
    parser.add_argument("--os-reserve", type=float, default=150,
                        help="MB assumed used by the OS and services (default 150)")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--runner-mb", type=float, default=60,
                        help="MB assumed for the Python camera runner (default 60)")
    parser.add_argument("--results", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--out", default=None, help="default: <results>/pi_simulation_report.md")
    args = parser.parse_args(argv)

    report = build_report(args.results, args.ram_total, args.os_reserve, args.cores,
                          args.runner_mb)
    out = Path(args.out) if args.out else Path(args.results) / "pi_simulation_report.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved {out}")
    return report


if __name__ == "__main__":
    main()
