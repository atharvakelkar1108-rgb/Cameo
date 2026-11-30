"""Build a provenance-aware project review report from available benchmark data."""

import math


_METRIC_FIELDS = (
    "size_mb",
    "model_footprint_mb",
    "isolated_footprint_mb",
    "mean_latency_ms",
    "p95_latency_ms",
    "bleu4",
    "n_eval_samples",
    "device",
)


def _finite_number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def build_review_report(
    model_info,
    result_loader,
    system_info,
    backend,
    generated_at,
    platform_name,
    python_version,
):
    """Return a JSON-safe report without implying benchmark freshness."""
    variants = []
    baseline_size = None
    baseline_latency = None
    baseline_bleu = None
    loaded_results = {}

    for key, info in model_info.items():
        result = result_loader(key)
        if not isinstance(result, dict):
            result = {}
        loaded_results[key] = result
        if key == "baseline":
            baseline_size = _finite_number(result.get("size_mb"))
            baseline_latency = _finite_number(result.get("mean_latency_ms"))
            baseline_bleu = _finite_number(result.get("bleu4"))

    for key, info in model_info.items():
        result = loaded_results[key]
        metrics = {}
        for field in _METRIC_FIELDS:
            value = result.get(field)
            if value is None:
                continue
            if field == "device":
                metrics[field] = str(value)
                continue
            numeric_value = _finite_number(value)
            if numeric_value is not None:
                metrics[field] = numeric_value
        size = _finite_number(result.get("size_mb"))
        latency = _finite_number(result.get("mean_latency_ms"))
        bleu = _finite_number(result.get("bleu4"))
        footprint = _finite_number(result.get("isolated_footprint_mb"))
        if footprint is None:
            footprint = _finite_number(result.get("model_footprint_mb"))
        metrics["isolated_footprint_mb"] = footprint
        metrics["size_reduction_pct_vs_baseline"] = (
            round((1 - size / baseline_size) * 100, 2)
            if size is not None and baseline_size not in (None, 0)
            else None
        )
        metrics["latency_improvement_pct_vs_baseline"] = (
            round((1 - latency / baseline_latency) * 100, 2)
            if latency is not None and baseline_latency not in (None, 0)
            else None
        )
        metrics["bleu4_retention_pct_vs_baseline"] = (
            round(bleu / baseline_bleu * 100, 2)
            if bleu is not None and baseline_bleu not in (None, 0)
            else None
        )
        variants.append({
            "key": key,
            "name": info.get("display_name", key),
            "benchmark_available": any(
                _finite_number(result.get(field)) is not None
                for field in (
                    "size_mb",
                    "model_footprint_mb",
                    "isolated_footprint_mb",
                    "mean_latency_ms",
                    "bleu4",
                )
            ),
            "metrics": metrics,
        })

    available_ram_mb = _finite_number(
        system_info.get("available_ram_mb")
    )
    report_system = {
        "backend": backend,
        "platform": platform_name,
        "python_version": python_version,
        "cpu_cores": system_info.get("cpu_cores"),
        "available_ram_mb": (
            round(available_ram_mb, 2)
            if available_ram_mb is not None
            else None
        ),
    }

    available_count = sum(
        1 for variant in variants if variant["benchmark_available"]
    )
    return {
        "report_title": "CAMEO Evidence-Based Project Review",
        "generated_at_utc": generated_at,
        "benchmark_provenance": (
            "Values are read from the local results directory. The source "
            "benchmark files do not record a run timestamp; this report's "
            "generation time must not be interpreted as the benchmark date."
        ),
        "system_snapshot_scope": (
            "The system snapshot describes the server at report-generation "
            "time. It is not the hardware environment of historical benchmarks."
        ),
        "system_snapshot": report_system,
        "benchmark_summary": {
            "available_variant_count": available_count,
            "configured_variant_count": len(variants),
            "evaluation_sample_counts": sorted({
                int(count)
                for variant in variants
                for count in [
                    _finite_number(
                        variant["metrics"].get("n_eval_samples")
                    )
                ]
                if count is not None and count >= 0
            }),
        },
        "variants": variants,
        "review_notes": [
            "BLEU-4 is a dataset-dependent lexical metric, not a universal measure of caption correctness.",
            "Compression and latency comparisons are calculated only when the corresponding baseline values are available.",
            "The device simulator is not a physical Raspberry Pi measurement.",
            "The Raspberry Pi deployment uses llama.cpp with a GGUF model; PyTorch INT8 benchmark weights are a separate runtime and artifact.",
            "Verify saved benchmark results against a fresh run before presenting them as current measurements.",
        ],
    }


def render_review_markdown(report):
    """Render the report as a portable Markdown handout."""
    system = report["system_snapshot"]
    summary = report["benchmark_summary"]
    lines = [
        "# " + report["report_title"],
        "",
        "- Generated (UTC): " + str(report["generated_at_utc"]),
        "- Runtime backend: " + str(system["backend"]),
        "- Current server platform: " + str(system["platform"]),
        "- Python: " + str(system["python_version"]),
        "- Available benchmark profiles: "
        + str(summary["available_variant_count"])
        + " / "
        + str(summary["configured_variant_count"]),
        "",
        "> " + report["benchmark_provenance"],
        "",
        "> " + report["system_snapshot_scope"],
        "",
        "## Recorded model benchmark profiles",
        "",
        "| Variant | Samples | Size (MB) | Footprint (MB) | Mean latency (ms) | P95 (ms) | BLEU-4 | Size reduction vs baseline (%) | Latency improvement vs baseline (%) | BLEU-4 retention vs baseline (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for variant in report["variants"]:
        metrics = variant["metrics"]
        if not variant["benchmark_available"]:
            lines.append(
                "| " + variant["name"] + " | — | — | — | — | — | — | — | — | — |"
            )
            continue
        values = [
            metrics.get("n_eval_samples"),
            metrics.get("size_mb"),
            metrics.get("isolated_footprint_mb"),
            metrics.get("mean_latency_ms"),
            metrics.get("p95_latency_ms"),
            metrics.get("bleu4"),
            metrics.get("size_reduction_pct_vs_baseline"),
            metrics.get("latency_improvement_pct_vs_baseline"),
            metrics.get("bleu4_retention_pct_vs_baseline"),
        ]
        formatted = [
            "—" if value is None else str(value)
            for value in values
        ]
        lines.append(
            "| "
            + variant["name"].replace("|", "\\|")
            + " | "
            + " | ".join(formatted)
            + " |"
        )

    lines.extend(["", "## Interpretation and limitations", ""])
    lines.extend("- " + note for note in report["review_notes"])
    lines.extend([
        "",
        "## Reproduce the project",
        "",
        "Use `RUN_GUIDE.md` for Windows setup, verification, benchmarks, and the web application. "
        "The short path is:",
        "",
        "```powershell",
        "py -3 -m venv .venv",
        ".\\.venv\\Scripts\\Activate.ps1",
        "python -m pip install -r requirements.txt",
        "python -m pip install pytest",
        "python -m pytest tests -q",
        "python webapp/app.py",
        "```",
        "",
        "Then open http://127.0.0.1:5000 and use the Review Pack page to export the current local evidence.",
        "",
    ])
    return "\n".join(lines)
