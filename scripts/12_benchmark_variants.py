"""Unified, isolated benchmark of the models the app can serve.

Replaces the memory / latency / BLEU numbers produced by scripts 01 and 02
(which are inconsistent with each other and with the app). What changes:

  * every variant is measured in its OWN fresh process, so memory numbers are
    not contaminated by other models loaded earlier. This writes
    ``isolated_footprint_mb``, the field the resource-aware selector prefers
    (it was read in five places but never produced by any script);
  * the prompt, image processing and caption cleanup are the app's own
    (utils/captioning.py), with image splitting OFF like the app;
  * BLEU is computed on normalised tokens (punctuation removed);
  * latency is the mean/median/p95 over every evaluation image;
  * ``invalid_caption_rate`` records how often the app's validator would have
    rejected the caption, which directly exposes INT8 collapse.

Usage (from the project root, venv active):
    python scripts/12_benchmark_variants.py --n-samples 5          # quick check
    python scripts/12_benchmark_variants.py                         # full run
    python scripts/12_benchmark_variants.py --variants baseline quantized

Results go to results/<name>.json, using the file names the selector reads.
"""

import argparse
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

FAMILY_MODELS = {
    "smolvlm": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "smolvlm2": "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
}

VARIANTS = {
    "baseline": {
        "family": "smolvlm", "quantized": False, "weights": None,
        "result": "baseline", "label": "baseline_smolvlm256m_fp32",
    },
    "quantized": {
        "family": "smolvlm", "quantized": True,
        "weights": "quantized_model.pt", "result": "quantized_dynamic",
        "label": "quantized_smolvlm256m_dynamic_int8",
    },
    "smolvlm2_baseline": {
        "family": "smolvlm2", "quantized": False, "weights": None,
        "result": "smolvlm2_baseline", "label": "baseline_smolvlm2_256m_fp32",
    },
    "smolvlm2_quantized": {
        "family": "smolvlm2", "quantized": True,
        "weights": "smolvlm2_quantized_model.pt",
        "result": "smolvlm2_quantized",
        "label": "quantized_smolvlm2_256m_dynamic_int8",
    },
}


REQUIRED_MODULES = {
    "torch": "torch", "transformers": "transformers", "PIL": "pillow",
    "datasets": "datasets", "nltk": "nltk", "psutil": "psutil",
}
def scheme_for(scope):
    """Marker stored next to saved INT8 weights; changes when the recipe changes."""
    return f"int8-{scope}-v2"


def preflight():
    """Fail fast, before any slow work, if a dependency is missing."""
    import importlib.util

    missing = [
        package for module, package in REQUIRED_MODULES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        sys.exit(
            "Missing Python packages: " + ", ".join(missing) + "\n"
            "Install them with:\n"
            "    python -m pip install -r requirements.txt\n"
            "(or: python -m pip install " + " ".join(missing) + ")"
        )


def weights_current(spec, scope="text"):
    """True if the saved INT8 weights were built by the current scheme."""
    import json

    weights = PROJECT_ROOT / "results" / spec["weights"]
    meta = weights.with_name(weights.name + ".meta.json")
    if not (weights.exists() and meta.exists()):
        return False
    try:
        return json.loads(meta.read_text()).get("scheme") == scheme_for(scope)
    except ValueError:
        return False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS),
                        default=list(VARIANTS))
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--threads", type=int,
                        default=max(1, min(8, os.cpu_count() or 4)))
    parser.add_argument("--image-splitting", action="store_true",
                        help="enable SmolVLM image splitting (the app disables it)")
    parser.add_argument("--int8-scope", choices=["text", "text+vision"], default="text",
                        help="layers covered by INT8: text decoder only (default, best quality)\n"
                             "or text+vision (smaller)")
    parser.add_argument("--rebuild", action="store_true",
                        help="re-quantize even if current INT8 weights exist")
    parser.add_argument("--prepare", choices=list(VARIANTS), help=argparse.SUPPRESS)
    parser.add_argument("--measure", choices=list(VARIANTS), help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def passthrough(args):
    flags = ["--n-samples", str(args.n_samples), "--warmup", str(args.warmup),
             "--max-new-tokens", str(args.max_new_tokens),
             "--resolution", str(args.resolution), "--threads", str(args.threads),
             "--int8-scope", args.int8_scope]
    if args.image_splitting:
        flags.append("--image-splitting")
    return flags


# ------------------------------------------------------------- orchestrator
def orchestrate(args):
    script = str(Path(__file__).resolve())
    failed = []
    for variant in args.variants:
        print("\n" + "=" * 70 + f"\nVariant: {variant}\n" + "=" * 70)
        steps = []
        spec = VARIANTS[variant]
        if spec["quantized"]:
            if args.rebuild or not weights_current(spec, args.int8_scope):
                steps.append(["--prepare", variant])
            else:
                print(f"Reusing current INT8 weights ({spec['weights']}); "
                      "use --rebuild to re-quantize.")
        steps.append(["--measure", variant])
        for step in steps:
            code = subprocess.run(
                [sys.executable, script, *step, *passthrough(args)]
            ).returncode
            if code != 0:
                print(f"!! {step[0]} failed for {variant} (exit {code}); continuing")
                failed.append(variant)
                break
    summarize(args.variants)
    if failed:
        print("\nFAILED variants (their rows above are NOT new measurements): "
              + ", ".join(failed))
        sys.exit(1)


def summarize(variants):
    import json

    results_dir = PROJECT_ROOT / "results"
    print("\n" + "=" * 100)
    print(f"{'variant':20s} {'size MB':>9s} {'footprint MB':>13s} "
          f"{'mean ms':>9s} {'p95 ms':>9s} {'BLEU-4':>8s} {'invalid%':>9s}")
    print("-" * 100)
    for variant in variants:
        path = results_dir / (VARIANTS[variant]["result"] + ".json")
        if not path.exists():
            print(f"{variant:20s}  (no result)")
            continue
        r = json.loads(path.read_text())
        if r.get("protocol_version") != 2 or "isolated_footprint_mb" not in r:
            print(f"{variant:20s}  (stale result from the OLD benchmark - "
                  "the new measurement did not complete)")
            continue
        print(f"{variant:20s} {r['size_mb']:9.1f} {r['isolated_footprint_mb']:13.1f} "
              f"{r['mean_latency_ms']:9.0f} {r['p95_latency_ms']:9.0f} "
              f"{r['bleu4']:8.4f} {100 * r['invalid_caption_rate']:8.1f}%")
    print("=" * 100)
    print("Next: python scripts/06_benchmark.py  (comparison table + charts)")


# ------------------------------------------------------------------ prepare
def prepare(variant, args):
    import torch
    from transformers import AutoModelForMultimodalLM

    from utils.metrics import RESULTS_DIR
    from utils.quantization import quantize_model

    spec = VARIANTS[variant]
    torch.set_num_threads(args.threads)
    print(f"Loading {FAMILY_MODELS[spec['family']]} (FP32) ...")
    model = AutoModelForMultimodalLM.from_pretrained(
        FAMILY_MODELS[spec["family"]], dtype=torch.float32,
        _attn_implementation="eager",
    ).eval()
    quantized = quantize_model(model, args.int8_scope)
    del model
    gc.collect()
    path = RESULTS_DIR / spec["weights"]
    torch.save(quantized, path)
    import json

    path.with_name(path.name + ".meta.json").write_text(
        json.dumps({"scheme": scheme_for(args.int8_scope), "int8_scope": args.int8_scope,
                    "source": FAMILY_MODELS[spec["family"]]})
    )
    print(f"Saved {path} ({path.stat().st_size / 1024 / 1024:.0f} MB)")


# ------------------------------------------------------------------ measure
def measure(variant, args):
    import psutil
    import torch
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    from utils.benchmark_protocol import (
        PeakRSSSampler, caption_bleu, latency_stats, rss_mb,
    )
    from utils.captioning import CAPTION_PROMPT, clean_caption, is_caption
    from utils.data import get_caption_subset
    from utils.metrics import (
        RESULTS_DIR, count_parameters, model_size_mb, save_result,
    )

    spec = VARIANTS[variant]
    model_name = FAMILY_MODELS[spec["family"]]
    torch.set_num_threads(args.threads)
    process = psutil.Process()

    rss_imports = rss_mb(process)
    dataset = get_caption_subset(n_samples=args.n_samples)[: args.n_samples]
    gc.collect()
    rss_dataset = rss_mb(process)
    dataset_mb = max(0.0, rss_dataset - rss_imports)   # decoded eval images

    sampler = PeakRSSSampler().start()
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        model_name, do_image_splitting=args.image_splitting
    )
    if spec["quantized"]:
        weights = RESULTS_DIR / spec["weights"]
        if not weights.exists():
            sys.exit(f"{weights} not found - the --prepare step must run first.")
        model = torch.load(weights, map_location="cpu", weights_only=False)
    else:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_name, dtype=torch.float32, _attn_implementation="eager"
        )
    model.eval()
    load_seconds = time.perf_counter() - started
    rss_after_load = rss_mb(process)

    def generate(image):
        image = image.convert("RGB").copy()
        image.thumbnail((args.resolution, args.resolution),
                        Image.Resampling.LANCZOS)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": CAPTION_PROMPT}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=text, images=[image], return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                use_cache=True, eos_token_id=processor.tokenizer.eos_token_id,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        new_tokens = ids[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    for _ in range(args.warmup):
        generate(dataset[0]["image"])

    latencies, raws, predictions, references = [], [], [], []
    for i, sample in enumerate(dataset):
        t0 = time.perf_counter()
        raw = generate(sample["image"])
        latencies.append((time.perf_counter() - t0) * 1000)
        raws.append(raw)
        predictions.append(clean_caption(raw))
        references.append(sample["caption"])
        if (i + 1) % 10 == 0 or i + 1 == len(dataset):
            print(f"  {i + 1}/{len(dataset)}  last: {predictions[-1]!r}")

    steady_rss = rss_mb(process)
    peak_rss = sampler.stop()
    footprint = max(0.0, peak_rss - dataset_mb)

    invalid = sum(not is_caption(p) for p in predictions)
    words = [len(p.split()) for p in predictions]
    result = {
        "model": spec["label"],
        "size_mb": model_size_mb(model),
        **count_parameters(model),
        "isolated_footprint_mb": round(footprint, 1),
        "model_footprint_mb": round(footprint, 1),   # legacy key, same value
        "rss_runtime_baseline_mb": round(rss_imports, 1),
        "rss_after_load_mb": round(rss_after_load - dataset_mb, 1),
        "rss_steady_mb": round(steady_rss - dataset_mb, 1),
        "load_seconds": round(load_seconds, 2),
        **latency_stats(latencies),
        **caption_bleu(predictions, references),
        "invalid_caption_rate": round(invalid / len(predictions), 4),
        "mean_caption_words": round(sum(words) / len(words), 2),
        "n_eval_samples": len(dataset),
        "device": "cpu",
        "protocol_version": 2,
        "protocol": {
            "prompt": CAPTION_PROMPT, "max_new_tokens": args.max_new_tokens,
            "resolution": args.resolution,
            "image_splitting": args.image_splitting,
            "int8_scope": args.int8_scope if spec["quantized"] else None,
            "torch_threads": args.threads, "decoding": "greedy",
            "memory": "peak RSS of a fresh process (eval images excluded)",
        },
        "sample_captions": [
            {"raw": raws[i], "clean": predictions[i]} for i in range(min(5, len(raws)))
        ],
    }
    save_result(spec["result"], result)
    print(f"\n{variant}: footprint {result['isolated_footprint_mb']} MB, "
          f"mean {result['mean_latency_ms']:.0f} ms, BLEU-4 {result['bleu4']}, "
          f"invalid {100 * result['invalid_caption_rate']:.1f}%")


def main(argv=None):
    args = parse_args(argv)
    preflight()
    if args.prepare:
        prepare(args.prepare, args)
    elif args.measure:
        measure(args.measure, args)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
