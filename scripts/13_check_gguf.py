"""Check a GGUF model served by llama-server: caption quality, speed, memory.

Use it to compare quantizations (Q8_0 vs Q4 vs Q2_K ...) on the SAME images with
the app's own prompt and caption cleanup, before choosing one for the Pi.

1. Start llama-server with the GGUF you want to test (see PI_SETUP.md), e.g.
       llama-server -m <model>.gguf --mmproj <mmproj>.gguf --port 8080
2. Run (project root, venv active):
       python scripts/13_check_gguf.py --name q8_0 --n-samples 20
       python scripts/13_check_gguf.py --name q4 --images path\\to\\photos
   --n-samples uses the Flickr30k evaluation subset (needs `datasets`) and also
   reports BLEU-4; --images uses your own photos (no BLEU, just captions).
   Run it once per quantization (restart llama-server with the other model).

It reports the invalid-caption rate (how often the app would reject the
caption), latency, and the server process's peak memory (RSS). Results are saved
to results/gguf_<name>.json (not read by the model selector).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import psutil
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.benchmark_protocol import (  # noqa: E402
    PeakRSSSampler, caption_bleu, latency_stats,
)
from utils.captioning import CAPTION_PROMPT, clean_caption, is_caption  # noqa: E402
from utils.llamacpp_backend import LlamaCppClient, LlamaCppError  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_server_pid():
    for process in psutil.process_iter(["name", "pid"]):
        name = (process.info["name"] or "").lower()
        if name.startswith("llama-server"):
            return process.info["pid"]
    return None


def load_samples(args):
    if args.images:
        folder = Path(args.images)
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            sys.exit(f"No images found in {folder}")
        paths = paths[: args.n_samples]
        return [{"image": Image.open(p).convert("RGB"), "caption": None, "name": p.name}
                for p in paths]
    from utils.data import get_caption_subset   # needs the `datasets` package

    return [{**s, "name": f"sample_{i}"}
            for i, s in enumerate(get_caption_subset(n_samples=args.n_samples)[: args.n_samples])]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="label for this model, e.g. q8_0")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--images", help="folder of your own photos (instead of Flickr30k)")
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--ready-timeout", type=float, default=60)
    parser.add_argument("--server-pid", type=int, help="llama-server PID (auto-detected)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    client = LlamaCppClient(args.url)
    try:
        client.wait_until_ready(timeout=args.ready_timeout)
    except LlamaCppError as error:
        sys.exit(f"{error}\nStart llama-server first (see the docstring of this script).")

    samples = load_samples(args)
    pid = args.server_pid or find_server_pid()
    sampler = PeakRSSSampler(pid=pid).start() if pid else None
    if pid is None:
        print("(llama-server process not found - memory will not be reported; "
              "pass --server-pid)")

    for _ in range(args.warmup):
        client.generate_text(samples[0]["image"], CAPTION_PROMPT, args.max_new_tokens)

    latencies, raws, cleaned, references = [], [], [], []
    for i, sample in enumerate(samples):
        started = time.perf_counter()
        raw = client.generate_text(sample["image"], CAPTION_PROMPT, args.max_new_tokens)
        latencies.append((time.perf_counter() - started) * 1000)
        raws.append(raw)
        cleaned.append(clean_caption(raw))
        references.append(sample["caption"])
        print(f"  {i + 1:3d}/{len(samples)}  {latencies[-1]:7.0f} ms  {cleaned[-1]!r}")

    peak_mb = sampler.stop() if sampler else None
    invalid = sum(not is_caption(c) for c in cleaned)
    result = {
        "name": args.name,
        "backend": "llama.cpp",
        "n_samples": len(samples),
        **latency_stats(latencies),
        "invalid_caption_rate": round(invalid / len(cleaned), 4),
        "server_peak_rss_mb": round(peak_mb, 1) if peak_mb is not None else None,
        "source": "own images" if args.images else "flickr30k subset",
        "protocol": {"prompt": CAPTION_PROMPT, "max_new_tokens": args.max_new_tokens,
                     "decoding": "greedy (temperature 0)"},
        "sample_captions": [{"raw": raws[i], "clean": cleaned[i]}
                            for i in range(min(5, len(raws)))],
    }
    if all(ref is not None for ref in references):
        result.update(caption_bleu(cleaned, references))
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"gguf_{args.name}.json"
    out.write_text(json.dumps(result, indent=2))

    print("\n" + "=" * 70)
    print(f"{args.name}: mean {result['mean_latency_ms']:.0f} ms, "
          f"p95 {result['p95_latency_ms']:.0f} ms, "
          f"invalid captions {100 * result['invalid_caption_rate']:.1f}%"
          + (f", BLEU-4 {result['bleu4']}" if "bleu4" in result else "")
          + (f", server peak RSS {result['server_peak_rss_mb']} MB"
             if result["server_peak_rss_mb"] else ""))
    print(f"Saved {out}")
    return result


if __name__ == "__main__":
    main()
