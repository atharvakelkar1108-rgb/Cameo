"""Benchmark helpers that do not need torch (so they can be unit-tested).

Fixes three problems of the original evaluation:
  * BLEU tokenised with ``.lower().split()``, so punctuation stuck to words
    ("room." never matched "room") and every score was depressed;
  * memory was read from a process that had already loaded other models,
    and RSS does not shrink after they are freed;
  * latency/memory were reported from different protocols than the app uses.
"""

import re
import threading
import time

import psutil


def normalize_tokens(text):
    """Lower-case word tokens with punctuation removed."""
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def caption_bleu(predictions, references_list):
    """Mean sentence BLEU-4 and corpus BLEU-4 over normalised tokens.

    ``references_list`` holds, for every prediction, a list of reference
    strings.
    """
    from nltk.translate.bleu_score import (
        SmoothingFunction,
        corpus_bleu,
        sentence_bleu,
    )

    smooth = SmoothingFunction().method4
    hypotheses = [normalize_tokens(p) for p in predictions]
    references = [
        [normalize_tokens(ref) for ref in refs] for refs in references_list
    ]
    if not hypotheses:
        return {"bleu4": 0.0, "bleu4_corpus": 0.0}
    sentence_scores = [
        sentence_bleu(refs, hyp, smoothing_function=smooth) if hyp else 0.0
        for hyp, refs in zip(hypotheses, references)
    ]
    try:
        corpus = corpus_bleu(references, hypotheses, smoothing_function=smooth)
    except ZeroDivisionError:
        corpus = 0.0
    return {
        "bleu4": round(sum(sentence_scores) / len(sentence_scores), 4),
        "bleu4_corpus": round(corpus, 4),
    }


def latency_stats(values_ms):
    """Mean / median / p95 of per-sample latencies in milliseconds."""
    if not values_ms:
        return {"mean_latency_ms": 0.0, "median_latency_ms": 0.0,
                "p95_latency_ms": 0.0}
    ordered = sorted(values_ms)
    p95_index = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1) + 0.5))
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "mean_latency_ms": round(sum(ordered) / len(ordered), 3),
        "median_latency_ms": round(median, 3),
        "p95_latency_ms": round(ordered[p95_index], 3),
    }


def rss_mb(process=None):
    process = process or psutil.Process()
    return process.memory_info().rss / (1024 * 1024)


class PeakRSSSampler:
    """Background sampler of this process's RSS (a true high-water mark)."""

    def __init__(self, interval=0.02, pid=None):
        self.interval = interval
        self.peak_mb = 0.0
        self._process = psutil.Process(pid) if pid else psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, rss_mb(self._process))
            time.sleep(self.interval)

    def start(self):
        self.peak_mb = rss_mb(self._process)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.peak_mb = max(self.peak_mb, rss_mb(self._process))
        return self.peak_mb
