import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.benchmark_protocol import (  # noqa: E402
    PeakRSSSampler, caption_bleu, latency_stats, normalize_tokens, rss_mb,
)


class BenchmarkProtocolTests(unittest.TestCase):
    def test_tokens_ignore_punctuation_and_case(self):
        self.assertEqual(normalize_tokens("A dog, running!"),
                         ["a", "dog", "running"])
        self.assertEqual(normalize_tokens(None), [])

    def test_bleu_is_not_hurt_by_punctuation(self):
        refs = [["A man rides a bike down the street."]]
        with_punct = caption_bleu(["A man rides a bike down the street."], refs)
        without = caption_bleu(["a man rides a bike down the street"], refs)
        self.assertEqual(with_punct, without)
        self.assertGreater(with_punct["bleu4"], 0.9)

    def test_old_whitespace_split_would_have_penalised_punctuation(self):
        # Documents the bug being fixed: tokens glued to punctuation never match.
        self.assertNotEqual("street.".lower().split(), "street".split())

    def test_bleu_distinguishes_good_from_bad(self):
        refs = [["A man rides a bike down the street."]] * 2
        good = caption_bleu(["A man rides a bike down the street."] * 2, refs)
        bad = caption_bleu(["The model could not caption this frame."] * 2, refs)
        self.assertGreater(good["bleu4"], bad["bleu4"])
        self.assertGreater(good["bleu4_corpus"], bad["bleu4_corpus"])

    def test_bleu_handles_empty_prediction(self):
        result = caption_bleu([""], [["a dog runs in the park"]])
        self.assertEqual(result["bleu4"], 0.0)

    def test_latency_stats(self):
        stats = latency_stats([100, 200, 300, 400, 1000])
        self.assertEqual(stats["mean_latency_ms"], 400.0)
        self.assertEqual(stats["median_latency_ms"], 300.0)
        self.assertEqual(stats["p95_latency_ms"], 1000.0)
        self.assertEqual(latency_stats([])["mean_latency_ms"], 0.0)

    def test_peak_sampler_is_a_high_water_mark(self):
        sampler = PeakRSSSampler(interval=0.005).start()
        block = bytearray(60 * 1024 * 1024)          # allocate ~60 MB
        block[::4096] = b"x" * len(block[::4096])     # touch pages
        import time
        time.sleep(0.05)
        del block
        peak = sampler.stop()
        self.assertGreaterEqual(peak, rss_mb() - 1)   # never below current RSS


if __name__ == "__main__":
    unittest.main()
