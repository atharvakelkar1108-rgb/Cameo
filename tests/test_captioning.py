import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.captioning import (  # noqa: E402
    CAPTION_PROMPT, CAPTION_RETRY_PROMPT, FALLBACK_CAPTION,
    clean_caption, is_caption,
)
from utils.video_pipeline import FALLBACK_CAPTION_MARKER  # noqa: E402


class CaptioningTests(unittest.TestCase):
    def test_terse_but_valid_captions_are_accepted(self):
        for text in ("A white wall.", "Empty room.", "Two dogs run.",
                     "A man is sitting at a desk."):
            self.assertTrue(is_caption(text), text)

    def test_garbage_is_rejected(self):
        for text in ("", "3", "12.", "...", "Answer: 2", "answer is 4",
                     "Dog."):
            self.assertFalse(is_caption(text), text)

    def test_clean_caption_strips_labels_and_quotes(self):
        self.assertEqual(clean_caption("Answer: a red ball"), "a red ball.")
        self.assertEqual(clean_caption('  "A cat sits."  '), "A cat sits.")

    def test_clean_caption_keeps_first_sentence(self):
        self.assertEqual(
            clean_caption("A dog runs. It is happy. Really."), "A dog runs."
        )

    def test_fallback_marker_matches_pipeline(self):
        # The pipeline stops learning from the fallback by this marker; the
        # two must never drift apart.
        self.assertIn(FALLBACK_CAPTION_MARKER, FALLBACK_CAPTION.lower())

    def test_prompts_are_distinct_and_nonempty(self):
        self.assertNotEqual(CAPTION_PROMPT, CAPTION_RETRY_PROMPT)
        self.assertIn("18 words", CAPTION_PROMPT)


if __name__ == "__main__":
    unittest.main()
