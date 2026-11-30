import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import webapp.app as web  # noqa: E402
from utils.model_selector import MODEL_VARIANTS  # noqa: E402


class FamilyRoutingTests(unittest.TestCase):
    def setUp(self):
        web.MODEL_CACHE.clear()
        web.PROCESSOR_CACHE.clear()

    tearDown = setUp

    def test_family_of(self):
        for key in ("baseline", "quantized", "pruned", "optimized", "gguf"):
            self.assertEqual(web.family_of(key), "smolvlm", key)
        for key in ("smolvlm2_baseline", "smolvlm2_quantized"):
            self.assertEqual(web.family_of(key), "smolvlm2", key)

    def test_processor_cache_keys(self):
        self.assertEqual(web.processor_cache_key("smolvlm"), "processor")
        self.assertEqual(web.processor_cache_key("smolvlm2"), "processor:smolvlm2")

    def test_every_selector_variant_the_app_can_load_is_registered(self):
        # The selector may return any key whose result JSON exists; the app
        # must know it or the request fails with a 500.
        loadable_backends = {"pytorch"}
        for key, spec in MODEL_VARIANTS.items():
            if spec.get("backend") in loadable_backends:
                self.assertIn(key, web.MODEL_INFO, key)

    def test_smolvlm2_models_use_their_own_checkpoint(self):
        self.assertIn("SmolVLM2", web.MODEL_FAMILIES["smolvlm2"])
        self.assertNotEqual(web.MODEL_FAMILIES["smolvlm"],
                            web.MODEL_FAMILIES["smolvlm2"])

    def test_smolvlm2_baseline_loads_with_its_family_and_is_cached(self):
        fp32 = MagicMock(name="fp32")
        with patch.object(web, "load_pretrained_fp32_model",
                          return_value=fp32) as loader:
            first = web.load_model("smolvlm2_baseline")
            second = web.load_model("smolvlm2_baseline")
        self.assertIs(first, fp32)
        self.assertIs(second, fp32)
        loader.assert_called_once_with("smolvlm2")

    def test_smolvlm2_int8_fallback_builds_from_smolvlm2_weights(self):
        fp32, int8 = MagicMock(name="fp32"), MagicMock(name="int8")
        with patch.object(web, "RESULTS_DIR", Path("/nonexistent-dir")), \
             patch.object(web, "load_pretrained_fp32_model",
                          return_value=fp32) as loader, \
             patch.object(web, "apply_dynamic_int8", return_value=int8) as quant:
            model = web.load_model("smolvlm2_quantized")
        self.assertIs(model, int8)
        loader.assert_called_once_with("smolvlm2")
        quant.assert_called_once_with(fp32)

    def test_acquire_model_uses_family_processor(self):
        model, proc = MagicMock(), object()
        with patch.object(web, "load_model", return_value=model), \
             patch.object(web, "load_processor", return_value=proc) as loader, \
             patch.object(web, "warmup_inference"):
            web.acquire_model("smolvlm2_baseline")
            web.acquire_model("quantized")
        self.assertEqual(loader.call_args_list[0].args, ("smolvlm2",))
        self.assertEqual(loader.call_args_list[1].args, ())   # default family


if __name__ == "__main__":
    unittest.main()
