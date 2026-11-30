"""Layer-selection logic for INT8 quantization.

Part 1 uses fake layers (runs anywhere torch or a stub is importable).
Part 2 uses a REAL toy PyTorch model and real quantize_dynamic; it is skipped
when PyTorch is not installed and runs on your machine.
"""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import utils.quantization as quant
except Exception:          # torch not importable in this environment
    quant = None

try:
    import torch
    REAL_TORCH = isinstance(torch.nn.Linear, type) and hasattr(torch, "qint8")
except Exception:
    torch = None
    REAL_TORCH = False


class FakeLinear:
    pass


class FakeModel:
    """Mimics the module naming of SmolVLM (Idefics3)."""

    def __init__(self):
        self.layers = {
            "model.vision_model.encoder.layers.0.mlp.fc1": FakeLinear(),
            "model.vision_model.encoder.layers.0.self_attn.q_proj": FakeLinear(),
            "model.connector.modality_projection.proj": FakeLinear(),
            "model.text_model.layers.0.self_attn.q_proj": FakeLinear(),
            "model.text_model.layers.0.mlp.gate_proj": FakeLinear(),
            "model.text_model.embed_tokens": object(),       # Embedding, not Linear
            "lm_head": FakeLinear(),
        }

    def named_modules(self):
        return list(self.layers.items())


@unittest.skipIf(quant is None, "utils.quantization needs torch")
class SelectionLogicTests(unittest.TestCase):
    def setUp(self):
        fake_torch = types.SimpleNamespace(
            nn=types.SimpleNamespace(Linear=FakeLinear)
        )
        patcher = patch.object(quant, "torch", fake_torch)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model = FakeModel()

    def test_text_scope_selects_only_text_decoder_linears(self):
        self.assertEqual(
            quant.text_decoder_linear_names(self.model),
            ["model.text_model.layers.0.self_attn.q_proj",
             "model.text_model.layers.0.mlp.gate_proj"],
        )

    def test_text_plus_vision_scope_adds_vision_and_connector_not_lm_head(self):
        names = quant.vision_and_text_linear_names(self.model)
        self.assertIn("model.vision_model.encoder.layers.0.mlp.fc1", names)
        self.assertIn("model.connector.modality_projection.proj", names)
        self.assertIn("model.text_model.layers.0.mlp.gate_proj", names)
        self.assertNotIn("lm_head", names)
        self.assertEqual(len(names), 5)

    def test_unknown_scope_is_rejected(self):
        with self.assertRaises(ValueError):
            quant.quantize_model(self.model, scope="everything")

    def test_scopes_constant(self):
        self.assertEqual(quant.SCOPES, ("text", "text+vision"))


@unittest.skipUnless(REAL_TORCH, "needs real PyTorch")
class RealQuantizationTests(unittest.TestCase):
    def build(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_model = torch.nn.Sequential(
                    torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
                self.connector = torch.nn.Linear(8, 8)
                self.text_model = torch.nn.Sequential(
                    torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
                self.lm_head = torch.nn.Linear(8, 16)
        return Toy().eval()

    @staticmethod
    def is_int8(module):
        return "quantized" in type(module).__module__

    def test_text_scope_quantizes_only_the_text_decoder(self):
        quantized = quant.quantize_model(self.build(), "text", verbose=False)
        self.assertTrue(all(self.is_int8(m) for m in quantized.text_model))
        self.assertFalse(any(self.is_int8(m) for m in quantized.vision_model))
        self.assertFalse(self.is_int8(quantized.connector))
        self.assertFalse(self.is_int8(quantized.lm_head))

    def test_text_plus_vision_scope_leaves_lm_head_in_fp32(self):
        quantized = quant.quantize_model(self.build(), "text+vision", verbose=False)
        self.assertTrue(all(self.is_int8(m) for m in quantized.text_model))
        self.assertTrue(all(self.is_int8(m) for m in quantized.vision_model))
        self.assertTrue(self.is_int8(quantized.connector))
        self.assertFalse(self.is_int8(quantized.lm_head))

    def test_quantized_layers_still_run(self):
        quantized = quant.quantize_model(self.build(), "text", verbose=False)
        out = quantized.text_model(torch.randn(2, 8))
        self.assertEqual(tuple(out.shape), (2, 8))


if __name__ == "__main__":
    unittest.main()
