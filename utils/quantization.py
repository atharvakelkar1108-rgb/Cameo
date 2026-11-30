"""Selective dynamic INT8 quantization for SmolVLM.

Quantizing *every* nn.Linear (vision encoder, connector and lm_head included)
with per-tensor int8 weights badly degrades small vision-language models: the
output collapses into numbers / one-word answers.  Only the text decoder's
Linear layers are quantized here; the vision tower, connector and lm_head stay
FP32.  The same helper is used by the web app and by scripts 02 / 08 so the
benchmarked model and the served model are identical.
"""

import torch

TEXT_DECODER_MARKERS = ("text_model", "language_model")
KEEP_FP32_MARKERS = ("vision", "connector", "lm_head", "embed")
# Never quantized in any scope: the output projection and embeddings.
ALWAYS_FP32_MARKERS = ("lm_head", "embed")

# "text":        text decoder only (best quality, ~675 MB for SmolVLM-256M)
# "text+vision": also the vision encoder + connector (smaller; lm_head stays FP32)
SCOPES = ("text", "text+vision")


def text_decoder_linear_names(model):
    """Names of Linear layers that belong to the text decoder."""
    names = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        lowered = name.lower()
        if any(marker in lowered for marker in KEEP_FP32_MARKERS):
            continue
        if any(marker in lowered for marker in TEXT_DECODER_MARKERS):
            names.append(name)
    return names


def vision_and_text_linear_names(model):
    """Every Linear except lm_head / embeddings."""
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and not any(m in name.lower() for m in ALWAYS_FP32_MARKERS)
    ]


def fallback_linear_names(model):
    """Every Linear except vision / connector / lm_head (naming-agnostic)."""
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and not any(m in name.lower() for m in KEEP_FP32_MARKERS)
    ]


def quantize_text_decoder(model, verbose=True, include_vision=False):
    """Return a copy of ``model`` in dynamic INT8.

    By default only the text decoder is quantized; ``include_vision=True``
    also quantizes the vision encoder and connector (lm_head stays FP32).
    """
    if include_vision:
        names = vision_and_text_linear_names(model)
        if not names:
            raise RuntimeError("No Linear layers found to quantize.")
        if verbose:
            print(
                f"Dynamic INT8: quantizing {len(names)} Linear layers "
                "(text decoder + vision encoder + connector; lm_head and "
                "embeddings stay FP32)."
            )
        return torch.quantization.quantize_dynamic(
            model, qconfig_spec=set(names), dtype=torch.qint8
        )
    names = text_decoder_linear_names(model)
    if not names:
        names = fallback_linear_names(model)
        if verbose:
            print(
                "WARNING: no 'text_model' / 'language_model' Linear layers "
                "found; quantizing all Linear layers except vision / "
                "connector / lm_head."
            )
    if not names:
        raise RuntimeError(
            "No Linear layers selected for INT8 quantization. First module "
            "names: " + ", ".join(n for n, _ in list(model.named_modules())[:30])
        )
    if verbose:
        print(
            f"Dynamic INT8: quantizing {len(names)} text-decoder Linear "
            "layers (vision encoder, connector and lm_head stay FP32)."
        )
    return torch.quantization.quantize_dynamic(
        model,
        qconfig_spec=set(names),
        dtype=torch.qint8,
    )


def quantize_model(model, scope="text", verbose=True):
    """Quantize ``model`` using one of SCOPES."""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    return quantize_text_decoder(
        model, verbose=verbose, include_vision=(scope == "text+vision")
    )
