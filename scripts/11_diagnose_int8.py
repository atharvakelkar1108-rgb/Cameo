"""Diagnose INT8 caption failures on a single image.

Runs the SAME image and prompts through three variants and prints the RAW
model output (before the app's caption validation), so you can see whether
INT8 produces numbers / garbage / terse-but-valid sentences:

    FP32                                reference
    INT8 all Linear   (old)             what the project did before
    INT8 text decoder only (new)        quantize_model(model, "text")
    INT8 text + vision, lm_head FP32    quantize_model(model, "text+vision")

Usage (from the project root, venv active):
    python scripts/11_diagnose_int8.py [path/to/image.jpg]

Without an image path a synthetic test image is used - a real photo gives
far more meaningful output.
"""

import gc
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForMultimodalLM, AutoProcessor

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.quantization import quantize_model  # noqa: E402

MODEL_NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"
PROMPTS = {
    "benchmark prompt": "Describe this image in one sentence.",
    "app prompt": (
        "Describe the main subject in one complete, concise sentence "
        "of at most 18 words. Return only that sentence."
    ),
}


def synthetic_image():
    image = Image.new("RGB", (640, 480), (200, 190, 170))
    draw = ImageDraw.Draw(image)
    draw.rectangle([60, 300, 580, 460], fill=(120, 80, 50))      # table
    draw.ellipse([260, 180, 380, 300], fill=(200, 30, 30))       # red ball
    draw.rectangle([450, 120, 520, 300], fill=(30, 60, 160))     # blue box
    return image


def generate(model, processor, image, prompt, max_new_tokens=48):
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": prompt}],
    }]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def main():
    image = (
        Image.open(sys.argv[1]).convert("RGB")
        if len(sys.argv) > 1
        else synthetic_image()
    )
    image.thumbnail((512, 512))

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, do_image_splitting=False
    )
    fp32 = AutoModelForMultimodalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float32, _attn_implementation="eager"
    ).eval()

    print("First module names (check 'text_model' naming):")
    for name, _ in list(fp32.named_modules())[:12]:
        print("   ", name)

    variants = {
        "FP32": lambda: fp32,
        "INT8 all Linear (old)": lambda: torch.quantization.quantize_dynamic(
            fp32, {torch.nn.Linear}, dtype=torch.qint8
        ),
        "INT8 text decoder only (new)": lambda: quantize_model(fp32, "text"),
        "INT8 text + vision, lm_head FP32 (smaller)": lambda: quantize_model(
            fp32, "text+vision"
        ),
    }

    for label, build in variants.items():
        print("\n" + "=" * 70)
        print(label)
        print("=" * 70)
        model = build()
        model.eval()
        for prompt_label, prompt in PROMPTS.items():
            started = time.perf_counter()
            raw = generate(model, processor, image, prompt)
            elapsed = time.perf_counter() - started
            print(f"[{prompt_label}] {elapsed:5.1f}s  raw={raw!r}")
        if model is not fp32:
            del model
            gc.collect()

    print(
        "\nReading the result:\n"
        "  * old garbage, text-only fine, text+vision fine -> lm_head was the culprit;\n"
        "    use the smaller text+vision INT8 (set --int8-scope text+vision).\n"
        "  * old garbage, text-only fine, text+vision garbage -> the vision encoder\n"
        "    cannot be quantized; keep the default text-only INT8.\n"
        "  * every INT8 variant gives sensible but short sentences -> the old caption\n"
        "    validator was the problem; the smallest INT8 that looks fine is the one to use."
    )


if __name__ == "__main__":
    main()
