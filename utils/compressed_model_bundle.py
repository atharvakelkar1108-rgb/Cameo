"""Portable safetensors bundle support for dynamic-INT8 Transformers models."""

import importlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


MANIFEST_NAME = "cameo_compression.json"
WEIGHTS_NAME = "cameo_weights.safetensors"
BUNDLE_VERSION = 1


def _under_module(name, module_name):
    return name == module_name or name.startswith(module_name + ".")


def export_quantized_state(model, module_names, expected_missing_keys, output_path):
    """Write tensor-only state and portable INT8 weights; never pickle a model."""
    module_names = sorted(set(module_names))
    modules = dict(model.named_modules())
    quantized_layers = []
    tensors = {}
    custom_keys = set()

    for name in module_names:
        module = modules.get(name)
        if module is None or not callable(getattr(module, "weight", None)):
            raise ValueError(f"Quantized module is missing or invalid: {name}")

        weight = module.weight()
        if not isinstance(weight, torch.Tensor) or not weight.is_quantized:
            raise ValueError(f"Module did not produce quantized weights: {name}")
        if weight.dtype != torch.qint8 or weight.qscheme() != torch.per_tensor_affine:
            raise ValueError(
                f"Only per-tensor affine INT8 is exportable; got {weight.dtype} "
                f"with {weight.qscheme()} for {name}."
            )

        index = len(quantized_layers)
        prefix = f"cameo_quantized_{index:05d}"
        layer = {
            "name": name,
            "weight_key": prefix + "_weight",
            "scale_key": prefix + "_scale",
            "zero_point_key": prefix + "_zero_point",
            "bias_key": prefix + "_bias",
            "has_bias": module.bias() is not None,
            "shape": list(weight.shape),
        }
        tensors[layer["weight_key"]] = weight.int_repr().detach().cpu().contiguous().clone()
        tensors[layer["scale_key"]] = torch.tensor(
            weight.q_scale(), dtype=torch.float32
        )
        tensors[layer["zero_point_key"]] = torch.tensor(
            weight.q_zero_point(), dtype=torch.int64
        )
        if layer["has_bias"]:
            tensors[layer["bias_key"]] = (
                module.bias().detach().cpu().contiguous().clone()
            )
        for key_name in ("weight_key", "scale_key", "zero_point_key"):
            custom_keys.add(layer[key_name])
        if layer["has_bias"]:
            custom_keys.add(layer["bias_key"])
        quantized_layers.append(layer)

    for key, value in model.state_dict().items():
        if any(_under_module(key, name) for name in module_names):
            continue
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Unsupported non-tensor model state outside quantized layers: {key}"
            )
        tensors[key] = value.detach().cpu().contiguous().clone()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_path))
    return {
        "quantized_layers": quantized_layers,
        "expected_missing_keys": sorted(expected_missing_keys),
        "custom_tensor_keys": sorted(custom_keys),
        "weights_file": WEIGHTS_NAME,
    }


def restore_quantized_state(model, bundle_dir, manifest):
    """Restore a bundle into a built-in Transformers model instance."""
    module_rows = manifest.get("quantized_layers")
    if not isinstance(module_rows, list) or not module_rows:
        raise ValueError("Bundle has no quantized layer metadata.")

    module_names = []
    for row in module_rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            raise ValueError("Bundle contains invalid quantized layer metadata.")
        name = row["name"]
        if not name or ".." in name:
            raise ValueError("Bundle contains an invalid module name.")
        module_names.append(name)
    if len(module_names) != len(set(module_names)):
        raise ValueError("Bundle repeats a quantized module name.")

    if manifest.get("weights_file", WEIGHTS_NAME) != WEIGHTS_NAME:
        raise ValueError("Bundle references an unsupported weights filename.")
    weights_path = Path(bundle_dir) / WEIGHTS_NAME
    tensors = load_file(str(weights_path), device="cpu")
    custom_keys = set(manifest.get("custom_tensor_keys", []))
    if not custom_keys.issubset(tensors):
        raise ValueError("Bundle is missing compressed weight tensors.")

    ordinary_state = {
        key: value for key, value in tensors.items() if key not in custom_keys
    }
    incompatible = model.load_state_dict(ordinary_state, strict=False)
    expected_missing = set(manifest.get("expected_missing_keys", []))
    if set(incompatible.missing_keys) != expected_missing:
        raise ValueError("Bundle state does not match the model architecture.")
    if incompatible.unexpected_keys:
        raise ValueError("Bundle contains tensors not used by the model architecture.")

    for name in module_names:
        module = dict(model.named_modules()).get(name)
        if not isinstance(module, torch.nn.Linear):
            raise ValueError(f"Expected a Linear module at {name}.")

    model = torch.quantization.quantize_dynamic(
        model,
        qconfig_spec=set(module_names),
        dtype=torch.qint8,
    )
    modules = dict(model.named_modules())
    for row in module_rows:
        module = modules.get(row["name"])
        if module is None or not callable(getattr(module, "set_weight_bias", None)):
            raise ValueError(f"Unable to rebuild quantized module {row['name']}.")

        weight_data = tensors[row["weight_key"]]
        scale_tensor = tensors[row["scale_key"]]
        zero_point_tensor = tensors[row["zero_point_key"]]
        if weight_data.dtype != torch.int8 or scale_tensor.numel() != 1:
            raise ValueError(f"Invalid compressed weights for {row['name']}.")
        scale = float(scale_tensor.item())
        zero_point = int(zero_point_tensor.item())
        if not math.isfinite(scale) or scale <= 0 or not -128 <= zero_point <= 127:
            raise ValueError(f"Invalid quantization parameters for {row['name']}.")
        weight = torch._make_per_tensor_quantized_tensor(
            weight_data, scale, zero_point
        )
        bias = tensors.get(row["bias_key"]) if row.get("has_bias") else None
        if row.get("has_bias") and bias is None:
            raise ValueError(f"Missing compressed bias for {row['name']}.")
        module.set_weight_bias(weight, bias)

    return model.eval()


def load_compressed_model_bundle(bundle_dir):
    """Load a downloaded bundle without custom model code or pickle files."""
    bundle_dir = Path(bundle_dir).resolve()
    manifest_path = bundle_dir / MANIFEST_NAME
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError("Unsupported CAMEO model bundle version.")

    model_class_info = manifest.get("model_class")
    if not isinstance(model_class_info, dict):
        raise ValueError("Bundle is missing its Transformers model class.")
    module_name = model_class_info.get("module")
    class_name = model_class_info.get("name")
    if (
        not isinstance(module_name, str)
        or not module_name.startswith("transformers.")
        or not isinstance(class_name, str)
        or not class_name.isidentifier()
    ):
        raise ValueError("Bundle model class is not a built-in Transformers class.")

    from transformers import AutoConfig, AutoProcessor

    config = AutoConfig.from_pretrained(
        bundle_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    model_module = importlib.import_module(module_name)
    model_class = getattr(model_module, class_name, None)
    if model_class is None or not callable(getattr(model_class, "from_config", None)):
        raise ValueError("The installed Transformers version does not provide this model.")

    model = model_class.from_config(config)
    model = restore_quantized_state(model, bundle_dir, manifest)
    processor = AutoProcessor.from_pretrained(
        bundle_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    return model, processor
