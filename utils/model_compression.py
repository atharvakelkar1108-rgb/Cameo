"""Safe local Hugging Face model ingestion and compression bundle creation."""

import json
import math
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import torch
import torch.nn.utils.prune as prune

from utils.compressed_model_bundle import (
    BUNDLE_VERSION,
    MANIFEST_NAME,
    WEIGHTS_NAME,
    export_quantized_state,
)


MAX_UPLOAD_BYTES = 2 * 1024**3
MAX_EXTRACTED_BYTES = 4 * 1024**3
MAX_ARCHIVE_ENTRIES = 20000
MAX_PRUNE_RATIO = 0.5
VISION_MODULE_MARKERS = (
    "vision",
    "visual",
    "image",
    "projector",
    "connector",
    "lm_head",
    "embed",
)
TEXT_MODULE_MARKERS = (
    "text_model",
    "language_model",
    "text_decoder",
    "language_decoder",
    "llm",
)
FORBIDDEN_SUFFIXES = {
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".py",
    ".pyc",
    ".pyo",
    ".so",
    ".dll",
    ".exe",
    ".bat",
    ".cmd",
    ".sh",
    ".ps1",
}


class ModelCompressionError(ValueError):
    """An uploaded model cannot be safely or reliably compressed."""


def validate_prune_ratio(value):
    try:
        ratio = float(value)
    except (TypeError, ValueError) as error:
        raise ModelCompressionError("Pruning ratio must be a number.") from error
    if not math.isfinite(ratio) or not 0 <= ratio <= MAX_PRUNE_RATIO:
        raise ModelCompressionError(
            f"Pruning ratio must be between 0 and {MAX_PRUNE_RATIO:.1f}."
        )
    return ratio


def select_text_linear_names(model):
    """Select only clearly named language-model Linear modules."""
    names = []
    for name, module in model.named_modules():
        if not name or not isinstance(module, torch.nn.Linear):
            continue
        lowered = name.lower()
        if any(marker in lowered for marker in VISION_MODULE_MARKERS):
            continue
        if any(marker in lowered for marker in TEXT_MODULE_MARKERS):
            names.append(name)
    if not names:
        sample_names = [
            name for name, _ in list(model.named_modules())[:25] if name
        ]
        raise ModelCompressionError(
            "Could not safely identify text-decoder Linear layers in this model. "
            "Automatic compression leaves vision modules untouched and will not "
            "guess from ambiguous names. Sample module names: "
            + (", ".join(sample_names) or "(none)")
        )
    return names


def _safe_zip_path(name):
    if not name or "\\" in name:
        return None
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        return None
    windows_devices = {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }
    for part in path.parts:
        if any(character in part for character in ':<>|"*?'):
            return None
        if part.endswith((" ", ".")) or part.split(".", 1)[0].upper() in windows_devices:
            return None
    return path


def extract_safe_model_archive(archive_path, destination):
    archive_path = Path(archive_path)
    if archive_path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ModelCompressionError("Model archive exceeds the 2 GiB upload limit.")
    if not zipfile.is_zipfile(archive_path):
        raise ModelCompressionError("Upload a ZIP archive of a Hugging Face model.")

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    seen_paths = set()
    total_size = 0
    with zipfile.ZipFile(archive_path) as archive:
        infos = archive.infolist()
        if not infos or len(infos) > MAX_ARCHIVE_ENTRIES:
            raise ModelCompressionError("Model ZIP has an invalid number of entries.")
        for info in infos:
            relative_path = _safe_zip_path(info.filename)
            if relative_path is None:
                raise ModelCompressionError("Model ZIP contains an unsafe path.")
            if relative_path.as_posix() in seen_paths:
                raise ModelCompressionError("Model ZIP contains duplicate file paths.")
            seen_paths.add(relative_path.as_posix())
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ModelCompressionError("Symbolic links are not allowed in model ZIPs.")
            if info.flag_bits & 0x1:
                raise ModelCompressionError("Encrypted model ZIPs are not supported.")
            if info.file_size < 0:
                raise ModelCompressionError("Model ZIP contains an invalid file size.")
            total_size += info.file_size
            if total_size > MAX_EXTRACTED_BYTES:
                raise ModelCompressionError(
                    "Model ZIP expands beyond the 4 GiB safety limit."
                )
            if info.file_size > max(1, info.compress_size) * 1000:
                raise ModelCompressionError("Model ZIP contains a suspicious compression ratio.")
            suffix = Path(relative_path.name).suffix.lower()
            if suffix in FORBIDDEN_SUFFIXES:
                raise ModelCompressionError(
                    f"Unsafe or pickle-based model file is not accepted: {suffix}"
                )

        for info in infos:
            if info.is_dir():
                (destination / Path(*PurePosixPath(info.filename).parts)).mkdir(
                    parents=True, exist_ok=True
                )
                continue
            relative_path = PurePosixPath(info.filename)
            target = destination / Path(*relative_path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, "r") as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)

    return total_size


def find_model_root(extracted_dir):
    candidates = []
    for config_path in Path(extracted_dir).rglob("config.json"):
        parent = config_path.parent
        if any(parent.glob("*.safetensors")) or any(
            parent.glob("*.safetensors.index.json")
        ):
            candidates.append(parent)
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise ModelCompressionError(
            "ZIP must contain exactly one Hugging Face model directory with "
            "config.json and safetensors weights."
        )
    return candidates[0]


def _load_huggingface_model(model_dir):
    from transformers import AutoConfig, AutoProcessor
    import transformers

    model_dir = Path(model_dir)
    AutoConfig.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    processor = AutoProcessor.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
    )

    candidates = []
    for class_name in (
        "AutoModelForMultimodalLM",
        "AutoModelForImageTextToText",
        "AutoModel",
    ):
        candidate = getattr(transformers, class_name, None)
        if candidate is not None and candidate not in candidates:
            candidates.append(candidate)

    failures = []
    for auto_class in candidates:
        try:
            model = auto_class.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=torch.float32,
            )
        except (ValueError, KeyError, TypeError) as error:
            failures.append(f"{auto_class.__name__}: {error}")
            continue
        model_class = type(model)
        if not model_class.__module__.startswith("transformers."):
            raise ModelCompressionError(
                "Only built-in Transformers model classes are supported; "
                "custom model code is disabled."
            )
        model.to("cpu")
        model.eval()
        return model, processor, model_class

    details = "; ".join(failures) or "No compatible Transformers auto class is available."
    raise ModelCompressionError(
        "This model architecture is not supported by the installed Transformers "
        f"version with custom code disabled. {details}"
    )


def _check_memory_budget(model_dir):
    import psutil

    weight_bytes = sum(
        path.stat().st_size for path in Path(model_dir).rglob("*.safetensors")
    )
    required_bytes = max(1024**3, int(weight_bytes * 2.5))
    available_bytes = psutil.virtual_memory().available
    if available_bytes < required_bytes:
        raise ModelCompressionError(
            "Not enough available RAM for a safe compression run: estimated at "
            f"least {required_bytes / 1024**3:.1f} GiB required, "
            f"{available_bytes / 1024**3:.1f} GiB available."
        )
    return weight_bytes


def _prune_selected_layers(model, module_names, ratio):
    modules = dict(model.named_modules())
    total = 0
    zeros = 0
    for name in module_names:
        module = modules[name]
        if ratio > 0:
            prune.l1_unstructured(module, name="weight", amount=ratio)
            prune.remove(module, name="weight")
        weight = module.weight.detach()
        total += weight.numel()
        zeros += int(torch.count_nonzero(weight == 0).item())
    return 100.0 * zeros / total if total else 0.0


def compress_huggingface_archive(
    archive_path,
    output_path,
    working_directory,
    prune_ratio=0.0,
    progress=None,
):
    """Compress a local safe Transformers bundle and write a portable ZIP."""
    ratio = validate_prune_ratio(prune_ratio)
    archive_path = Path(archive_path)
    output_path = Path(output_path)
    working_directory = Path(working_directory)
    working_directory.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def report(message):
        if progress is not None:
            progress(message)

    with tempfile.TemporaryDirectory(
        prefix="model-compression-",
        dir=working_directory,
    ) as temporary:
        temporary = Path(temporary)
        extracted_dir = temporary / "extracted"
        report("Validating and extracting the safe model archive")
        extract_safe_model_archive(archive_path, extracted_dir)
        model_dir = find_model_root(extracted_dir)
        input_weight_bytes = _check_memory_budget(model_dir)

        report("Loading the built-in Transformers model and processor")
        model, processor, model_class = _load_huggingface_model(model_dir)
        module_names = select_text_linear_names(model)
        expected_missing_keys = [
            key
            for key in model.state_dict()
            if any(
                key == name or key.startswith(name + ".")
                for name in module_names
            )
        ]
        params = sum(
            dict(model.named_modules())[name].weight.numel()
            for name in module_names
        )

        report("Applying optional L1 pruning and dynamic INT8 quantization")
        final_sparsity_pct = _prune_selected_layers(
            model,
            module_names,
            ratio,
        )
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            qconfig_spec=set(module_names),
            dtype=torch.qint8,
        )

        bundle_dir = temporary / "bundle"
        bundle_dir.mkdir()
        quantized_state_manifest = export_quantized_state(
            quantized_model,
            module_names,
            expected_missing_keys,
            bundle_dir / WEIGHTS_NAME,
        )
        model.config.save_pretrained(bundle_dir)
        processor.save_pretrained(bundle_dir)

        manifest = {
            "bundle_version": BUNDLE_VERSION,
            "model_class": {
                "module": model_class.__module__,
                "name": model_class.__name__,
            },
            "quantization": "PyTorch dynamic per-tensor affine INT8",
            "selected_modules": module_names,
            "selected_linear_weight_parameters": params,
            "requested_pruning_ratio": ratio,
            "final_selected_weight_sparsity_pct": final_sparsity_pct,
            "input_model_weight_bytes": input_weight_bytes,
            **quantized_state_manifest,
            "quality_evaluation": (
                "Not measured; validate task quality on representative data."
            ),
        }
        with (bundle_dir / MANIFEST_NAME).open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)

        loader_module = Path(__file__).with_name("compressed_model_bundle.py")
        shutil.copyfile(
            loader_module,
            bundle_dir / "cameo_compressed_model_bundle.py",
        )
        (bundle_dir / "load_compressed_model.py").write_text(
            "from pathlib import Path\n"
            "from cameo_compressed_model_bundle import load_compressed_model_bundle\n\n"
            "model, processor = load_compressed_model_bundle(Path(__file__).parent)\n"
            "print(f'Loaded {type(model).__name__} with its processor.')\n",
            encoding="utf-8",
        )
        (bundle_dir / "README.txt").write_text(
            "CAMEO compressed Transformers model bundle\n\n"
            "Install compatible CPU packages: torch, transformers, safetensors.\n"
            "Run: python load_compressed_model.py\n\n"
            "This bundle uses dynamic INT8 for the listed text-decoder Linear "
            "modules. Vision/projector modules are left in floating point. "
            "Pruning is optional and is not a quality guarantee. Caption or "
            "task quality was not measured during compression; evaluate this "
            "model on representative data before deployment.\n",
            encoding="utf-8",
        )

        report("Packaging the portable model and loader")
        temporary_archive = output_path.with_suffix(".tmp.zip")
        try:
            with zipfile.ZipFile(
                temporary_archive,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as bundle:
                for path in sorted(bundle_dir.rglob("*")):
                    if path.is_file():
                        bundle.write(path, path.relative_to(bundle_dir).as_posix())
            os.replace(temporary_archive, output_path)
        finally:
            if temporary_archive.exists():
                temporary_archive.unlink()

    input_archive_bytes = archive_path.stat().st_size
    output_archive_bytes = output_path.stat().st_size
    reduction_pct = (
        100.0 * (input_archive_bytes - output_archive_bytes) / input_archive_bytes
        if input_archive_bytes
        else 0.0
    )
    return {
        "input_archive_bytes": input_archive_bytes,
        "output_bundle_bytes": output_archive_bytes,
        "input_model_weight_bytes": input_weight_bytes,
        "selected_linear_layers": len(module_names),
        "selected_linear_weight_parameters": params,
        "final_selected_weight_sparsity_pct": final_sparsity_pct,
        "pruning_ratio": ratio,
        "size_reduction_pct": reduction_pct,
        "quality_evaluation": "Not measured; validate task quality on representative data.",
    }
