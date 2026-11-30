import json
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import webapp.app as web
from utils.compressed_model_bundle import (
    export_quantized_state,
    restore_quantized_state,
)
from utils.model_compression import (
    ModelCompressionError,
    compress_huggingface_archive,
    extract_safe_model_archive,
    find_model_root,
    select_text_linear_names,
    validate_prune_ratio,
)


class TinyMultimodalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.text_model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        self.vision_model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        self.connector = torch.nn.Linear(4, 4)
        self.lm_head = torch.nn.Linear(4, 4)

    def forward(self, inputs):
        return (
            self.text_model(inputs)
            + self.vision_model(inputs)
            + self.connector(inputs)
            + self.lm_head(inputs)
        )


class CompressionSelectionTests(unittest.TestCase):
    def test_selects_language_layers_and_leaves_vision_and_heads_out(self):
        names = select_text_linear_names(TinyMultimodalModel())

        self.assertEqual(names, ["text_model.0"])

    def test_ambiguous_module_names_fail_closed(self):
        with self.assertRaisesRegex(ModelCompressionError, "Could not safely identify"):
            select_text_linear_names(torch.nn.Sequential(torch.nn.Linear(4, 4)))

    def test_pruning_ratio_is_bounded_and_finite(self):
        self.assertEqual(validate_prune_ratio("0.3"), 0.3)
        for invalid in ("nan", "inf", "-0.1", "0.51", "bad"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ModelCompressionError):
                    validate_prune_ratio(invalid)


class PortableBundleTests(unittest.TestCase):
    def test_dynamic_int8_bundle_round_trips_without_pickle(self):
        torch.manual_seed(7)
        source = TinyMultimodalModel().eval()
        selected_names = select_text_linear_names(source)
        expected_missing = [
            key
            for key in source.state_dict()
            if any(key.startswith(name + ".") for name in selected_names)
        ]
        quantized = torch.quantization.quantize_dynamic(
            source,
            qconfig_spec=set(selected_names),
            dtype=torch.qint8,
        )

        with tempfile.TemporaryDirectory() as directory:
            weights_path = Path(directory) / "cameo_weights.safetensors"
            manifest = export_quantized_state(
                quantized,
                selected_names,
                expected_missing,
                weights_path,
            )
            restored = restore_quantized_state(
                TinyMultimodalModel().eval(),
                directory,
                {
                    "quantized_layers": manifest["quantized_layers"],
                    "expected_missing_keys": manifest["expected_missing_keys"],
                    "custom_tensor_keys": manifest["custom_tensor_keys"],
                    "weights_file": manifest["weights_file"],
                },
            )

            inputs = torch.randn(3, 4)
            torch.testing.assert_close(
                restored(inputs),
                quantized(inputs),
                rtol=0,
                atol=0,
            )


class ArchiveValidationTests(unittest.TestCase):
    def _write_archive(self, path, entries):
        with zipfile.ZipFile(path, "w") as archive:
            for name, value in entries:
                archive.writestr(name, value)

    def test_safe_huggingface_zip_extracts_to_single_model_root(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "model.zip"
            extracted = Path(directory) / "extracted"
            self._write_archive(archive_path, [
                ("model/config.json", '{"model_type":"test"}'),
                ("model/model.safetensors", b"safe weights placeholder"),
                ("model/processor_config.json", "{}"),
            ])

            extract_safe_model_archive(archive_path, extracted)

            self.assertEqual(find_model_root(extracted), extracted / "model")

    def test_rejects_pickle_weights_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "model.zip"
            extracted = Path(directory) / "extracted"
            self._write_archive(archive_path, [
                ("model/config.json", "{}"),
                ("model/pytorch_model.bin", b"pickle"),
            ])
            with self.assertRaisesRegex(ModelCompressionError, "Unsafe or pickle"):
                extract_safe_model_archive(archive_path, extracted)

            archive_path = Path(directory) / "traversal.zip"
            self._write_archive(archive_path, [("../outside.txt", b"no")])
            with self.assertRaisesRegex(ModelCompressionError, "unsafe path"):
                extract_safe_model_archive(archive_path, extracted)

    def test_compression_creates_bundle_and_reports_real_archive_sizes(self):
        class FakeConfig:
            def save_pretrained(self, directory):
                (Path(directory) / "config.json").write_text("{}", encoding="utf-8")

        class FakeProcessor:
            def save_pretrained(self, directory):
                (Path(directory) / "processor_config.json").write_text(
                    "{}", encoding="utf-8"
                )

        model = TinyMultimodalModel().eval()
        model.config = FakeConfig()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "input.zip"
            output_path = root / "output.zip"
            work_dir = root / "work"
            self._write_archive(archive_path, [
                ("model/config.json", "{}"),
                ("model/model.safetensors", b"placeholder"),
            ])
            with patch(
                "utils.model_compression._load_huggingface_model",
                return_value=(model, FakeProcessor(), type(model)),
            ), patch(
                "psutil.virtual_memory",
                return_value=SimpleNamespace(available=8 * 1024**3),
            ):
                result = compress_huggingface_archive(
                    archive_path,
                    output_path,
                    work_dir,
                    prune_ratio=0.1,
                )

            self.assertTrue(output_path.is_file())
            self.assertEqual(
                result["output_bundle_bytes"],
                output_path.stat().st_size,
            )
            self.assertGreater(result["selected_linear_layers"], 0)
            with zipfile.ZipFile(output_path) as bundle:
                names = set(bundle.namelist())
                self.assertIn("cameo_weights.safetensors", names)
                self.assertIn("cameo_compression.json", names)
                self.assertIn("load_compressed_model.py", names)
                manifest = json.loads(bundle.read("cameo_compression.json"))
                self.assertEqual(manifest["requested_pruning_ratio"], 0.1)
                self.assertIn("Not measured", manifest["quality_evaluation"])


class CompressionApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.path_patch = patch.multiple(
            web,
            COMPRESSION_JOB_ROOT=root / "jobs",
            COMPRESSION_ARTIFACT_ROOT=root / "artifacts",
        )
        self.path_patch.start()
        with web.COMPRESSION_JOBS_LOCK:
            web.COMPRESSION_JOBS.clear()
        self.client = web.app.test_client()

    def tearDown(self):
        with web.COMPRESSION_JOBS_LOCK:
            web.COMPRESSION_JOBS.clear()
        self.path_patch.stop()
        self.temporary.cleanup()

    @staticmethod
    def _model_archive():
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("config.json", "{}")
            archive.writestr("model.safetensors", b"placeholder")
        buffer.seek(0)
        return buffer

    def test_upload_requires_zip_and_valid_pruning_ratio(self):
        response = self.client.post("/api/compression/jobs", data={
            "model_bundle": (BytesIO(b"not a zip"), "model.pt"),
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn(".zip", response.get_json()["error"])

        response = self.client.post("/api/compression/jobs", data={
            "model_bundle": (self._model_archive(), "model.zip"),
            "prune_ratio": "0.9",
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("Pruning ratio", response.get_json()["error"])

    def test_valid_upload_returns_pollable_job_and_download_route(self):
        with patch.object(web.threading, "Thread") as thread_class:
            thread_class.return_value.start.return_value = None
            response = self.client.post("/api/compression/jobs", data={
                "model_bundle": (self._model_archive(), "model.zip"),
                "prune_ratio": "0",
            })

        self.assertEqual(response.status_code, 202)
        data = response.get_json()
        job_id = data["job_id"]
        self.assertEqual(data["status"], "queued")
        self.assertEqual(
            self.client.get(data["status_url"]).get_json()["status"],
            "queued",
        )
        self.assertEqual(
            self.client.get(f"/api/compression/jobs/{job_id}/download").status_code,
            409,
        )

        artifact_path = web.COMPRESSION_ARTIFACT_ROOT / f"{job_id}.zip"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_bytes(b"compressed bundle")
        with web.COMPRESSION_JOBS_LOCK:
            web.COMPRESSION_JOBS[job_id].update({
                "status": "complete",
                "download_url": f"/api/compression/jobs/{job_id}/download",
            })
        download = self.client.get(f"/api/compression/jobs/{job_id}/download")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.data, b"compressed bundle")

    def test_worker_publishes_completion_and_download_url(self):
        job_id = "12345678-1234-5678-1234-567812345678"
        job_dir = web.COMPRESSION_JOB_ROOT / job_id
        job_dir.mkdir(parents=True)
        source_path = job_dir / "upload.zip"
        source_path.write_bytes(b"input")
        output_path = web.COMPRESSION_ARTIFACT_ROOT / f"{job_id}.zip"
        work_dir = job_dir / "work"
        with web.COMPRESSION_JOBS_LOCK:
            web.COMPRESSION_JOBS[job_id] = {"status": "queued"}

        def fake_compression(source, output, work, prune_ratio, progress):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"bundle")
            progress("Packaging")
            return {"output_bundle_bytes": 6}

        with patch(
            "utils.model_compression.compress_huggingface_archive",
            side_effect=fake_compression,
        ):
            web._run_compression_job(
                job_id,
                source_path,
                output_path,
                work_dir,
                0.0,
            )

        with web.COMPRESSION_JOBS_LOCK:
            job = dict(web.COMPRESSION_JOBS[job_id])
        self.assertEqual(job["status"], "complete")
        self.assertEqual(
            job["download_url"],
            f"/api/compression/jobs/{job_id}/download",
        )
        self.assertFalse(source_path.exists())
        self.assertTrue(output_path.is_file())

    def test_workspace_exposes_compressor_controls(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'id="page-compression"', response.data)
        self.assertIn(b'id="modelBundleInput"', response.data)


if __name__ == "__main__":
    unittest.main()
