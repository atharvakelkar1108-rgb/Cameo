import math
import unittest
from unittest.mock import patch

from utils.review_report import build_review_report, render_review_markdown


class ReviewReportTests(unittest.TestCase):
    def test_comparison_metrics_are_derived_from_recorded_baseline(self):
        results = {
            "baseline": {
                "size_mb": 100,
                "mean_latency_ms": 1000,
                "bleu4": 0.5,
                "n_eval_samples": 20,
            },
            "quantized": {
                "size_mb": 40,
                "mean_latency_ms": 500,
                "bleu4": 0.4,
                "model_footprint_mb": 55,
            },
        }
        report = build_review_report(
            model_info={
                key: {"display_name": key.title()}
                for key in results
            },
            result_loader=results.get,
            system_info={"cpu_cores": 4, "available_ram_mb": 2048},
            backend="transformers",
            generated_at="2026-01-02T03:04:05Z",
            platform_name="Windows",
            python_version="3.13.0",
        )

        quantized = report["variants"][1]
        self.assertEqual(
            quantized["metrics"]["size_reduction_pct_vs_baseline"],
            60.0,
        )
        self.assertEqual(
            quantized["metrics"]["latency_improvement_pct_vs_baseline"],
            50.0,
        )
        self.assertEqual(
            quantized["metrics"]["bleu4_retention_pct_vs_baseline"],
            80.0,
        )
        self.assertEqual(
            quantized["metrics"]["isolated_footprint_mb"],
            55.0,
        )
        self.assertEqual(report["benchmark_summary"]["available_variant_count"], 2)

    def test_missing_and_non_finite_results_are_marked_unavailable(self):
        report = build_review_report(
            model_info={
                "baseline": {"display_name": "FP32"},
                "quantized": {"display_name": "INT8"},
            },
            result_loader=lambda key: (
                {"size_mb": math.nan, "bleu4": math.inf}
                if key == "baseline"
                else {}
            ),
            system_info={},
            backend="transformers",
            generated_at="2026-01-02T03:04:05Z",
            platform_name="Windows",
            python_version="3.13.0",
        )

        self.assertEqual(report["benchmark_summary"]["available_variant_count"], 0)
        self.assertFalse(report["variants"][0]["benchmark_available"])
        self.assertEqual(report["variants"][0]["metrics"], {
            "size_reduction_pct_vs_baseline": None,
            "latency_improvement_pct_vs_baseline": None,
            "bleu4_retention_pct_vs_baseline": None,
            "isolated_footprint_mb": None,
        })
        self.assertIn("source benchmark files do not record", report["benchmark_provenance"])

    def test_markdown_export_contains_measurement_caveats(self):
        report = build_review_report(
            model_info={},
            result_loader=lambda key: {},
            system_info={},
            backend="transformers",
            generated_at="2026-01-02T03:04:05Z",
            platform_name="Windows",
            python_version="3.13.0",
        )

        markdown = render_review_markdown(report)
        self.assertIn("# CAMEO Evidence-Based Project Review", markdown)
        self.assertIn("not be interpreted as the benchmark date", markdown)
        self.assertIn("python webapp/app.py", markdown)


class ReviewReportApiTests(unittest.TestCase):
    def test_json_and_markdown_exports_use_current_report_data(self):
        import webapp.app as web

        results = {
            "baseline": {
                "size_mb": 100,
                "mean_latency_ms": 1000,
                "bleu4": 0.5,
                "n_eval_samples": 10,
            },
        }
        with patch.object(web, "MODEL_INFO", {
            "baseline": {"display_name": "FP32"},
        }), patch.object(web, "load_result_info", side_effect=results.get), \
             patch.object(web, "get_system_stats", return_value={
                 "cpu_cores": 4,
                 "available_ram_mb": 1024,
             }), patch.object(web, "BACKEND", "transformers"), \
             patch.object(web.platform, "system", return_value="Windows"), \
             patch.object(web.platform, "python_version", return_value="3.13.0"):
            client = web.app.test_client()
            json_response = client.get("/api/review-report")
            markdown_response = client.get(
                "/api/review-report?format=markdown"
            )
            invalid_response = client.get(
                "/api/review-report?format=pdf"
            )

        self.assertEqual(json_response.status_code, 200)
        self.assertEqual(
            json_response.get_json()["benchmark_summary"]["available_variant_count"],
            1,
        )
        self.assertIn("attachment;", json_response.headers["Content-Disposition"])
        self.assertEqual(markdown_response.status_code, 200)
        self.assertIn(b"Recorded model benchmark profiles", markdown_response.data)
        self.assertIn(
            "cameo-review-report.md",
            markdown_response.headers["Content-Disposition"],
        )
        self.assertEqual(invalid_response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
