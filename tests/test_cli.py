import csv
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from shelf_detector.cli import build_parser, collect_images, main
from shelf_detector.demo_data import generate_demo


class CliTestCase(unittest.TestCase):
    """Shared demo fixture: one generated shelf plus its SKU library."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.demo = generate_demo(cls.tmp.name)
        cls.sku_dir = os.path.dirname(cls.demo["metadata"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def run_cli(self, *argv):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()


class DemoTest(CliTestCase):
    def test_demo_command_reports_paths(self) -> None:
        out = os.path.join(self.tmp.name, "demo-out")
        code, stdout, _ = self.run_cli("demo", "--out", out)
        self.assertEqual(code, 0)
        self.assertIn("Shelf image:", stdout)
        self.assertTrue(os.path.isfile(os.path.join(out, "shelf.jpg")))
        self.assertTrue(os.path.isfile(os.path.join(out, "references", "skus.json")))

    def test_demo_layout_is_validated(self) -> None:
        out = os.path.join(self.tmp.name, "demo-bad")
        with self.assertRaises(ValueError):
            generate_demo(out, layout=[["no-such-sku"]])


class DetectTest(CliTestCase):
    def test_detect_writes_reports(self) -> None:
        out = os.path.join(self.tmp.name, "detect")
        code, stdout, _ = self.run_cli(
            "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
            "--out-dir", out,
        )
        self.assertEqual(code, 0)
        self.assertIn("Detected 6 product(s)", stdout)
        for name in ("annotated.jpg", "report.json", "report.csv", "summary.csv"):
            self.assertTrue(os.path.isfile(os.path.join(out, name)), name)

    def test_json_output_is_machine_readable(self) -> None:
        out = os.path.join(self.tmp.name, "detect-json")
        code, stdout, _ = self.run_cli(
            "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
            "--out-dir", out, "--json",
        )
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(payload["detection_count"], 6)
        self.assertEqual(payload["image"], "shelf.jpg")
        self.assertIn("analysis", payload)
        self.assertEqual(
            set(payload["analysis"]["dimensions"]),
            {"facing", "stockout", "neatness", "misplace"},
        )

    def test_no_analysis_flag(self) -> None:
        out = os.path.join(self.tmp.name, "detect-noanalysis")
        code, stdout, _ = self.run_cli(
            "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
            "--out-dir", out, "--json", "--no-analysis",
        )
        self.assertEqual(code, 0)
        self.assertNotIn("analysis", json.loads(stdout))

    def test_threshold_override_reaches_the_backend(self) -> None:
        out = os.path.join(self.tmp.name, "detect-threshold")
        code, stdout, _ = self.run_cli(
            "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
            "--out-dir", out, "--json", "--threshold", "0.999999",
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["detection_count"], 0)

    def test_analysis_summary_matches_the_detections(self) -> None:
        out = os.path.join(self.tmp.name, "detect-summary")
        self.run_cli(
            "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
            "--out-dir", out, "--json",
        )
        with open(os.path.join(out, "report.json"), encoding="utf-8") as handle:
            payload = json.load(handle)
        with open(os.path.join(out, "summary.csv"), encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(int(row["count"]) for row in rows), 6)
        self.assertEqual(len(payload["summary"]), 6)

    def test_missing_image_returns_an_error_code(self) -> None:
        out = os.path.join(self.tmp.name, "detect-missing")
        code, _, stderr = self.run_cli(
            "detect", "--image", os.path.join(self.tmp.name, "nope.jpg"),
            "--sku-dir", self.sku_dir, "--out-dir", out,
        )
        self.assertEqual(code, 1)
        self.assertIn("error:", stderr)

    def test_bad_scales_flag_is_rejected(self) -> None:
        out = os.path.join(self.tmp.name, "detect-badscales")
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli(
                "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
                "--out-dir", out, "--scales", "a,b",
            )
        self.assertIn("--scales", str(ctx.exception))

    def test_onnx_without_model_fails_fast(self) -> None:
        out = os.path.join(self.tmp.name, "detect-onnx")
        code, _, stderr = self.run_cli(
            "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
            "--out-dir", out, "--backend", "onnx",
        )
        self.assertEqual(code, 2)
        self.assertIn("--model", stderr)

    def test_out_of_range_threshold_is_rejected(self) -> None:
        out = os.path.join(self.tmp.name, "detect-threshold-bad")
        code, _, stderr = self.run_cli(
            "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
            "--out-dir", out, "--threshold", "1.5",
        )
        self.assertEqual(code, 2)
        self.assertIn("[0, 1]", stderr)


class ValidateTest(CliTestCase):
    def test_valid_library(self) -> None:
        code, stdout, _ = self.run_cli("validate", "--sku-dir", self.sku_dir)
        self.assertEqual(code, 0)
        self.assertIn("SKUs: 6", stdout)
        self.assertIn("SKU library OK", stdout)

    def test_missing_library(self) -> None:
        code, _, stderr = self.run_cli(
            "validate", "--sku-dir", os.path.join(self.tmp.name, "nope")
        )
        self.assertEqual(code, 1)
        self.assertIn("error:", stderr)

    def test_broken_library_reports_problems(self) -> None:
        broken = os.path.join(self.tmp.name, "broken-skus")
        shutil.copytree(self.sku_dir, broken)
        os.remove(os.path.join(broken, "sku-b.png"))
        code, stdout, _ = self.run_cli("validate", "--sku-dir", broken)
        self.assertEqual(code, 1)
        self.assertIn("Problems:", stdout)
        self.assertIn("sku-b", stdout)


class BatchTest(CliTestCase):
    def test_batch_processes_every_image(self) -> None:
        images = os.path.join(self.tmp.name, "batch-in")
        os.makedirs(images, exist_ok=True)
        shutil.copy(self.demo["shelf"], os.path.join(images, "a.jpg"))
        shutil.copy(self.demo["shelf"], os.path.join(images, "b.jpg"))
        out = os.path.join(self.tmp.name, "batch-out")
        code, stdout, _ = self.run_cli(
            "batch", "--images", images, "--sku-dir", self.sku_dir, "--out-dir", out
        )
        self.assertEqual(code, 0)
        self.assertIn("[2/2]", stdout)
        with open(os.path.join(out, "batch_summary.json"), encoding="utf-8") as handle:
            summary = json.load(handle)
        self.assertEqual(summary["images"], 2)
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(len(summary["results"]), 2)
        self.assertTrue(os.path.isfile(os.path.join(out, "a", "report.json")))

    def test_limit_flag(self) -> None:
        images = os.path.join(self.tmp.name, "batch-limit")
        os.makedirs(images, exist_ok=True)
        for index in range(3):
            shutil.copy(self.demo["shelf"], os.path.join(images, f"{index}.jpg"))
        out = os.path.join(self.tmp.name, "batch-limit-out")
        code, _, _ = self.run_cli(
            "batch", "--images", images, "--sku-dir", self.sku_dir,
            "--out-dir", out, "--limit", "1",
        )
        self.assertEqual(code, 0)
        with open(os.path.join(out, "batch_summary.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["images"], 1)

    def test_empty_directory(self) -> None:
        empty = os.path.join(self.tmp.name, "batch-empty")
        os.makedirs(empty, exist_ok=True)
        code, _, stderr = self.run_cli(
            "batch", "--images", empty, "--sku-dir", self.sku_dir,
            "--out-dir", os.path.join(self.tmp.name, "batch-empty-out"),
        )
        self.assertEqual(code, 1)
        self.assertIn("no images", stderr)


class AnalyzeTest(CliTestCase):
    def test_reanalysis(self) -> None:
        out = os.path.join(self.tmp.name, "analyze")
        self.run_cli(
            "detect", "--image", self.demo["shelf"], "--sku-dir", self.sku_dir,
            "--out-dir", out, "--quiet",
        )
        report = os.path.join(out, "report.json")
        target = os.path.join(out, "reanalysed.json")
        code, stdout, _ = self.run_cli("analyze", "--report", report, "--out", target)
        self.assertEqual(code, 0)
        self.assertIn("total:", stdout)
        with open(target, encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["detection_count"], 6)
        self.assertIn("analysis", payload)


class HelperTest(unittest.TestCase):
    def test_parser_has_all_subcommands(self) -> None:
        parser = build_parser()
        subparsers = [
            action for action in parser._actions  # noqa: SLF001 - public argparse API
            if action.dest == "command"
        ][0]
        self.assertEqual(
            set(subparsers.choices),
            {"detect", "batch", "demo", "generate-demo", "validate",
             "validate-skus", "analyze"},
        )

    def test_collect_images_filters_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.jpg", "b.PNG", "c.txt"):
                with open(os.path.join(tmp, name), "wb") as handle:
                    handle.write(b"x")
            self.assertEqual(len(collect_images(tmp)), 2)

    def test_collect_images_supports_globs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.jpg", "b.png"):
                with open(os.path.join(tmp, name), "wb") as handle:
                    handle.write(b"x")
            self.assertEqual(len(collect_images(os.path.join(tmp, "*.jpg"))), 1)

    def test_collect_images_recurses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "nested")
            os.makedirs(nested)
            with open(os.path.join(nested, "a.jpg"), "wb") as handle:
                handle.write(b"x")
            self.assertEqual(len(collect_images(tmp)), 0)
            self.assertEqual(len(collect_images(tmp, recursive=True)), 1)


if __name__ == "__main__":
    unittest.main()
