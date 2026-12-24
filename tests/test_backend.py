"""End-to-end tests for the FastAPI backend.

The whole backend is exercised through ``TestClient`` against a throw-away data
directory, so the tests never touch ``backend/uploads`` or the development DB.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(tempfile.mkdtemp(prefix="spd_backend_test_"))

os.environ["SHELF_DATA_DIR"] = str(DATA_DIR)
os.environ["DATABASE_URL"] = f"sqlite:///{(DATA_DIR / 'test.db').as_posix()}"
os.environ["SEED_DEMO_ON_STARTUP"] = "1"

for _entry in (str(REPO_ROOT), str(REPO_ROOT / "backend")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

# The kernel-only test environment (``requirements.txt``) does not ship the web
# stack; the backend job in CI installs ``backend/requirements.txt`` first.
SERVER_DEPS = all(
    importlib.util.find_spec(name) is not None
    for name in ("fastapi", "sqlalchemy", "httpx")
)

if SERVER_DEPS:
    import main  # noqa: E402
    from database import engine  # noqa: E402
    from fastapi.testclient import TestClient  # noqa: E402
    from models import reset_service  # noqa: E402


def _png_bytes(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


@unittest.skipUnless(SERVER_DEPS, "需要 backend/requirements.txt（fastapi / sqlalchemy / httpx）")
class BackendApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._context = TestClient(main.app)
        cls.client = cls._context.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._context.__exit__(None, None, None)
        reset_service()
        engine.dispose()

    # ------------------------------------------------------------- basics
    def test_01_health_and_meta(self) -> None:
        health = self.client.get("/api/health").json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["service"], "shelf-product-detector")

        meta = self.client.get("/api/meta").json()
        self.assertIn("template", meta["backends"])
        self.assertEqual(meta["sku_count"], 6)

    def test_01b_security_headers(self) -> None:
        for path in ("/api/health", "/api/no-such-route"):
            headers = self.client.get(path).headers
            self.assertEqual(headers.get("x-content-type-options"), "nosniff")
            self.assertEqual(headers.get("x-frame-options"), "SAMEORIGIN")
            self.assertEqual(
                headers.get("referrer-policy"),
                "strict-origin-when-cross-origin",
            )

    def test_02_demo_library_seeded(self) -> None:
        skus = self.client.get("/api/skus").json()
        self.assertEqual(len(skus), 6)
        self.assertEqual({item["sku_id"] for item in skus}, {f"sku-{c}" for c in "abcdef"})
        for item in skus:
            reference = DATA_DIR / "uploads" / "references" / item["reference_image"]
            self.assertTrue(reference.is_file())

        validation = self.client.get("/api/skus/validate").json()
        self.assertTrue(validation["ok"], validation["problems"])

    # ----------------------------------------------------------- detection
    def test_03_demo_detection_and_record(self) -> None:
        response = self.client.post("/api/detection/demo")
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()

        self.assertEqual(payload["detection_count"], 6)
        self.assertGreaterEqual(payload["total_score"], 90)
        self.assertEqual(payload["grade"], "A")
        self.assertEqual(len(payload["sku_summary"]), 6)
        self.assertTrue(payload["result_image_url"].startswith("/uploads/results/"))

        result_file = DATA_DIR / "uploads" / payload["result_image_url"].split("/uploads/")[1]
        self.assertTrue(result_file.is_file())
        self.assertGreater(result_file.stat().st_size, 1000)

        record = self.client.get(f"/api/detection/record/{payload['record_id']}").json()
        self.assertEqual(record["detection_count"], 6)
        self.assertIn("detail", record)

        history = self.client.get("/api/detection/history").json()
        self.assertTrue(any(item["id"] == payload["record_id"] for item in history))

        record_url = f"/api/detection/record/{payload['record_id']}"
        self.assertEqual(self.client.delete(record_url).status_code, 200)
        self.assertEqual(self.client.get(record_url).status_code, 404)

    def test_04_upload_and_reject_foreign_path(self) -> None:
        image = np.full((120, 160, 3), 200, dtype=np.uint8)
        upload = self.client.post(
            "/api/upload/image",
            files={"file": ("shelf.png", _png_bytes(image), "image/png")},
        )
        self.assertEqual(upload.status_code, 200, upload.text)
        data = upload.json()
        self.assertEqual((data["width"], data["height"]), (160, 120))
        self.assertTrue(Path(data["filepath"]).is_file())

        accepted = self.client.post(
            "/api/detection/run", json={"image_path": data["filepath"], "save_result": False}
        )
        self.assertEqual(accepted.status_code, 200, accepted.text)
        self.assertEqual(accepted.json()["detection_count"], 0)

        outside = self.client.post(
            "/api/detection/run", json={"image_path": str(REPO_ROOT / "README.md")}
        )
        self.assertEqual(outside.status_code, 400)

        missing = self.client.post(
            "/api/detection/run", json={"image_path": str(DATA_DIR / "nope.png")}
        )
        self.assertEqual(missing.status_code, 400)

    # ---------------------------------------------------------------- SKUs
    def test_05_sku_crud(self) -> None:
        reference = DATA_DIR / "demo" / "references" / "sku-a.png"
        with open(reference, "rb") as handle:
            upload = self.client.post(
                "/api/skus/reference",
                files={"file": ("ref.png", handle.read(), "image/png")},
            )
        self.assertEqual(upload.status_code, 200, upload.text)
        reference_name = upload.json()["reference_image"]

        created = self.client.post(
            "/api/skus",
            json={
                "sku_id": "test-sku",
                "name": "Test SKU",
                "threshold": 0.8,
                "reference_image": reference_name,
            },
        )
        self.assertEqual(created.status_code, 200, created.text)
        self.assertAlmostEqual(created.json()["expected_aspect_ratio"], 170 / 230, places=2)

        duplicate = self.client.post(
            "/api/skus",
            json={"sku_id": "test-sku", "name": "dup", "reference_image": reference_name},
        )
        self.assertEqual(duplicate.status_code, 409)

        updated = self.client.put("/api/skus/test-sku", json={"threshold": 0.9})
        self.assertAlmostEqual(updated.json()["threshold"], 0.9)

        self.assertEqual(len(self.client.get("/api/skus").json()), 7)
        self.assertEqual(self.client.delete("/api/skus/test-sku").status_code, 200)
        self.assertEqual(len(self.client.get("/api/skus").json()), 6)

        self.assertEqual(self.client.delete("/api/skus/test-sku").status_code, 404)

    # -------------------------------------------------------------- report
    def test_06_statistics_and_exports(self) -> None:
        self.client.post("/api/detection/demo")
        stats = self.client.get("/api/report/statistics").json()
        self.assertGreaterEqual(stats["total_detections"], 1)
        self.assertEqual(stats["sku_count"], 6)
        self.assertEqual(len(stats["top_skus"]), 6)

        records = self.client.get("/api/report/records").json()
        self.assertTrue(records)
        record_id = records[0]["id"]

        csv_export = self.client.get(f"/api/report/export/record/{record_id}?fmt=csv")
        self.assertEqual(csv_export.status_code, 200)
        self.assertIn("sku_id", csv_export.content.decode("utf-8-sig"))
        self.assertTrue(csv_export.content.startswith(b"\xef\xbb\xbf"))

        json_export = self.client.get(f"/api/report/export/record/{record_id}?fmt=json")
        self.assertEqual(json_export.status_code, 200)
        self.assertIn("detections", json_export.json())

        bulk = self.client.get("/api/report/export/records.csv")
        self.assertEqual(bulk.status_code, 200)

        self.assertEqual(self.client.get("/api/report/export/record/9999?fmt=csv").status_code, 404)

    # ------------------------------------------------------------ annotate
    def test_07_annotate_roundtrip(self) -> None:
        record = self.client.get("/api/report/records").json()[0]
        created = self.client.post(f"/api/annotate/from-record/{record['id']}")
        self.assertEqual(created.status_code, 200, created.text)
        name = created.json()["name"]
        self.assertEqual(created.json()["boxes"], 6)

        labels = self.client.get(f"/api/annotate/labels/{name}").json()
        self.assertEqual(len(labels["boxes"]), 6)
        self.assertTrue(0.0 <= labels["boxes"][0]["cx"] <= 1.0)

        saved = self.client.post(
            f"/api/annotate/labels/{name}",
            json={"boxes": [{"cls": 0, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.3}]},
        )
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(saved.json()["count"], 1)

        invalid = self.client.post(
            f"/api/annotate/labels/{name}",
            json={"boxes": [{"cls": 99, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.3}]},
        )
        self.assertEqual(invalid.status_code, 400)

        classes = self.client.get("/api/annotate/classes").json()
        self.assertEqual(classes["count"], 6)

        stats = self.client.get("/api/annotate/stats").json()
        self.assertEqual(stats["labeled_images"], 1)
        self.assertEqual(stats["boxes"], 1)

        self.assertEqual(self.client.get("/api/annotate/labels/../../etc/passwd").status_code, 404)

    # ------------------------------------------------------------ training
    def test_08_training_status_and_prepare(self) -> None:
        status = self.client.get("/api/training/status").json()
        self.assertEqual(status["images"], 1)
        self.assertIn("ultralytics", status)

        prepared = self.client.post("/api/training/prepare", json={"val_ratio": 0.2})
        self.assertEqual(prepared.status_code, 200, prepared.text)
        payload = prepared.json()
        self.assertEqual(len(payload["classes"]), 6)
        self.assertTrue(Path(payload["dataset_yaml"]).is_file())
        self.assertEqual(payload["problems"], [])

        missing_weights = self.client.post("/api/training/export", json={})
        self.assertEqual(missing_weights.status_code, 400)

    def test_09_sku_reference_path_traversal_rejected(self) -> None:
        # A valid image outside uploads/references must not be registrable:
        # the stored name is later used to copy/unlink the file.
        outside = DATA_DIR / "outside.png"
        outside.write_bytes(_png_bytes(np.full((10, 10, 3), 128, dtype=np.uint8)))
        for reference in ("../../outside.png", str(outside)):
            rejected = self.client.post(
                "/api/skus",
                json={
                    "sku_id": "evil-sku",
                    "name": "Evil",
                    "reference_image": reference,
                },
            )
            self.assertEqual(rejected.status_code, 400, rejected.text)
        self.assertNotIn(
            "evil-sku", {item["sku_id"] for item in self.client.get("/api/skus").json()}
        )
        self.assertTrue(outside.is_file())


if __name__ == "__main__":
    unittest.main()
