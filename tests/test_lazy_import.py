"""The package must import without OpenCV; cv2-backed names fail on use.

``shelf_detector/__init__.py`` used to import the annotator/detector eagerly,
so ``import shelf_detector`` (and therefore ``__version__``, the data models,
and even ``shelf_detector.analysis``) died with ``ModuleNotFoundError: cv2``
in any environment without OpenCV. These tests run a fresh interpreter with
``cv2`` blocked, so they hold whether or not the test environment has it.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_BLOCK_CV2 = """
import sys

class _BlockCv2:
    def find_spec(self, name, path=None, target=None):
        if name == "cv2" or name.startswith("cv2."):
            raise ModuleNotFoundError("No module named 'cv2'", name="cv2")
        return None

sys.meta_path.insert(0, _BlockCv2())
sys.modules.pop("cv2", None)
"""


def _run_without_cv2(body: str) -> subprocess.CompletedProcess[str]:
    script = _BLOCK_CV2 + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


class LazyImportWithoutCv2Test(unittest.TestCase):
    def test_version_and_pure_names_import_without_cv2(self) -> None:
        result = _run_without_cv2(
            """
            import shelf_detector
            from shelf_detector import Detection, Sku, TemplateConfig, analyze

            assert shelf_detector.__version__
            assert Detection is not None and Sku is not None
            assert TemplateConfig is not None and analyze is not None
            assert "TemplateDetector" in dir(shelf_detector)
            print(shelf_detector.__version__)
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cv2_backed_name_raises_actionable_import_error(self) -> None:
        result = _run_without_cv2(
            """
            import shelf_detector

            try:
                shelf_detector.TemplateDetector
            except ImportError as exc:
                assert "opencv-python-headless" in str(exc), exc
            else:
                raise AssertionError("expected ImportError without cv2")
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unknown_attribute_still_raises_attribute_error(self) -> None:
        result = _run_without_cv2(
            """
            import shelf_detector

            try:
                shelf_detector.no_such_name
            except AttributeError:
                pass
            else:
                raise AssertionError("expected AttributeError")
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
