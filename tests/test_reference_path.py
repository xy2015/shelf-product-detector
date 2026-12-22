"""SKU reference_image must stay inside the reference directory.

The stored name is later joined onto the reference dir to copy (duplicate)
or unlink (delete) the file, so traversal/absolute values accepted at SKU
creation would become arbitrary file read/delete.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SHELF_DATA_DIR", tempfile.mkdtemp(prefix="spd_ref_test_"))
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "backend")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

# Load backend/services/files.py directly: importing the ``services`` package
# pulls in jobs -> sqlalchemy, which the kernel-only test env does not ship.
_spec = importlib.util.spec_from_file_location(
    "backend_files_ref", REPO_ROOT / "backend" / "services" / "files.py"
)
_files = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_files)
FileAccessError = _files.FileAccessError
resolve_reference_path = _files.resolve_reference_path


class TestResolveReferencePath(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "references"
        (self.root / "demo").mkdir(parents=True)
        (self.root / "ref.png").write_bytes(b"png")
        (self.root / "demo" / "sku-a.png").write_bytes(b"png")
        (self.root / "notes.txt").write_bytes(b"text")
        self.outside = Path(self._tmp.name) / "secret.png"
        self.outside.write_bytes(b"png")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_plain_and_demo_subpath_accepted(self):
        self.assertEqual(
            resolve_reference_path("ref.png", self.root), (self.root / "ref.png").resolve()
        )
        self.assertEqual(
            resolve_reference_path("demo/sku-a.png", self.root),
            (self.root / "demo" / "sku-a.png").resolve(),
        )

    def test_traversal_and_absolute_rejected(self):
        for bad in ("../secret.png", "demo/../../secret.png", str(self.outside), ""):
            with self.assertRaises(FileAccessError, msg=bad):
                resolve_reference_path(bad, self.root)

    def test_symlink_escape_rejected(self):
        link = self.root / "link.png"
        try:
            link.symlink_to(self.outside)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaises(FileAccessError):
            resolve_reference_path("link.png", self.root)

    def test_non_image_and_missing_rejected(self):
        with self.assertRaises(FileAccessError):
            resolve_reference_path("notes.txt", self.root)
        with self.assertRaises(FileNotFoundError):
            resolve_reference_path("missing.png", self.root)


if __name__ == "__main__":
    unittest.main()
