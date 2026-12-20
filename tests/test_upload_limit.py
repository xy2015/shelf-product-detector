"""Upload size cap must bound memory, not just reject after full read."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SHELF_DATA_DIR", tempfile.mkdtemp(prefix="spd_files_test_"))
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "backend")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

# Load backend/services/files.py directly: importing the ``services`` package
# pulls in jobs -> sqlalchemy, which the kernel-only test env does not ship.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "backend_files", REPO_ROOT / "backend" / "services" / "files.py"
)
_files = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_files)
FileAccessError = _files.FileAccessError
read_upload_limited = _files.read_upload_limited


class FakeUpload:
    """Minimal UploadFile stand-in recording how much was read."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self.bytes_read = 0

    async def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = len(self._data) - self._pos
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        self.bytes_read += len(chunk)
        return chunk


class TestReadUploadLimited(unittest.TestCase):
    def test_small_upload_returned_intact(self):
        data = asyncio.run(read_upload_limited(FakeUpload(b"hello"), limit=10))
        self.assertEqual(data, b"hello")

    def test_exactly_at_limit_ok(self):
        data = asyncio.run(read_upload_limited(FakeUpload(b"x" * 10), limit=10))
        self.assertEqual(len(data), 10)

    def test_oversized_rejected_without_reading_all(self):
        upload = FakeUpload(b"x" * 10_000)
        with self.assertRaises(FileAccessError):
            asyncio.run(read_upload_limited(upload, limit=100))
        # At most limit+1 bytes may be pulled into memory.
        self.assertLessEqual(upload.bytes_read, 101)

    def test_empty_upload_returns_empty(self):
        self.assertEqual(asyncio.run(read_upload_limited(FakeUpload(b""), limit=10)), b"")


if __name__ == "__main__":
    unittest.main()
