"""Upload size cap must bound memory, not just reject after full read."""

from __future__ import annotations

import asyncio
import struct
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
image_dimensions = _files.image_dimensions
check_image_pixels = _files.check_image_pixels
save_upload = _files.save_upload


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


def _png_header(width: int, height: int) -> bytes:
    return (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
            + struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00")


class TestPixelLimit(unittest.TestCase):
    """Decoded-bitmap size is capped from the header, before cv2 decode."""

    def test_png_dimensions_from_header(self):
        self.assertEqual(image_dimensions(_png_header(800, 600)), (800, 600))

    def test_jpeg_dimensions_from_sof(self):
        sof = b"\xff\xd8\xff\xc0" + struct.pack(">H", 17) + b"\x08" + struct.pack(">HH", 480, 640)
        self.assertEqual(image_dimensions(sof + b"\x00" * 10), (640, 480))

    def test_unknown_header_returns_none(self):
        self.assertIsNone(image_dimensions(b"not an image at all........"))
        check_image_pixels(b"not an image at all........")  # decode check rejects later

    def test_oversized_dimensions_rejected(self):
        with self.assertRaises(FileAccessError):
            check_image_pixels(_png_header(10_000, 10_000))
        check_image_pixels(_png_header(800, 600))

    def test_save_upload_rejects_bomb_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileAccessError):
                save_upload(_png_header(10_000, 10_000), "bomb.png", Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
