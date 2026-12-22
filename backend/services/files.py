"""Filesystem helpers: safe uploads, path sandboxing and static URLs."""

from __future__ import annotations

import os
import struct
import uuid
from pathlib import Path

import config


class FileAccessError(ValueError):
    """Raised when a filename or path is unsafe or unsupported."""


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def safe_name(name: str) -> str:
    """Reject absolute paths and ``..`` segments coming from the client."""

    if not name or os.path.isabs(name):
        raise FileAccessError(f"非法的文件名：{name!r}")
    parts = Path(name).parts
    if any(part in {"..", ""} for part in parts):
        raise FileAccessError(f"非法的文件名：{name!r}")
    return name


def safe_join(root: Path, name: str) -> Path:
    path = (root / safe_name(name)).resolve()
    if not _within(path, root):
        raise FileAccessError(f"路径越界：{name!r}")
    return path


async def read_upload_limited(file, limit: int | None = None) -> bytes:
    """Read an ``UploadFile`` in chunks, refusing anything over the cap.

    ``await file.read()`` loads the whole body into memory before
    :func:`save_upload` can check its size, so a huge upload is a memory
    DoS. Reading at most ``limit + 1`` bytes keeps the same error message
    while bounding memory use.
    """

    cap = config.MAX_UPLOAD_BYTES if limit is None else limit
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(min(1024 * 1024, cap + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > cap:
            raise FileAccessError(
                f"文件过大（超过 {cap / 1024 / 1024:.0f} MB），上限 "
                f"{cap / 1024 / 1024:.0f} MB"
            )
    return b"".join(chunks)

def image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Read (width, height) from the image header without decoding pixels.

    Supports PNG/JPEG/BMP/WebP (the allowed upload types). Returns None
    when the header is unrecognised or truncated; the existing decode
    check downstream then rejects the file as before.
    """

    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        return width, height
    if len(data) >= 26 and data[:2] == b"BM":
        width, height = struct.unpack("<ii", data[18:26])
        return abs(width), abs(height)
    if len(data) >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X" and len(data) >= 30:
            width = int.from_bytes(data[24:27], "little") + 1
            height = int.from_bytes(data[27:30], "little") + 1
            return width, height
        if chunk == b"VP8L" and len(data) >= 25:
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if chunk == b"VP8 " and len(data) >= 30:
            width = struct.unpack("<H", data[26:28])[0] & 0x3FFF
            height = struct.unpack("<H", data[28:30])[0] & 0x3FFF
            return width, height
        return None
    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        pos = 2
        while pos + 9 < len(data):
            if data[pos] != 0xFF:
                return None
            marker = data[pos + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                pos += 2
                continue
            seg_len = struct.unpack(">H", data[pos + 2 : pos + 4])[0]
            if seg_len < 2:
                return None
            # SOF0-SOF15 except DHT(0xC4), JPG(0xC8), DAC(0xCC)
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                height, width = struct.unpack(">HH", data[pos + 5 : pos + 9])
                return width, height
            pos += 2 + seg_len
    return None


def check_image_pixels(data: bytes, limit: int | None = None) -> None:
    """Reject images whose decoded bitmap would exceed the pixel cap."""

    cap = config.MAX_IMAGE_PIXELS if limit is None else limit
    dims = image_dimensions(data)
    if dims is not None and dims[0] * dims[1] > cap:
        raise FileAccessError(
            f"图片尺寸过大（{dims[0]}x{dims[1]}），上限 {cap // 1_000_000} 百万像素"
        )


def save_upload(data: bytes, filename: str | None, directory: Path) -> Path:
    """Store an uploaded image under ``directory`` with a fresh UUID name."""

    suffix = Path(filename or "").suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        raise FileAccessError(
            f"不支持的文件类型 {suffix or '(无扩展名)'}，允许："
            + ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        )
    if not data:
        raise FileAccessError("上传内容为空")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise FileAccessError(
            f"文件过大（{len(data) / 1024 / 1024:.1f} MB），上限 "
            f"{config.MAX_UPLOAD_BYTES / 1024 / 1024:.0f} MB"
        )
    check_image_pixels(data)

    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{uuid.uuid4().hex}{suffix}"
    target.write_bytes(data)
    return target


def url_for(path: Path | str) -> str | None:
    """Public ``/uploads/...`` URL for a file stored under the upload root."""

    candidate = Path(path).resolve()
    if not _within(candidate, config.UPLOAD_DIR):
        return None
    return "/uploads/" + candidate.relative_to(config.UPLOAD_DIR).as_posix()


def resolve_reference_path(reference: str, root: Path | None = None) -> Path:
    """Validate a client supplied SKU reference image name.

    The value is stored on the SKU row and later joined onto the reference
    directory to copy (duplicate) or delete the file, so an unchecked
    ``../../…`` or absolute path would turn those endpoints into arbitrary
    file read/delete. Only an existing image inside the reference directory
    (demo references live in a ``demo/`` subfolder) is accepted.
    """

    if not reference:
        raise FileAccessError("缺少 reference_image")
    path = safe_join(root if root is not None else config.REFERENCE_DIR, reference)
    if path.suffix.lower() not in config.ALLOWED_EXTENSIONS:
        raise FileAccessError(f"不支持的图片类型：{path.suffix}")
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return path


def resolve_image_path(raw: str, roots: tuple[Path, ...] | None = None) -> Path:
    """Validate a client supplied image path before reading it.

    The reference project read whatever path the browser sent, which lets any
    caller make the server decode arbitrary files. Only images inside the
    upload dataset directories are accepted here.
    """

    if not raw:
        raise FileAccessError("缺少 image_path")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise FileAccessError("image_path 必须是绝对路径（使用上传接口返回的 filepath）")
    resolved = path.resolve()

    allowed = roots if roots is not None else (config.UPLOAD_DIR, config.DATASET_IMAGES)
    if not any(_within(resolved, root) for root in allowed):
        raise FileAccessError("image_path 必须位于上传目录或数据集目录内")
    if not resolved.is_file():
        raise FileNotFoundError(str(resolved))
    if resolved.suffix.lower() not in config.ALLOWED_EXTENSIONS:
        raise FileAccessError(f"不支持的图片类型：{resolved.suffix}")
    return resolved
