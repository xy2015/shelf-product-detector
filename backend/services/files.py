"""Filesystem helpers: safe uploads, path sandboxing and static URLs."""

from __future__ import annotations

import os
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
