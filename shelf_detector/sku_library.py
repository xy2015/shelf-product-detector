"""Load and validate SKU metadata plus reference product images."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from .models import Sku

METADATA_FILENAME = "skus.json"


class SkuLibraryError(ValueError):
    """Raised when the SKU metadata file or its reference images are invalid."""


class SkuLibrary:
    """In-memory SKU library backed by a JSON metadata file and image crops.

    Reference images are decoded once and cached: the old implementation called
    ``cv2.imread`` for every SKU on every image, which wasted ~4 ms per frame in
    single-image mode and far more during a batch run.
    """

    def __init__(self, skus: Sequence[Sku], root_dir: str):
        self.skus: list[Sku] = list(skus)
        self.root_dir = os.path.abspath(root_dir)
        self._cache: dict[str, np.ndarray] = {}
        self._validate_unique_ids()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, metadata_path: str) -> SkuLibrary:
        """Load ``skus.json`` from ``metadata_path``.

        Raises :class:`SkuLibraryError` with an actionable message when the file
        is missing, malformed, or declares the same SKU id twice.
        """

        if not os.path.isfile(metadata_path):
            raise SkuLibraryError(f"SKU metadata file not found: {metadata_path}")

        root_dir = os.path.dirname(os.path.abspath(metadata_path))
        try:
            with open(metadata_path, encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise SkuLibraryError(
                f"{metadata_path} is not valid JSON: {exc.msg} "
                f"(line {exc.lineno}, column {exc.colno})"
            ) from exc

        items = data.get("skus") if isinstance(data, dict) else data
        if not isinstance(items, list) or not items:
            raise SkuLibraryError(
                f"{metadata_path} must contain a non-empty 'skus' array"
            )

        skus: list[Sku] = []
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                raise SkuLibraryError(
                    f"{metadata_path}: entry #{index} must be an object, "
                    f"got {type(item).__name__}"
                )
            missing = {"id", "name", "reference"} - set(item)
            if missing:
                raise SkuLibraryError(
                    f"{metadata_path}: entry #{index} is missing "
                    f"{', '.join(sorted(missing))}"
                )
            try:
                threshold = float(item.get("threshold", 0.72))
            except (TypeError, ValueError) as exc:
                raise SkuLibraryError(
                    f"{metadata_path}: threshold of {item.get('id')!r} is not a number"
                ) from exc
            try:
                skus.append(
                    Sku(
                        sku_id=str(item["id"]),
                        name=str(item["name"]),
                        reference=str(item["reference"]),
                        threshold=threshold,
                        category=str(item.get("category", "")),
                        brand=str(item.get("brand", "")),
                    )
                )
            except ValueError as exc:
                raise SkuLibraryError(f"{metadata_path}: {exc}") from exc

        return cls(skus, root_dir)

    def _validate_unique_ids(self) -> None:
        seen: dict[str, int] = {}
        for sku in self.skus:
            seen[sku.sku_id] = seen.get(sku.sku_id, 0) + 1
        duplicates = [sku_id for sku_id, count in seen.items() if count > 1]
        if duplicates:
            raise SkuLibraryError(
                "duplicate SKU id(s) in metadata: " + ", ".join(sorted(duplicates))
            )

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        return len(self.skus)

    def __iter__(self) -> Iterable[Sku]:
        return iter(self.skus)

    def reference_path(self, sku: Sku) -> str:
        """Absolute, sandboxed path of a reference image.

        A reference that escapes the metadata directory is rejected instead of
        being silently read from an arbitrary location on disk.
        """

        path = os.path.abspath(os.path.join(self.root_dir, sku.reference))
        if os.path.commonpath([path, self.root_dir]) != self.root_dir:
            raise SkuLibraryError(
                f"reference of SKU {sku.sku_id!r} points outside the SKU "
                f"directory: {sku.reference}"
            )
        return path

    def reference_image(self, sku: Sku) -> np.ndarray:
        """Decoded BGR reference image, cached per SKU."""

        cached = self._cache.get(sku.sku_id)
        if cached is not None:
            return cached
        path = self.reference_path(sku)
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise SkuLibraryError(f"reference image not readable: {path}")
        self._cache[sku.sku_id] = image
        return image

    def expected_aspect(self, sku: Sku) -> float | None:
        """Front-facing width/height ratio taken from the reference crop."""

        try:
            image = self.reference_image(sku)
        except SkuLibraryError:
            return None
        if image.shape[0] == 0:
            return None
        return image.shape[1] / float(image.shape[0])

    def clear_cache(self) -> None:
        self._cache.clear()

    # -------------------------------------------------------------- validation
    def validate(self) -> list[str]:
        """Return human-readable problems; an empty list means "ready to use"."""

        problems: list[str] = []
        for sku in self.skus:
            try:
                path = self.reference_path(sku)
            except SkuLibraryError as exc:
                problems.append(str(exc))
                continue
            if not os.path.isfile(path):
                problems.append(
                    f"SKU {sku.sku_id}: reference image missing ({sku.reference})"
                )
                continue
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                problems.append(
                    f"SKU {sku.sku_id}: reference image not decodable ({sku.reference})"
                )
                continue
            if min(image.shape[:2]) < 8:
                problems.append(
                    f"SKU {sku.sku_id}: reference image too small "
                    f"({image.shape[1]}x{image.shape[0]})"
                )
            if float(image.std()) < 1.0:
                problems.append(
                    f"SKU {sku.sku_id}: reference image has no texture "
                    "(flat colour), normalised correlation will be unreliable"
                )
        return problems

    def describe(self) -> list[tuple[str, str, int, int]]:
        """``(sku_id, name, width, height)`` tuples, useful for CLI output."""

        rows: list[tuple[str, str, int, int]] = []
        for sku in self.skus:
            try:
                image = self.reference_image(sku)
            except SkuLibraryError:
                rows.append((sku.sku_id, sku.name, 0, 0))
                continue
            rows.append((sku.sku_id, sku.name, image.shape[1], image.shape[0]))
        return rows
