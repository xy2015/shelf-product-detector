import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from shelf_detector.demo_data import CARD_H, CARD_W, generate_demo
from shelf_detector.models import Sku
from shelf_detector.sku_library import SkuLibrary, SkuLibraryError


def write_library(directory: str, entries, name: str = "skus.json") -> str:
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"skus": entries}, handle, ensure_ascii=False)
    return path


def make_reference(directory: str, name: str = "ref.png", flat: bool = False) -> None:
    if flat:
        image = np.full((40, 30, 3), 128, np.uint8)
    else:
        rng = np.random.default_rng(0)
        image = rng.integers(0, 255, (40, 30, 3), dtype=np.uint8)
    cv2.imwrite(os.path.join(directory, name), image)


class LoadTest(unittest.TestCase):
    def test_loads_demo_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            library = SkuLibrary.load(paths["metadata"])
            self.assertEqual(len(library), 6)
            self.assertEqual([sku.sku_id for sku in library.skus][0], "sku-a")
            self.assertAlmostEqual(library.skus[0].threshold, 0.70)

    def test_accepts_a_bare_array(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            make_reference(tmp)
            path = os.path.join(tmp, "skus.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump([{"id": "a", "name": "A", "reference": "ref.png"}], handle)
            library = SkuLibrary.load(path)
            self.assertEqual(len(library), 1)
            self.assertAlmostEqual(library.skus[0].threshold, 0.72)

    def test_missing_file(self) -> None:
        with self.assertRaises(SkuLibraryError) as ctx:
            SkuLibrary.load(os.path.join(tempfile.gettempdir(), "nope-skus.json"))
        self.assertIn("not found", str(ctx.exception))

    def test_broken_json_reports_position(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "skus.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write('{"skus": [}')
            with self.assertRaises(SkuLibraryError) as ctx:
                SkuLibrary.load(path)
            self.assertIn("not valid JSON", str(ctx.exception))

    def test_empty_sku_array_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_library(tmp, [])
            with self.assertRaises(SkuLibraryError):
                SkuLibrary.load(path)

    def test_missing_field_is_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_library(tmp, [{"id": "a", "reference": "ref.png"}])
            with self.assertRaises(SkuLibraryError) as ctx:
                SkuLibrary.load(path)
            self.assertIn("name", str(ctx.exception))

    def test_entry_must_be_an_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_library(tmp, ["sku-a"])
            with self.assertRaises(SkuLibraryError):
                SkuLibrary.load(path)

    def test_duplicate_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            entries = [
                {"id": "a", "name": "A", "reference": "ref.png"},
                {"id": "a", "name": "A again", "reference": "ref.png"},
            ]
            path = write_library(tmp, entries)
            with self.assertRaises(SkuLibraryError) as ctx:
                SkuLibrary.load(path)
            self.assertIn("duplicate", str(ctx.exception))

    def test_threshold_out_of_range_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_library(
                tmp, [{"id": "a", "name": "A", "reference": "r.png", "threshold": 1.4}]
            )
            with self.assertRaises(SkuLibraryError):
                SkuLibrary.load(path)

    def test_non_numeric_threshold_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_library(
                tmp, [{"id": "a", "name": "A", "reference": "r.png", "threshold": "hi"}]
            )
            with self.assertRaises(SkuLibraryError) as ctx:
                SkuLibrary.load(path)
            self.assertIn("not a number", str(ctx.exception))


class ReferenceTest(unittest.TestCase):
    def test_reference_path_is_absolute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            make_reference(tmp)
            path = write_library(tmp, [{"id": "a", "name": "A", "reference": "ref.png"}])
            library = SkuLibrary.load(path)
            self.assertTrue(os.path.isabs(library.reference_path(library.skus[0])))

    def test_path_escape_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "skus")
            os.makedirs(nested)
            make_reference(tmp, "outside.png")
            path = write_library(
                nested, [{"id": "a", "name": "A", "reference": "../outside.png"}]
            )
            library = SkuLibrary.load(path)
            with self.assertRaises(SkuLibraryError) as ctx:
                library.reference_path(library.skus[0])
            self.assertIn("outside", str(ctx.exception))

    def test_image_is_decoded_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            make_reference(tmp)
            path = write_library(tmp, [{"id": "a", "name": "A", "reference": "ref.png"}])
            library = SkuLibrary.load(path)
            first = library.reference_image(library.skus[0])
            second = library.reference_image(library.skus[0])
            self.assertIs(first, second)
            library.clear_cache()
            third = library.reference_image(library.skus[0])
            self.assertIsNot(first, third)

    def test_unreadable_reference_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_library(
                tmp, [{"id": "a", "name": "A", "reference": "missing.png"}]
            )
            library = SkuLibrary.load(path)
            with self.assertRaises(SkuLibraryError):
                library.reference_image(library.skus[0])

    def test_expected_aspect_follows_the_crop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image = np.random.default_rng(1).integers(0, 255, (40, 20, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(tmp, "ref.png"), image)
            library = SkuLibrary(
                [Sku("a", "A", "ref.png")], tmp
            )
            self.assertAlmostEqual(library.expected_aspect(library.skus[0]), 0.5)

    def test_expected_aspect_is_none_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            library = SkuLibrary([Sku("a", "A", "missing.png")], tmp)
            self.assertIsNone(library.expected_aspect(library.skus[0]))


class ValidateTest(unittest.TestCase):
    def test_clean_library_has_no_problems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            self.assertEqual(SkuLibrary.load(paths["metadata"]).validate(), [])

    def test_missing_reference_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_library(tmp, [{"id": "a", "name": "A", "reference": "gone.png"}])
            problems = SkuLibrary.load(path).validate()
            self.assertEqual(len(problems), 1)
            self.assertIn("missing", problems[0])

    def test_flat_reference_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            make_reference(tmp, flat=True)
            path = write_library(tmp, [{"id": "a", "name": "A", "reference": "ref.png"}])
            problems = SkuLibrary.load(path).validate()
            self.assertTrue(any("no texture" in item for item in problems))

    def test_tiny_reference_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cv2.imwrite(os.path.join(tmp, "ref.png"), np.zeros((4, 4, 3), np.uint8))
            path = write_library(tmp, [{"id": "a", "name": "A", "reference": "ref.png"}])
            problems = SkuLibrary.load(path).validate()
            self.assertTrue(any("too small" in item for item in problems))

    def test_describe_reports_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_demo(tmp)
            rows = SkuLibrary.load(paths["metadata"]).describe()
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0][0], "sku-a")
            self.assertEqual((rows[0][2], rows[0][3]), (CARD_W, CARD_H))


if __name__ == "__main__":
    unittest.main()
