import unittest

from shelf_detector.analysis import analyze, assign_layers, group_rows
from shelf_detector.config import AnalysisConfig
from shelf_detector.models import Detection


def box(sku_id: str, x: int, y: int, w: int = 100, h: int = 150) -> Detection:
    return Detection(sku_id, sku_id.upper(), x, y, w, h, 0.9)


def grid(rows, cols, step_x=120, step_y=170, w=100, h=150):
    """Rectangular shelf with one contiguous block of SKUs per row.

    Each row is ``A A B B ...`` — the way a merchandised shelf actually looks.
    """

    layout = [
        ["sku-a"] * (cols // 2 + cols % 2) + ["sku-b"] * (cols // 2)
        for _ in range(rows)
    ]
    return [
        box(sku, col * step_x, row * step_y, w, h)
        for row, ids in enumerate(layout)
        for col, sku in enumerate(ids)
    ]


class RowGroupingTest(unittest.TestCase):
    def test_two_aligned_rows(self) -> None:
        rows = group_rows(grid(2, 3))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(len(row), 3)
            xs = [item.x for item in row]
            self.assertEqual(xs, sorted(xs))

    def test_tilt_within_tolerance_stays_one_row(self) -> None:
        detections = [box("a", 0, 0), box("a", 120, 6), box("a", 240, 12)]
        self.assertEqual(len(group_rows(detections)), 1)

    def test_small_gap_splits_rows(self) -> None:
        # An 80px vertical offset is beyond the 0.6 * median height tolerance of
        # a 100px product, so it must be treated as a second shelf.
        detections = [box("a", 0, 0, h=100), box("a", 120, 80, h=100)]
        self.assertEqual(len(group_rows(detections)), 2)

    def test_layers_are_one_based_from_the_top(self) -> None:
        detections = grid(2, 2)
        rows = group_rows(detections)
        assign_layers(rows)
        self.assertEqual({item.row for item in detections}, {1, 2})
        self.assertEqual({item.layer for item in detections}, {1, 2})
        top = [item for item in detections if item.y == 0]
        self.assertTrue(all(item.layer == 1 for item in top))

    def test_empty_input(self) -> None:
        self.assertEqual(group_rows([]), [])
        assign_layers([])


class StockoutTest(unittest.TestCase):
    def test_tight_row_has_no_stockout(self) -> None:
        result = analyze(grid(1, 3), (600, 400))
        self.assertEqual(result.dimensions["stockout"].issues, [])

    def test_gap_counts_missing_facings(self) -> None:
        detections = [box("a", 0, 0), box("a", 300, 0)]
        dimension = analyze(detections, (600, 400)).dimensions["stockout"]
        self.assertEqual(len(dimension.issues), 1)
        issue = dimension.issues[0]
        self.assertEqual(issue["type"], "stockout")
        self.assertEqual(issue["row"], 1)
        self.assertEqual(issue["estimated_missing_facings"], 2)
        self.assertLess(dimension.score, 100)

    def test_gap_is_measured_relative_to_product_width(self) -> None:
        # Same layout at two resolutions: both must flag exactly one stockout.
        small = [box("a", 0, 0, w=50, h=75), box("a", 150, 0, w=50, h=75)]
        large = [box("a", 0, 0, w=200, h=300), box("a", 600, 0, w=200, h=300)]
        for detections in (small, large):
            result = analyze(detections, (2000, 2000))
            self.assertEqual(len(result.dimensions["stockout"].issues), 1)


class FacingTest(unittest.TestCase):
    def test_matching_aspect_is_clean(self) -> None:
        result = analyze(grid(1, 3), (600, 400), expected_aspect={"sku-a": 100 / 150})
        facing = result.dimensions["facing"]
        self.assertEqual([item for item in facing.issues if item["sku_id"] == "sku-a"], [])
        self.assertEqual(facing.score, 100.0)

    def test_wrong_aspect_is_flagged_against_the_reference(self) -> None:
        detections = [box("sku-a", 0, 0, w=100, h=300)]
        dimension = analyze(
            detections, (400, 400), expected_aspect={"sku-a": 100 / 150}
        ).dimensions["facing"]
        self.assertEqual(len(dimension.issues), 1)
        self.assertEqual(dimension.issues[0]["sku_id"], "sku-a")
        self.assertAlmostEqual(dimension.issues[0]["actual_aspect"], 0.333, places=3)

    def test_falls_back_to_the_median_aspect(self) -> None:
        detections = [
            box("sku-a", 0, 0),
            box("sku-a", 120, 0),
            box("sku-b", 300, 0, w=200, h=100),
        ]
        dimension = analyze(detections, (800, 400)).dimensions["facing"]
        # The median aspect comes from the two sku-a boxes; sku-b is the outlier.
        self.assertEqual({issue["sku_id"] for issue in dimension.issues}, {"sku-b"})


class NeatnessTest(unittest.TestCase):
    def test_aligned_row_is_clean(self) -> None:
        self.assertEqual(analyze(grid(2, 3), (600, 400)).dimensions["neatness"].issues, [])

    def test_misaligned_row_is_flagged(self) -> None:
        detections = [box("a", 0, 0), box("a", 120, 70), box("a", 240, 0)]
        issues = analyze(detections, (600, 400)).dimensions["neatness"].issues
        self.assertEqual([issue["type"] for issue in issues], ["alignment"])

    def test_uneven_spacing_is_flagged(self) -> None:
        detections = [box("a", 0, 0), box("a", 110, 0), box("a", 300, 0)]
        issues = analyze(detections, (600, 400)).dimensions["neatness"].issues
        self.assertIn("spacing", {issue["type"] for issue in issues})

    def test_mismatched_heights_are_flagged(self) -> None:
        detections = [box("a", 0, 0), box("a", 120, 0, h=220), box("a", 240, 0)]
        issues = analyze(detections, (600, 400)).dimensions["neatness"].issues
        self.assertIn("height", {issue["type"] for issue in issues})


class MisplaceTest(unittest.TestCase):
    def test_contiguous_blocks_are_clean(self) -> None:
        self.assertEqual(analyze(grid(2, 3), (600, 400)).dimensions["misplace"].issues, [])

    def test_sku_on_two_shelves_is_not_a_misplacement(self) -> None:
        detections = grid(2, 3)
        result = analyze(detections, (600, 400))
        self.assertEqual(result.dimensions["misplace"].issues, [])
        self.assertEqual(result.row_count, 2)

    def test_interleaved_sku_is_flagged(self) -> None:
        detections = [
            box("a", 0, 0),
            box("a", 120, 0),
            box("b", 240, 0),
            box("a", 360, 0),
        ]
        dimension = analyze(detections, (800, 400)).dimensions["misplace"]
        self.assertEqual(len(dimension.issues), 1)
        issue = dimension.issues[0]
        self.assertEqual(issue["sku_id"], "a")
        self.assertEqual(issue["blocks"], 2)
        self.assertEqual(issue["facings"], 3)
        self.assertLess(dimension.score, 100)

    def test_single_facing_is_never_flagged(self) -> None:
        self.assertEqual(
            analyze([box("a", 0, 0)], (1200, 800)).dimensions["misplace"].issues, []
        )


class ScoreTest(unittest.TestCase):
    def test_perfect_shelf_scores_100(self) -> None:
        result = analyze(grid(2, 3), (600, 400))
        self.assertEqual(result.total_score, 100.0)
        self.assertEqual(result.grade, "A")
        self.assertEqual(result.row_count, 2)
        self.assertEqual(result.layer_count, 2)
        self.assertEqual(result.warnings, [])

    def test_resolution_independent(self) -> None:
        # The same shelf photographed at 2x must score identically.
        small = analyze(grid(2, 3, step_x=120, step_y=170), (600, 400))
        large = analyze(
            grid(2, 3, step_x=360, step_y=510, w=300, h=450), (1800, 1200)
        )
        self.assertAlmostEqual(small.total_score, large.total_score, places=6)
        self.assertEqual(small.row_count, large.row_count)

    def test_grades(self) -> None:
        # One interleaved SKU costs 10 points of the misplace dimension (0.2 weight).
        detections = [box("a", 0, 0), box("b", 120, 0), box("a", 240, 0)]
        result = analyze(detections, (600, 400))
        self.assertEqual(result.total_score, 98.0)
        self.assertEqual(result.grade, "A")

    def test_weights_are_normalised(self) -> None:
        with self.assertRaises(ValueError):
            AnalysisConfig(weights=(0.5, 0.5, 0.5, 0.5))

    def test_few_detections_warn(self) -> None:
        result = analyze([box("a", 0, 0)], (400, 400))
        self.assertTrue(any("fewer than three" in item for item in result.warnings))

    def test_summary_shares_sum_to_one(self) -> None:
        result = analyze(grid(2, 3), (600, 400))
        total = sum(item.count for item in result.sku_summary)
        self.assertEqual(total, 6)
        self.assertAlmostEqual(sum(item.share for item in result.sku_summary), 1.0)

    def test_empty_detections_do_not_crash(self) -> None:
        result = analyze([], (400, 400))
        self.assertEqual(result.row_count, 0)
        self.assertEqual(result.sku_summary, [])

    def test_to_dict_roundtrip(self) -> None:
        payload = analyze(grid(2, 3), (600, 400)).to_dict()
        self.assertEqual(payload["grade"], "A")
        self.assertEqual(payload["row_count"], 2)
        self.assertEqual(
            set(payload["dimensions"]), {"facing", "stockout", "neatness", "misplace"}
        )
        self.assertEqual(len(payload["sku_summary"]), 2)


if __name__ == "__main__":
    unittest.main()
