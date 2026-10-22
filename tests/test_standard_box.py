import unittest

from color_classifier import standard_box_grade_gaps, validate_sample_band_rois
from sample_roi_editor import default_standard_roi

REFERENCES = [
    {"label": "2", "value": 2.0, "pair_delta_e": 8.5},
    {"label": "1", "value": 1.0, "pair_delta_e": 15.8},
    {"label": "3", "value": 3.0, "pair_delta_e": 3.0},
]


class StandardBoxGradeGapsTests(unittest.TestCase):
    def test_one_row_per_grade_lowest_first_with_signed_gaps(self):
        rows = standard_box_grade_gaps({"upper_delta_e": 9.0, "lower_delta_e": 2.0}, REFERENCES)
        self.assertEqual([row["label"] for row in rows], ["1", "2", "3"])
        self.assertAlmostEqual(rows[0]["a_gap"], 9.0 - 15.8)
        self.assertAlmostEqual(rows[1]["a_gap"], 0.5)
        self.assertAlmostEqual(rows[2]["b_gap"], -1.0)

    def test_marks_exactly_one_closest_grade_per_region(self):
        rows = standard_box_grade_gaps({"upper_delta_e": 9.0, "lower_delta_e": 2.0}, REFERENCES)
        self.assertEqual([row["label"] for row in rows if row["a_gap_closest"]], ["2"])
        self.assertEqual([row["label"] for row in rows if row["b_gap_closest"]], ["3"])


class DefaultStandardRoiTests(unittest.TestCase):
    def test_new_s_box_never_overlaps_the_sample_boxes(self):
        layouts = [
            {"upper": (0.35, 0.38, 0.65, 0.48), "lower": (0.35, 0.52, 0.65, 0.62)},
            {"upper": (0.0, 0.0, 0.2, 0.2), "lower": (0.8, 0.0, 1.0, 0.2)},  # top corners taken
        ]
        for rois in layouts:
            with self.subTest(rois=rois):
                validate_sample_band_rois({**rois, "standard": default_standard_roi(rois)})


if __name__ == "__main__":
    unittest.main()
