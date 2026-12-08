import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from color_classifier import ROI_CONFIG_FILENAME, read_image
from site_calibration import (
    build_site_database,
    captured_labels,
    load_site_state,
    measured_pair_delta_e,
    save_site_state,
    save_standard_capture,
    scale_inversions,
    scale_problems,
    site_database_in_use,
    standard_labels,
)

ROOT = Path(__file__).resolve().parent.parent
FACTORY = ROOT / "goldenbaseline"
BOXES = {"upper": (0.35, 0.38, 0.65, 0.48), "lower": (0.35, 0.52, 0.65, 0.62)}


class StandardLabelsTests(unittest.TestCase):
    def test_follows_the_factory_set_in_grade_order(self):
        self.assertEqual(standard_labels(FACTORY), ["1", "1-2", "2", "2-3", "3", "3-4", "4", "4-5", "5"])


class SaveStandardCaptureTests(unittest.TestCase):
    def test_writes_photo_and_boxes_and_keeps_other_entries(self):
        image = np.full((40, 60, 3), 90, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site"
            save_standard_capture(image, "1", BOXES, site)
            other = {"upper": (0.1, 0.1, 0.3, 0.2), "lower": (0.1, 0.5, 0.3, 0.6), "standard": (0.7, 0.7, 0.8, 0.8)}
            path = save_standard_capture(image, "3-4", other, site)
            config = json.loads((site / ROI_CONFIG_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(path.name, "3-4.png")
            self.assertTrue(np.array_equal(read_image(path), image))
            self.assertEqual(set(config["images"]), {"1.png", "3-4.png"})
            self.assertEqual(set(config["images"]["3-4.png"]), {"upper", "lower"})  # S box is not part of a standard
            self.assertEqual(captured_labels(site), {"1", "3-4"})

    def test_rejects_a_non_grade_name_and_overlapping_boxes(self):
        image = np.zeros((10, 10, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_standard_capture(image, "../evil", BOXES, Path(tmp))
            with self.assertRaises(ValueError):
                save_standard_capture(image, "2", {"upper": (0.1, 0.1, 0.5, 0.5), "lower": (0.2, 0.2, 0.6, 0.6)}, Path(tmp))


class BuildSiteDatabaseTests(unittest.TestCase):
    def test_factory_photos_rebuilt_as_a_site_set_give_the_same_scale(self):
        factory_database = ROOT / "color_database.json"
        if not factory_database.exists():
            self.skipTest("color_database.json not built")
        factory = json.loads(factory_database.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site"
            site.mkdir()
            for label in standard_labels(FACTORY):
                shutil.copy(FACTORY / f"{label}.png", site / f"{label}.png")
            shutil.copy(FACTORY / ROI_CONFIG_FILENAME, site / ROI_CONFIG_FILENAME)
            database = build_site_database(site, Path(tmp) / "site_db.json", factory_database)
            self.assertAlmostEqual(measured_pair_delta_e(site, "3"), next(
                r["pair_delta_e"] for r in factory["references"] if r["label"] == "3"), places=3)
        site_scale = {r["label"]: (r["pair_delta_e"], r["split_score"]) for r in database["references"]}
        factory_scale = {r["label"]: (r["pair_delta_e"], r["split_score"]) for r in factory["references"]}
        self.assertEqual(site_scale, factory_scale)
        # The factory set itself has 3 vs 3-4 out of order; the same photos add nothing new.
        self.assertEqual(scale_inversions(database), scale_inversions(factory))
        self.assertEqual(scale_problems(database, factory), [])

    def test_split_scores_come_from_the_factory_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site"
            image = read_image(FACTORY / "3.png")
            save_standard_capture(image, "3", BOXES, site)
            factory_db = Path(tmp) / "factory.json"
            factory_db.write_text(json.dumps({"references": [{"label": "3", "split_score": 4.026}]}), encoding="utf-8")
            database = build_site_database(site, Path(tmp) / "site_db.json", factory_db)
        record = database["references"][0]
        self.assertEqual(record["split_score"], 4.026)
        self.assertIn("site_split_score", record)


class ScaleProblemsTests(unittest.TestCase):
    def test_flags_a_grade_whose_difference_does_not_shrink(self):
        database = {"references": [
            {"label": "1", "value": 1.0, "pair_delta_e": 10.0},
            {"label": "2", "value": 2.0, "pair_delta_e": 11.0},
            {"label": "3", "value": 3.0, "pair_delta_e": 3.0},
        ]}
        problems = scale_problems(database)
        self.assertEqual(len(problems), 1)
        self.assertIn("1（ΔE 10.00）→ 2（ΔE 11.00）", problems[0])

    def test_inversions_the_factory_set_already_has_are_not_reported(self):
        site = {"references": [
            {"label": "3", "value": 3.0, "pair_delta_e": 2.9},
            {"label": "3-4", "value": 3.5, "pair_delta_e": 3.2},
            {"label": "4", "value": 4.0, "pair_delta_e": 3.5},
        ]}
        factory = {"references": [
            {"label": "3", "value": 3.0, "pair_delta_e": 2.97},
            {"label": "3-4", "value": 3.5, "pair_delta_e": 3.33},
            {"label": "4", "value": 4.0, "pair_delta_e": 2.22},
        ]}
        problems = scale_problems(site, factory)
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("3-4"))


class SiteStateTests(unittest.TestCase):
    def test_site_standards_need_both_the_switch_and_the_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path, database_path = Path(tmp) / "state.json", Path(tmp) / "site_db.json"
            self.assertFalse(load_site_state(state_path)["use_site"])
            save_site_state({"use_site": True, "built_at": "2026-10-22 15:00"}, state_path)
            state = load_site_state(state_path)
            self.assertFalse(site_database_in_use(state, database_path))
            database_path.write_text("{}", encoding="utf-8")
            self.assertTrue(site_database_in_use(state, database_path))



class StandardRoiLayoutTests(unittest.TestCase):
    def test_side_by_side_boxes_are_accepted(self):
        from color_classifier import validate_block_rois

        boxes = {"upper": [0.54, 0.40, 0.61, 0.51], "lower": [0.39, 0.40, 0.47, 0.51]}
        self.assertEqual(validate_block_rois(boxes)["lower"], (0.39, 0.40, 0.47, 0.51))

    def test_overlapping_boxes_are_rejected(self):
        from color_classifier import validate_block_rois

        with self.assertRaises(ValueError):
            validate_block_rois({"upper": [0.1, 0.1, 0.5, 0.5], "lower": [0.4, 0.4, 0.8, 0.8]})


if __name__ == "__main__":
    unittest.main()
