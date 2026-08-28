import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from color_classifier import write_image
from result_recorder import _unique_folder, save_classification_record


class UniqueFolderTests(unittest.TestCase):
    def test_returns_base_name_when_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = _unique_folder(root, "ABC_20260826_095201")
            self.assertEqual(folder, root / "ABC_20260826_095201")

    def test_adds_suffix_when_taken(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ABC_20260826_095201").mkdir()
            folder = _unique_folder(root, "ABC_20260826_095201")
            self.assertEqual(folder, root / "ABC_20260826_095201_2")

    def test_keeps_incrementing_past_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ABC_1").mkdir()
            (root / "ABC_1_2").mkdir()
            folder = _unique_folder(root, "ABC_1")
            self.assertEqual(folder, root / "ABC_1_3")


class SaveClassificationRecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.image_path = root / "ABC.png"
        write_image(self.image_path, np.zeros((40, 60, 3), dtype=np.uint8))
        self.output_root = root / "test_records"
        self.result = {
            "grade": "1-2",
            "sample_delta_e": 1.85,
            "standard_delta_e": 1.8,
            "confidence": "high",
            "weak_boundary": False,
            "out_of_range": None,
            "blocks": [
                {"position": "upper", "roi": (0.1, 0.1, 0.4, 0.4)},
                {"position": "lower", "roi": (0.6, 0.6, 0.9, 0.9)},
            ],
            "band_comparison": {},
        }
        self.database_path = root / "color_database.json"

    def _save(self):
        return save_classification_record(
            self.image_path, self.result,
            self.database_path, "manual", self.output_root,
        )

    def test_creates_all_expected_files(self):
        folder = self._save()
        self.assertTrue((folder / "original.png").exists())
        self.assertTrue((folder / "annotated.png").exists())
        self.assertTrue((folder / "result.json").exists())
        self.assertTrue((folder / "summary.txt").exists())

    def test_original_copy_matches_source_bytes(self):
        folder = self._save()
        self.assertEqual((folder / "original.png").read_bytes(), self.image_path.read_bytes())

    def test_result_json_has_expected_shape(self):
        folder = self._save()
        record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(record["source_image"], "ABC.png")
        self.assertEqual(record["roi_source"], "manual")
        self.assertEqual(record["classification"]["grade"], "1-2")
        self.assertIn("saved_at", record)

    def test_summary_mentions_grade(self):
        folder = self._save()
        summary = (folder / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("色段：1-2", summary)

    def test_scale_image_is_saved_as_segment_png_when_given(self):
        scale_image = Image.new("RGB", (20, 10), color=(10, 20, 30))
        folder = save_classification_record(
            self.image_path, self.result,
            self.database_path, "manual", self.output_root,
            scale_image=scale_image,
        )
        segment_path = folder / "segment.png"
        self.assertTrue(segment_path.exists())
        with Image.open(segment_path) as saved:
            self.assertEqual(saved.size, (20, 10))

    def test_no_segment_png_when_scale_image_omitted(self):
        folder = self._save()
        self.assertFalse((folder / "segment.png").exists())

    def test_repeated_save_does_not_overwrite(self):
        folder_one = self._save()
        folder_two = self._save()
        self.assertNotEqual(folder_one, folder_two)
        self.assertTrue(folder_one.exists())
        self.assertTrue(folder_two.exists())

    def test_failure_partway_through_leaves_no_partial_folder(self):
        # Missing "blocks" makes render_annotated_preview raise KeyError after
        # the folder (and original.<ext>) have already been written.
        broken_result = dict(self.result)
        del broken_result["blocks"]
        with self.assertRaises(KeyError):
            save_classification_record(
                self.image_path, broken_result,
                self.database_path, "manual", self.output_root,
            )
        if self.output_root.exists():
            self.assertEqual(list(self.output_root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
