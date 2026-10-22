import json
import unittest
from pathlib import Path

from color_classifier import classify_frame, classify_image, read_image
from sample_roi_editor import MIN_ROI_SIZE, drag_roi, hit_test_rois

ROOT = Path(__file__).resolve().parent.parent
ROIS = {"upper": (0.35, 0.38, 0.65, 0.48), "lower": (0.35, 0.52, 0.65, 0.62)}


def to_screen(box):
    """A 1000 x 1000 picture placed at (10, 20) on screen."""
    return (10 + box[0] * 1000, 20 + box[1] * 1000, 10 + box[2] * 1000, 20 + box[3] * 1000)


class HitTestTests(unittest.TestCase):
    def test_inside_a_box_moves_it(self):
        self.assertEqual(hit_test_rois(ROIS, 510, 450, to_screen), ("upper", "move", None))

    def test_near_a_corner_resizes_it(self):
        self.assertEqual(hit_test_rois(ROIS, 663, 643, to_screen), ("lower", "resize", "se"))

    def test_outside_every_box_grabs_nothing(self):
        self.assertEqual(hit_test_rois(ROIS, 100, 100, to_screen), (None, None, None))


class DragRoiTests(unittest.TestCase):
    def test_move_keeps_the_size(self):
        moved = drag_roi(ROIS["upper"], "move", None, 0.1, -0.05)
        for actual, expected in zip(moved, (0.45, 0.33, 0.75, 0.43)):
            self.assertAlmostEqual(actual, expected)

    def test_move_stops_at_the_image_edge(self):
        moved = drag_roi(ROIS["upper"], "move", None, 0.9, 0)
        self.assertAlmostEqual(moved[2], 1.0)
        self.assertAlmostEqual(moved[2] - moved[0], 0.3)

    def test_corner_resize_never_collapses_the_box(self):
        resized = drag_roi(ROIS["upper"], "resize", "se", -0.9, -0.9)
        self.assertAlmostEqual(resized[2] - resized[0], MIN_ROI_SIZE)
        self.assertAlmostEqual(resized[3] - resized[1], MIN_ROI_SIZE)
        self.assertEqual(resized[:2], ROIS["upper"][:2])


class ClassifyFrameTests(unittest.TestCase):
    def test_in_memory_frame_grades_exactly_like_the_file(self):
        database_path = ROOT / "color_database.json"
        if not database_path.exists():
            self.skipTest("color_database.json not built")
        image_path = ROOT / "goldenbaseline" / "3.png"
        from_file = classify_image(image_path, database_path, ROIS)
        database = json.loads(database_path.read_text(encoding="utf-8"))
        from_memory = classify_frame(read_image(image_path), database, ROIS, str(image_path))
        self.assertEqual(from_file, from_memory)


if __name__ == "__main__":
    unittest.main()
