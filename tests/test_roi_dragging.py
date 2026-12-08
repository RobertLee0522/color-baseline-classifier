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



class SymmetricBoxTests(unittest.TestCase):
    def test_mirror_reflects_across_the_centre_line(self):
        from sample_roi_editor import mirror_roi

        mirrored = mirror_roi((0.55, 0.4, 0.65, 0.5))
        for got, expected in zip(mirrored, (0.35, 0.4, 0.45, 0.5)):
            self.assertAlmostEqual(got, expected)

    def test_other_box_follows_the_anchor(self):
        from sample_roi_editor import is_symmetric, make_symmetric

        rois = {"upper": (0.55, 0.4, 0.65, 0.5), "lower": (0.1, 0.1, 0.2, 0.2), "standard": (0.8, 0.8, 0.9, 0.9)}
        result = make_symmetric(rois, "upper")
        self.assertTrue(is_symmetric(result))
        self.assertEqual(result["standard"], rois["standard"])
        self.assertEqual(make_symmetric(rois, "lower")["upper"][0], 0.8)

    def test_box_across_the_centre_cannot_be_mirrored(self):
        from sample_roi_editor import make_symmetric

        with self.assertRaises(ValueError):
            make_symmetric({"upper": (0.45, 0.4, 0.6, 0.5), "lower": (0.1, 0.1, 0.2, 0.2)}, "upper")


class CentreLineTests(unittest.TestCase):
    def test_live_picture_gets_a_vertical_centre_line(self):
        import numpy as np

        from camera_source import CENTRE_LINE_BGR, render_live_frame

        frame = np.full((200, 300, 3), 128, np.uint8)
        shown = render_live_frame(frame, {}, (300, 200), centre_line=True)
        self.assertEqual(tuple(shown[2, 150]), CENTRE_LINE_BGR)
        self.assertEqual(tuple(shown[2, 100]), (128, 128, 128))
        self.assertEqual(tuple(render_live_frame(frame, {}, (300, 200))[2, 150]), (128, 128, 128))


if __name__ == "__main__":
    unittest.main()
