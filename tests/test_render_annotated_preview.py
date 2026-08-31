import unittest

import numpy as np

from color_classifier import render_annotated_preview


class RenderAnnotatedPreviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((200, 200, 3), dtype=np.uint8)
        self.result = {
            "blocks": [
                {"position": "upper", "roi": (0.05, 0.05, 0.35, 0.35)},
                {"position": "lower", "roi": (0.55, 0.55, 0.9, 0.9)},
            ],
            "band_comparison": {},
        }

    def test_draws_upper_block_in_green(self):
        canvas = render_annotated_preview(self.image, self.result)
        self.assertEqual(tuple(canvas[10, 10]), (106, 184, 32))

    def test_draws_lower_block_in_orange(self):
        canvas = render_annotated_preview(self.image, self.result)
        self.assertEqual(tuple(canvas[110, 110]), (39, 139, 229))

    def test_draws_standard_reference_when_present(self):
        self.result["band_comparison"] = {
            "standard_reference": {"block": {"position": "standard", "roi": (0.6, 0.05, 0.95, 0.15)}}
        }
        canvas = render_annotated_preview(self.image, self.result)
        self.assertEqual(tuple(canvas[10, 120]), (240, 123, 63))

    def test_does_not_mutate_the_input_image(self):
        original = self.image.copy()
        render_annotated_preview(self.image, self.result)
        self.assertTrue(np.array_equal(self.image, original))


if __name__ == "__main__":
    unittest.main()
