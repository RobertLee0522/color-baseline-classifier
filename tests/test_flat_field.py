import tempfile
import unittest
from pathlib import Path

import numpy as np

from camera_source import (
    AravisCamera,
    apply_flat_field,
    build_flat_field,
    flat_field_gain_map,
    load_flat_field,
    restore_flat_field,
    save_flat_field,
)

WIDTH, HEIGHT = 320, 240


def shaded(level: float = 160.0, tint=(1.0, 1.0, 1.0)) -> np.ndarray:
    """A uniform card under light that is brightest in the centre and falls off to the sides."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    falloff = 1.0 - 0.35 * (((x - WIDTH / 2) / (WIDTH / 2)) ** 2 + ((y - HEIGHT / 2) / (HEIGHT / 2)) ** 2) / 2
    image = np.stack([level * falloff * channel for channel in tint], axis=2)
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


class BuildFlatFieldTests(unittest.TestCase):
    def test_corrected_card_is_even_and_centre_keeps_its_level(self):
        card = shaded()
        flat = build_flat_field([card] * 4)
        corrected = apply_flat_field(card, flat_field_gain_map(flat, WIDTH, HEIGHT))
        inner = corrected[20:-20, 20:-20].astype(float)
        self.assertLess(inner.max() - inner.min(), 6)
        self.assertAlmostEqual(float(corrected[HEIGHT // 2, WIDTH // 2, 0]), float(card[HEIGHT // 2, WIDTH // 2, 0]), delta=2)
        self.assertGreater(card[HEIGHT // 2, WIDTH // 2, 0] - card[HEIGHT // 2, 10, 0], 15)  # it really was uneven

    def test_colour_shading_is_corrected_per_channel(self):
        card = shaded(tint=(0.8, 1.0, 1.2))
        flat = build_flat_field([card])
        corrected = apply_flat_field(card, flat_field_gain_map(flat, WIDTH, HEIGHT)).astype(float)
        centre = corrected[HEIGHT // 2, WIDTH // 2]
        edge = corrected[HEIGHT // 2, 30]
        np.testing.assert_allclose(edge, centre, atol=4)

    def test_over_exposed_reference_is_refused(self):
        with self.assertRaisesRegex(ValueError, "過曝"):
            build_flat_field([np.full((HEIGHT, WIDTH, 3), 255, np.uint8)])

    def test_dark_reference_is_refused(self):
        with self.assertRaisesRegex(ValueError, "太暗"):
            build_flat_field([np.full((HEIGHT, WIDTH, 3), 10, np.uint8)])

    def test_card_not_covering_the_view_lowers_coverage(self):
        card = shaded()
        card[:, : WIDTH // 3] = 5
        self.assertLess(build_flat_field([card]).coverage, 0.8)
        self.assertGreater(build_flat_field([shaded()]).coverage, 0.95)


class FlatFieldFileTests(unittest.TestCase):
    def test_save_and_load_round_trip(self):
        flat = build_flat_field([shaded()])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flat_field.npz"
            save_flat_field(path, flat)
            self.assertTrue(path.exists())
            loaded = load_flat_field(path)
        np.testing.assert_allclose(loaded.gain, flat.gain)
        self.assertEqual(loaded.frame_size, (WIDTH, HEIGHT))
        self.assertEqual(loaded.created_at, flat.created_at)

    def test_restore_only_when_switched_on(self):
        flat = build_flat_field([shaded()])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flat_field.npz"
            save_flat_field(path, flat)
            camera_off = AravisCamera({"flat_field": False})
            self.assertIsNone(restore_flat_field(camera_off, path))
            self.assertIsNone(camera_off.flat_field)
            camera_on = AravisCamera({"flat_field": True})
            self.assertIsNone(restore_flat_field(camera_on, path))
            self.assertIsNotNone(camera_on.flat_field)
            missing = AravisCamera({"flat_field": True})
            self.assertIsNotNone(restore_flat_field(missing, Path(tmp) / "missing.npz"))
            self.assertIsNone(missing.flat_field)


if __name__ == "__main__":
    unittest.main()
