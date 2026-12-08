import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import colour_correction  # noqa: E402
from color_classifier import classify_frame, lab_measurement, operator_hint  # noqa: E402
from colour_correction import (  # noqa: E402
    ColourCorrection,
    chart_reference,
    check_patches,
    corrected_lab,
    fit_colour_correction,
    load_colour_correction,
    patch_centres,
    restore_colour_correction,
    sample_patches,
    save_colour_correction,
    settings_drift,
    srgb_decode,
)


def srgb_encode(linear):
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


# A "camera" that mixes the channels and has its own tone curve.
CAMERA_MIX = np.array([[0.80, 0.15, 0.05], [0.10, 0.75, 0.15], [0.05, 0.25, 0.70]])
CAMERA_TONE = 1.3


def camera_values(true_linear_bgr):
    seen = (true_linear_bgr @ CAMERA_MIX.T) ** (1 / CAMERA_TONE)
    return np.round(srgb_encode(seen) * 255.0)


def chart_image(patch_values, pitch=60, margin=40, rotate=False):
    """A synthetic photo of the chart; returns it and the 4 corner-patch centres."""
    height, width = margin * 2 + pitch * 4, margin * 2 + pitch * 6
    image = np.full((height, width, 3), 20, np.uint8)
    for index, value in enumerate(patch_values):
        row, column = divmod(index, 6)
        x, y = margin + column * pitch, margin + row * pitch
        image[y + 6:y + pitch - 6, x + 6:x + pitch - 6] = np.clip(value, 0, 255)
    centre = lambda index: (margin + (index % 6) * pitch + pitch / 2 - 0.5, margin + (index // 6) * pitch + pitch / 2 - 0.5)
    corners = [centre(0), centre(5), centre(23), centre(18)]
    if rotate:
        image = cv2.rotate(image, cv2.ROTATE_180)
        corners = [(width - 1 - x, height - 1 - y) for x, y in corners]
    return image, corners


class FitTests(unittest.TestCase):
    def setUp(self):
        self.target_linear, self.target_lab = chart_reference()
        self.patches = camera_values(self.target_linear)

    def test_fit_recovers_colours_of_a_distorted_camera(self):
        correction = fit_colour_correction(self.patches, {"exposure_us": 10000.0, "gain": 0.0})
        self.assertGreater(correction.delta_e_before[0], 3.0)
        self.assertLess(correction.delta_e_after[0], 0.5)
        self.assertAlmostEqual(correction.exponent, CAMERA_TONE, places=2)
        self.assertEqual(correction.camera, {"exposure_us": 10000.0, "gain": 0.0})

    def test_corrected_lab_of_the_chart_matches_the_reference(self):
        correction = fit_colour_correction(self.patches)
        lab = corrected_lab(self.patches.astype(np.uint8), correction)
        self.assertLess(np.abs(lab - self.target_lab).max(), 1.5)

    def test_identity_correction_matches_the_uncorrected_lab(self):
        identity = ColourCorrection(np.eye(3), 1.0, "t", (0, 0), (0, 0), {})
        pixels = np.random.default_rng(1).integers(0, 256, (500, 3)).astype(np.uint8)
        expected = cv2.cvtColor(pixels.reshape(-1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        self.assertLess(np.abs(corrected_lab(pixels, identity) - expected).max(), 0.5)

    def test_over_exposed_white_is_refused(self):
        patches = self.patches.copy()
        patches[18] = 255
        with self.assertRaisesRegex(ValueError, "過曝"):
            check_patches(patches)

    def test_too_dark_chart_is_refused(self):
        with self.assertRaisesRegex(ValueError, "太暗"):
            check_patches(self.patches * 0.2)

    def test_wrong_corner_order_is_refused(self):
        with self.assertRaisesRegex(ValueError, "點錯"):
            check_patches(self.patches[::-1])

    def test_measured_reference_file_replaces_published_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chart.json"
            path.write_text(json.dumps({"lab": self.target_lab.tolist()}), encoding="utf-8")
            linear, lab = chart_reference(path)
            np.testing.assert_allclose(lab, self.target_lab)
            np.testing.assert_allclose(linear, self.target_linear, atol=1e-4)


class ChartPhotoTests(unittest.TestCase):
    def test_patch_centres_start_and_end_at_the_clicked_corners(self):
        corners = [(10, 20), (110, 20), (110, 80), (10, 80)]
        centres = patch_centres(corners)
        self.assertEqual(centres.shape, (24, 2))
        np.testing.assert_allclose(centres[0], (10, 20))
        np.testing.assert_allclose(centres[5], (110, 20))
        np.testing.assert_allclose(centres[18], (10, 80))
        np.testing.assert_allclose(centres[23], (110, 80))
        np.testing.assert_allclose(centres[1], (30, 20))

    def test_sampling_reads_every_patch(self):
        values = camera_values(chart_reference()[0])
        image, corners = chart_image(values)
        np.testing.assert_allclose(sample_patches(image, corners), values)

    def test_upside_down_chart_is_read_by_patch_not_position(self):
        values = camera_values(chart_reference()[0])
        image, corners = chart_image(values, rotate=True)
        np.testing.assert_allclose(sample_patches(image, corners), values)

    def test_corner_outside_the_picture_is_refused(self):
        image = np.zeros((100, 100, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "畫面外"):
            sample_patches(image, [(0, 0), (99, 0), (99, 99), (0, 99)])


class StorageAndStateTests(unittest.TestCase):
    def tearDown(self):
        colour_correction.set_active(None)

    def make(self):
        return fit_colour_correction(camera_values(chart_reference()[0]), {"exposure_us": 9000.0, "gain": 1.0, "balance_ratio": {"red": 1.5, "green": 1.0, "blue": 2.0}})

    def test_save_and_load_round_trip(self):
        correction = self.make()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "colour_correction.json"
            save_colour_correction(path, correction)
            loaded = load_colour_correction(path)
        np.testing.assert_allclose(loaded.matrix, correction.matrix, atol=1e-6)
        self.assertEqual(loaded.exponent, correction.exponent)
        self.assertEqual(loaded.camera, correction.camera)

    def test_restore_reports_a_missing_file_and_stays_off(self):
        with tempfile.TemporaryDirectory() as folder:
            problem = restore_colour_correction(True, Path(folder) / "missing.json")
        self.assertIn("找不到", problem)
        self.assertIsNone(colour_correction.active())

    def test_restore_when_switched_off_does_nothing(self):
        colour_correction.set_active(self.make())
        self.assertIsNone(restore_colour_correction(False, Path("/nonexistent")))
        self.assertIsNone(colour_correction.active())

    def test_settings_drift_names_what_changed(self):
        correction = self.make()
        same = {"exposure_us": 9050.0, "gain": 1.0, "balance_ratio": {"red": 1.5, "green": 1.0, "blue": 2.0}}
        self.assertEqual(settings_drift(correction, same), [])
        changed = {"exposure_us": 12000.0, "gain": 3.0, "balance_ratio": {"red": 1.8, "green": 1.0, "blue": 2.0}}
        self.assertEqual(settings_drift(correction, changed), ["曝光", "增益", "白平衡"])

    def test_lab_measurement_uses_the_active_correction(self):
        target_linear, target_lab = chart_reference()
        values = camera_values(target_linear)
        image = np.tile(values[14].astype(np.uint8), (40, 40, 1))  # the red patch
        before, _, _ = lab_measurement(image, (0, 0, 1, 1))
        colour_correction.set_active(fit_colour_correction(values))
        after, _, _ = lab_measurement(image, (0, 0, 1, 1))
        self.assertGreater(np.abs(before - target_lab[14]).max(), 3.0)
        self.assertLess(np.abs(after - target_lab[14]).max(), 1.5)

    def test_grading_warns_when_standards_used_another_correction(self):
        database = json.loads((Path(__file__).resolve().parents[1] / "color_database.json").read_text(encoding="utf-8"))
        database["colour_correction"] = None
        image = np.full((200, 200, 3), 128, np.uint8)
        image[100:] = 100
        rois = {"upper": (0.1, 0.1, 0.9, 0.4), "lower": (0.1, 0.6, 0.9, 0.9)}
        result = classify_frame(image, database, rois)
        self.assertFalse(result["correction_mismatch"])
        colour_correction.set_active(self.make())
        result = classify_frame(image, database, rois)
        self.assertTrue(result["correction_mismatch"])
        self.assertIn("色彩校正", operator_hint(result))


if __name__ == "__main__":
    unittest.main()
