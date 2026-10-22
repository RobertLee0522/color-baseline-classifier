import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from camera_source import (
    REFERENCE_COLOUR_TEMPERATURE,
    CameraError,
    balance_for_temperature,
    base_for_temperature,
    choose_pixel_format,
    colour_temperature_multipliers,
    frame_to_bgr,
    load_camera_config,
    render_live_frame,
    save_camera_config,
    save_capture,
)
from color_classifier import read_image

RED_BGR = (0, 0, 255)


def bayer_mosaic(pattern: str, size: int = 8) -> bytes:
    """A pure-red scene as the raw bytes a GenICam Bayer<pattern>8 camera would send."""
    layouts = {
        "RG": [["R", "G"], ["G", "B"]],
        "GR": [["G", "R"], ["B", "G"]],
        "GB": [["G", "B"], ["R", "G"]],
        "BG": [["B", "G"], ["G", "R"]],
    }
    layout = layouts[pattern]
    mosaic = np.zeros((size, size), np.uint8)
    for y in range(size):
        for x in range(size):
            mosaic[y, x] = 255 if layout[y % 2][x % 2] == "R" else 0
    return mosaic.tobytes()


class FrameToBgrTests(unittest.TestCase):
    def test_all_four_bayer_patterns_recover_the_true_colour(self):
        for pattern in ("RG", "GR", "GB", "BG"):
            with self.subTest(pattern=pattern):
                frame = frame_to_bgr(bayer_mosaic(pattern), 8, 8, f"Bayer{pattern}8")
                self.assertEqual(frame.shape, (8, 8, 3))
                centre = frame[3:5, 3:5].reshape(-1, 3).mean(axis=0)
                self.assertGreater(centre[2], 200)
                self.assertLess(centre[0], 50)
                self.assertLess(centre[1], 50)

    def test_rgb8_is_swapped_to_bgr(self):
        raw = np.tile(np.array([255, 0, 0], np.uint8), (4, 4, 1)).tobytes()  # red as RGB
        frame = frame_to_bgr(raw, 4, 4, "RGB8")
        self.assertEqual(tuple(frame[0, 0]), RED_BGR)

    def test_bgr8_is_passed_through(self):
        raw = np.tile(np.array(RED_BGR, np.uint8), (4, 4, 1)).tobytes()
        frame = frame_to_bgr(raw, 4, 4, "BGR8")
        self.assertEqual(tuple(frame[0, 0]), RED_BGR)

    def test_short_buffer_is_rejected(self):
        with self.assertRaises(CameraError):
            frame_to_bgr(b"\x00" * 10, 8, 8, "BayerRG8")

    def test_mono_is_not_usable_for_colour_grading(self):
        with self.assertRaises(CameraError):
            frame_to_bgr(b"\x00" * 64, 8, 8, "Mono8")


class ChoosePixelFormatTests(unittest.TestCase):
    def test_prefers_rgb_over_bayer(self):
        self.assertEqual(choose_pixel_format(["Mono8", "BayerRG8", "RGB8"]), "RGB8")

    def test_falls_back_to_bayer(self):
        self.assertEqual(choose_pixel_format(["Mono8", "Mono12", "BayerRG8"]), "BayerRG8")

    def test_explicit_request_wins_when_available(self):
        self.assertEqual(choose_pixel_format(["RGB8", "BayerRG8"], requested="BayerRG8"), "BayerRG8")

    def test_explicit_request_not_offered_is_an_error(self):
        with self.assertRaises(CameraError):
            choose_pixel_format(["RGB8"], requested="BayerRG8")

    def test_mono_only_camera_is_an_error(self):
        with self.assertRaises(CameraError):
            choose_pixel_format(["Mono8", "Mono12"])


class RenderLiveFrameTests(unittest.TestCase):
    ROIS = {"upper": (0.35, 0.38, 0.65, 0.48), "lower": (0.35, 0.52, 0.65, 0.62)}

    def test_downscales_to_fit_and_keeps_aspect(self):
        frame = np.zeros((1000, 2000, 3), np.uint8)
        shown = render_live_frame(frame, self.ROIS, (560, 420))
        self.assertEqual(shown.shape, (280, 560, 3))

    def test_never_upscales_a_small_frame(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        shown = render_live_frame(frame, self.ROIS, (560, 420))
        self.assertEqual(shown.shape, (100, 200, 3))

    def test_draws_boxes_without_touching_the_input(self):
        frame = np.full((400, 400, 3), 128, np.uint8)
        before = frame.copy()
        shown = render_live_frame(frame, self.ROIS, (400, 400))
        self.assertTrue(np.array_equal(frame, before))
        self.assertFalse(np.array_equal(shown, before))
        # the box edge of the upper block sits on x = 0.35 * 400
        self.assertFalse(np.array_equal(shown[int(0.43 * 400), int(0.35 * 400)], [128, 128, 128]))


class SaveCaptureTests(unittest.TestCase):
    def test_round_trips_losslessly_and_never_overwrites(self):
        frame = np.random.default_rng(0).integers(0, 255, (20, 30, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            first = save_capture(frame, Path(tmp) / "captures")
            second = save_capture(frame, Path(tmp) / "captures")
            self.assertNotEqual(first, second)
            self.assertTrue(first.name.startswith("capture_") and first.suffix == ".png")
            self.assertTrue(np.array_equal(read_image(first), frame))


class LoadCameraConfigTests(unittest.TestCase):
    def test_missing_file_gives_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_camera_config(Path(tmp) / "camera_config.json")
        self.assertIsNone(config["camera"])
        self.assertIsNone(config["exposure_us"])

    def test_known_keys_are_read_and_unknown_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera_config.json"
            path.write_text(json.dumps({"exposure_us": 8000, "gain": 3.5, "bogus": 1}), encoding="utf-8")
            config = load_camera_config(path)
        self.assertEqual(config["exposure_us"], 8000)
        self.assertEqual(config["gain"], 3.5)
        self.assertNotIn("bogus", config)

    def test_broken_file_gives_defaults_instead_of_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera_config.json"
            path.write_text("{not json", encoding="utf-8")
            config = load_camera_config(path)
        self.assertIsNone(config["camera"])


    def test_save_round_trips_and_keeps_only_known_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera_config.json"
            save_camera_config(path, {
                "exposure_us": 12000.0, "gain": 1.5, "bogus": 1,
                "balance_ratio": {"red": 1500, "green": 1024, "blue": 1900}, "colour_temperature_k": 4000,
            })
            config = load_camera_config(path)
            self.assertNotIn("bogus", json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(config["exposure_us"], 12000.0)
        self.assertEqual(config["balance_ratio"], {"red": 1500, "green": 1024, "blue": 1900})
        self.assertEqual(config["colour_temperature_k"], 4000)
        self.assertIsNone(config["camera"])


class ColourTemperatureTests(unittest.TestCase):
    BASE = {"red": 1000.0, "green": 1000.0, "blue": 1000.0}

    def test_reference_temperature_changes_nothing(self):
        for channel, multiplier in colour_temperature_multipliers(REFERENCE_COLOUR_TEMPERATURE).items():
            self.assertAlmostEqual(multiplier, 1.0, places=6, msg=channel)

    def test_warm_light_gets_less_red_and_more_blue(self):
        ratios = balance_for_temperature(self.BASE, 3000)
        self.assertLess(ratios["red"], 1000)
        self.assertGreater(ratios["blue"], 1000)
        self.assertAlmostEqual(ratios["green"], 1000)

    def test_cool_light_gets_more_red_and_less_blue(self):
        ratios = balance_for_temperature(self.BASE, 9000)
        self.assertGreater(ratios["red"], 1000)
        self.assertLess(ratios["blue"], 1000)

    def test_effect_grows_steadily_with_distance_from_reference(self):
        reds = [balance_for_temperature(self.BASE, k)["red"] for k in range(2500, 10001, 500)]
        self.assertEqual(reds, sorted(reds))

    def test_base_for_temperature_inverts_the_shift(self):
        shifted = balance_for_temperature({"red": 1758, "green": 1024, "blue": 1400}, 4200)
        base = base_for_temperature(shifted, 4200)
        self.assertAlmostEqual(base["red"], 1758)
        self.assertAlmostEqual(base["blue"], 1400)


if __name__ == "__main__":
    unittest.main()
