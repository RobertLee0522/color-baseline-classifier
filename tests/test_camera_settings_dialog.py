import unittest

from camera_settings_dialog import EXPOSURE_SLIDER_STEPS, exposure_from_position, position_from_exposure

BOUNDS = (14.0, 1_000_000.0)


class ExposureSliderTests(unittest.TestCase):
    def test_ends_of_the_slider_are_the_camera_limits(self):
        self.assertAlmostEqual(exposure_from_position(0, BOUNDS), 14.0)
        self.assertAlmostEqual(exposure_from_position(EXPOSURE_SLIDER_STEPS, BOUNDS), 1_000_000.0)

    def test_log_scale_puts_typical_exposures_mid_slider(self):
        position = position_from_exposure(10_000, BOUNDS)
        self.assertGreater(position, EXPOSURE_SLIDER_STEPS * 0.4)
        self.assertLess(position, EXPOSURE_SLIDER_STEPS * 0.8)

    def test_position_and_exposure_round_trip(self):
        for exposure in (14.0, 250.0, 8000.0, 123456.0):
            with self.subTest(exposure=exposure):
                self.assertAlmostEqual(exposure_from_position(position_from_exposure(exposure, BOUNDS), BOUNDS), exposure, places=3)

    def test_out_of_range_values_are_clamped(self):
        self.assertAlmostEqual(position_from_exposure(1.0, BOUNDS), 0.0)
        self.assertAlmostEqual(position_from_exposure(5e6, BOUNDS), EXPOSURE_SLIDER_STEPS)



class FrameRateHelperTests(unittest.TestCase):
    def test_slider_range_is_narrowed_to_the_camera(self):
        from camera_settings_dialog import frame_rate_slider_range

        self.assertEqual(frame_rate_slider_range((0.1, 100000.0)), (1.0, 30.0))
        self.assertEqual(frame_rate_slider_range((2.0, 12.0)), (2.0, 12.0))

    def test_measured_fps(self):
        from camera_settings_dialog import measured_fps

        self.assertIsNone(measured_fps(None, (10, 1.0)))
        self.assertAlmostEqual(measured_fps((10, 1.0), (30, 3.0)), 10.0)
        self.assertIsNone(measured_fps((10, 1.0), (12, 1.0)))


if __name__ == "__main__":
    unittest.main()
