import unittest

from color_classifier import standard_reference_text


class StandardReferenceTextTests(unittest.TestCase):
    def _result(self, reference):
        return {"band_comparison": {"standard_reference": reference}}

    def test_no_band_comparison_is_blank(self):
        self.assertEqual(standard_reference_text({}), "")

    def test_no_standard_region_is_blank(self):
        self.assertEqual(standard_reference_text(self._result(None)), "")

    def test_shows_both_differences_and_their_segment_positions(self):
        text = standard_reference_text(self._result({
            "upper_delta_e": 1.234,
            "lower_delta_e": 2.5,
            "upper_scale": {"position_text": "介於群組 4-5 ～ 4"},
            "lower_scale": {"position_text": "接近群組 3"},
        }))
        self.assertIn("標準 S － A：ΔE00 1.23", text)
        self.assertIn("介於群組 4-5 ～ 4", text)
        self.assertIn("標準 S － B：ΔE00 2.50", text)
        self.assertIn("接近群組 3", text)
        self.assertEqual(len(text.splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
