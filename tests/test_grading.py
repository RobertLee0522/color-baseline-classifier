import tempfile
import unittest
from pathlib import Path

from color_classifier import DEFAULT_GRADE_CONFIG, grade_summary, load_grade_config, operator_hint


class GradeSummaryTests(unittest.TestCase):
    def setUp(self):
        self.config = load_grade_config(Path("does_not_exist.json"))

    def test_rounds_half_up_not_banker_style(self):
        info = grade_summary({"estimated_value": 2.5}, self.config)
        self.assertEqual(info["level"], 3)

    def test_rounds_down_below_half(self):
        info = grade_summary({"estimated_value": 1.49}, self.config)
        self.assertEqual(info["level"], 1)

    def test_clamps_to_five(self):
        info = grade_summary({"estimated_value": 6.0}, self.config)
        self.assertEqual(info["level"], 5)

    def test_clamps_to_one(self):
        info = grade_summary({"estimated_value": -3.0}, self.config)
        self.assertEqual(info["level"], 1)

    def test_default_pass_range_is_one_to_three(self):
        self.assertTrue(grade_summary({"estimated_value": 3.0}, self.config)["pass"])
        self.assertFalse(grade_summary({"estimated_value": 4.0}, self.config)["pass"])

    def test_level_name_from_config(self):
        info = grade_summary({"estimated_value": 2.0}, self.config)
        self.assertEqual(info["level_name"], "正常")


class LoadGradeConfigTests(unittest.TestCase):
    def test_missing_file_returns_defaults(self):
        config = load_grade_config(Path("does_not_exist.json"))
        self.assertEqual(config, DEFAULT_GRADE_CONFIG)

    def test_missing_file_returns_independent_copy(self):
        config = load_grade_config(Path("does_not_exist.json"))
        config["pass_max_level"] = 99
        self.assertEqual(DEFAULT_GRADE_CONFIG["pass_max_level"], 3)

    def test_partial_override_merges_with_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text('{"pass_max_level": 4, "level_names": {"4": "注意"}}', encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config["pass_max_level"], 4)
            self.assertEqual(config["pass_min_level"], 1)
            self.assertEqual(config["level_names"]["4"], "注意")
            self.assertEqual(config["level_names"]["1"], "優良")

    def test_malformed_file_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text("{not valid json", encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config, DEFAULT_GRADE_CONFIG)

    def test_valid_json_array_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text("[1, 2, 3]", encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config, DEFAULT_GRADE_CONFIG)

    def test_valid_json_number_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text("42", encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config, DEFAULT_GRADE_CONFIG)

    def test_valid_json_null_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text("null", encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config, DEFAULT_GRADE_CONFIG)

    def test_valid_json_boolean_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text("true", encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config, DEFAULT_GRADE_CONFIG)

    def test_valid_json_string_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text('"just a string"', encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config, DEFAULT_GRADE_CONFIG)

    def test_non_int_pass_max_level_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text('{"pass_max_level": "3"}', encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config["pass_max_level"], DEFAULT_GRADE_CONFIG["pass_max_level"])
            self.assertIsInstance(config["pass_max_level"], int)

    def test_non_int_pass_min_level_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text('{"pass_min_level": 1.5}', encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config["pass_min_level"], DEFAULT_GRADE_CONFIG["pass_min_level"])

    def test_boolean_pass_level_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text('{"pass_max_level": true}', encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config["pass_max_level"], DEFAULT_GRADE_CONFIG["pass_max_level"])
            self.assertNotIsInstance(config["pass_max_level"], bool)

    def test_valid_int_pass_level_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grade_config.json"
            path.write_text('{"pass_max_level": 4}', encoding="utf-8")
            config = load_grade_config(path)
            self.assertEqual(config["pass_max_level"], 4)


class OperatorHintTests(unittest.TestCase):
    def _result(self, **overrides):
        base = {"confidence": "high", "weak_boundary": False, "out_of_range": None}
        base.update(overrides)
        return base

    def test_clean_result_has_no_hint(self):
        self.assertIsNone(operator_hint(self._result()))

    def test_low_confidence_has_hint(self):
        self.assertIsNotNone(operator_hint(self._result(confidence="low")))

    def test_weak_boundary_has_hint(self):
        self.assertIsNotNone(operator_hint(self._result(weak_boundary=True)))

    def test_out_of_range_has_hint(self):
        self.assertIsNotNone(operator_hint(self._result(out_of_range="above")))


if __name__ == "__main__":
    unittest.main()
