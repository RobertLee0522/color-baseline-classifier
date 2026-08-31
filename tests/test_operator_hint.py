import unittest

from color_classifier import operator_hint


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
