"""Cost-model and uncertainty boundaries."""
import unittest

from optimization_report import breakeven, interval, percent


class Costs(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(breakeven(5, 2, 1, 3), "3")
        self.assertEqual(breakeven(-4, 2, 1, 3), "1")
        self.assertEqual(breakeven(6, 2, 1, 3), "3")

    def test_uncertain(self):
        self.assertEqual(breakeven(5, 2, 0, 3), "unclear")
        self.assertEqual(breakeven(5, 0, -1, 1), "equal")
        self.assertEqual(breakeven(5, -2, -3, -1), "slower")
        self.assertEqual(breakeven(5, -2, -3, 1), "unclear")

    def test_denominators(self):
        self.assertEqual(percent(0, 0), "n/a")
        self.assertEqual(percent(10, 5), "50.0")
        self.assertEqual(interval([2] * 5), (2, 2))
        with self.assertRaises(ValueError):
            interval([2])


if __name__ == "__main__":
    unittest.main()
