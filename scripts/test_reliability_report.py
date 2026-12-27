"""Regression checks for session-level inference and invalid captures."""
import math
import unittest

from reliability_report import interval, summarize


def sample(delta):
    return dict(pairs=[[True, 1000, 1000 + delta], [False, 1000, 1000 + delta]],
                control=[[1000, 1000]], observer=[[1000, 1010]])


class ReportTests(unittest.TestCase):
    def test_uncertainty_uses_sessions(self):
        rows = [sample(d) for d in (0, 1000, 2000)]
        # Session deltas in microseconds are 0, 1, 2.
        self.assertIn("1.000 | 2.000 | +1.000 | [-1.484, +3.484] | +100.00", summarize(rows, 2))
        self.assertEqual(interval([2]), "—")

    def test_reject_unbalanced_and_invalid(self):
        row = sample(1)
        row["pairs"][0][0] = False
        with self.assertRaises(ValueError):
            summarize([row], 2)
        for bad in (0, -1, math.nan, math.inf):
            row = sample(1)
            row["pairs"][0][1] = bad
            with self.assertRaises(ValueError):
                summarize([row], 2)

    def test_order_reversal_preserved(self):
        row = sample(0)
        row["pairs"][0][2] += 100
        row["pairs"][1][2] -= 100
        self.assertIn("+0.100 | -0.100 | 0.00 | +1.00", summarize([row], 2))


if __name__ == "__main__":
    unittest.main()
