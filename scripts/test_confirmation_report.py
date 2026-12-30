"""Deterministic integrity checks for frozen decisions and subsequent labels."""
import unittest

from confirmation_report import checked, quality, scores, summary


def trial(i, samples=(3, 4), error=None):
    return dict(query=dict(id=i, blocks=2), samples=samples, setup=1, error=error)


class Integrity(unittest.TestCase):
    def test_signed_effect_and_denominator(self):
        trials = [trial(0), trial(1), trial(2)]
        e = [101, 150, 100]
        r = quality(e, trials, [1, 2], 0)
        self.assertAlmostEqual(r["confirmation"], -.49)
        self.assertEqual(r["to_set"], 0)
        self.assertTrue(r["retention_helped"])
        missed = quality([120, 130, 100], trials[:2], [1], 0)
        rejected = quality([120, 130, 100], trials, [2], 0)
        stats = summary([r, missed, rejected, dict(error="Deadline")])
        self.assertEqual((stats["attempts"], stats["completed"]), (4, 3))
        self.assertEqual((stats["both5"], stats["found5"], stats["conversion5"]), (1, 2, .5))
        self.assertIsNone(summary([missed])["conversion5"])

    def test_incomplete(self):
        for t in (trial(1, [1]), trial(1, error="Numerics")):
            with self.assertRaises(ValueError):
                quality([2, 1], [trial(0), t], [1], 1)
        with self.assertRaises(ValueError):
            scores([(1, [])])
        self.assertEqual(scores([(10, [1, 3])], 2), [7])

    def test_population_and_screen_identity(self):
        d = dict(workload="test", seed=60, space=dict(valid=[0]), hardware={}, build="build")
        labels = dict(d, rounds=[dict(order=[0], observations=[(2, [1]*4)])])
        record = dict(workload="test", space=d["space"], hardware={}, implementation="build",
                      trials=[trial(0)], confirmation=None,
                      settings=dict(seed=60, objective="Warm", improvement_bp=300))
        d["rows"] = [dict(record=dict(record, policy=p)) for p in
                     ["LegacyPaired", "RobustPaired", "TwoStageFinalists"]*3]
        self.assertEqual(checked(d, labels, True), [1])
        with self.assertRaises(ValueError):
            checked(d, dict(labels, space={}), True)
        d["rows"][0]["record"]["trials"] = []
        with self.assertRaises(ValueError):
            checked(d, labels, True)


if __name__ == "__main__":
    unittest.main()
