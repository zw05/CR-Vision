import unittest

from evaluation.benchmark import benchmark, load, predict, snapshot, split


class Benchmark(unittest.TestCase):
    def setUp(self):
        self.matches, self.manifest = load()

    def test_affordable_only(self):
        obs = snapshot(self.matches[5])
        counts = {"Hog Rider": 100, "Skeletons": 200, "Cannon": 2}
        self.assertEqual(predict(obs, counts), "Cannon")
        self.assertIsNone(predict(snapshot(self.matches[8]), counts))

    def test_leakage(self):
        for key in ("player_id", "duplicate_id", "match_id"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = self.matches.copy()
                bad[5] = bad[5] | {key: bad[0][key]}
                split(bad, self.manifest)
        self.manifest["train"].append("m10")
        with self.assertRaises(ValueError):
            split(self.matches, self.manifest)

    def test_no_future_label(self):
        first = self.matches[5]
        self.assertEqual(snapshot(first | {"future_actions": ["Hog Rider"]}), snapshot(first))
        self.assertEqual(snapshot(first), snapshot(first | {"action": "Ice Spirit"}))
        original = benchmark(self.matches, self.manifest)
        self.matches[6].update(t_ms=13000, frame_ms=12900, action="Hog Rider")
        changed = benchmark(self.matches, self.manifest)
        self.assertEqual(original["training_counts"], changed["training_counts"])
        self.assertEqual(original["validation"]["predictions"][0],
                         changed["validation"]["predictions"][0])

    def test_locked_holdout_and_order(self):
        self.assertEqual(self.manifest["test"], ["m10", "m11"])
        report = benchmark(self.matches, self.manifest)
        del self.matches[-1]["action"]
        self.assertEqual(report, benchmark(self.matches[::-1], self.manifest))
        self.assertEqual(report["training_counts"], {"Hog Rider": 3, "Cannon": 1, "Ice Spirit": 1})
        result = report["validation"]
        self.assertEqual(result["accuracy"], 2/3)
        self.assertEqual(result["exclusions"], {"wait": 1})
        self.assertEqual(sum(result["scored_by_skill"].values()), 3)

    def test_reject_other_sources(self):
        for source in ("scripted-practice-v1", "recording", "live-screen"):
            self.matches[0]["source"] = source
            with self.assertRaises(ValueError):
                benchmark(self.matches, self.manifest)
