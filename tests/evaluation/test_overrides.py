import json
import unittest
from functools import partial
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") and find_spec("numpy")
if HAS_TORCH:
    from simulator.arena import Arena
    from simulator.diagnose import diagnose
    from simulator.learning import LanePolicy, pick
    from simulator.overrides import _override_class, investigate_overrides
    from simulator.pilot4 import rules_only


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch and NumPy")
class OverrideTests(unittest.TestCase):
    def test_categories_prioritize_immediate_defense(self):
        arena = Arena(0)
        arena.hands[0] = [3, 4, 0, 2]  # Cannon, Ice Spirit, Hog, Musketeer
        arena.incoming[0] = [0, 24]
        obs = arena.observe(0)
        self.assertIsNone(_override_class(obs, 2, 2))
        for action in (0, 1, 4):
            self.assertEqual(_override_class(obs, action, 2), "less_block")
        self.assertEqual(_override_class(obs, 2, 0), "spend")
        self.assertEqual(_override_class(obs, 0, 5), "delay")
        self.assertEqual(_override_class(obs, 2, 4), "alternate")
        arena.guard[0][1] = 18  # Both Cannon and Ice Spirit stop all residual pressure.
        self.assertEqual(_override_class(arena.observe(0), 4, 2), "alternate")

    def test_identical_actor_reports_no_changes(self):
        model = rules_only(LanePolicy(strategic=True, efficient=True))
        report = investigate_overrides(model, 33000, 1, "adaptive")
        self.assertEqual(report["overrides"], 0)
        for row in report["classes"].values():
            self.assertEqual(row["replacements"], 0)
            self.assertEqual(row["score_ci95"], [0, 0])
        with self.assertRaises(ValueError):
            investigate_overrides(LanePolicy(strategic=True), 33000, 1, "economist")

    def test_spend_reversion_recovers_rules_when_only_wait_choice_differs(self):
        model = rules_only(LanePolicy(strategic=True, efficient=True))
        # A uniform play bonus changes play vs wait but preserves the ranking of plays.
        model.actor[-1].bias.fill_(100)
        report = investigate_overrides(model, 33001, 2, "economist")
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        original = diagnose(partial(pick, model), 33001, 2)
        rules = diagnose(partial(pick, rules_only(model)), 33001, 2)
        self.assertEqual(report["baseline"], {k: original[k] for k in report["baseline"]})
        row = report["classes"]["spend"]
        self.assertGreater(row["count"], 0)
        self.assertEqual(row["count"], report["overrides"])
        self.assertEqual(row["score"], rules["score"])
        self.assertEqual(row["score_changes"], [a["score"] - b["score"]
                                                for a, b in zip(rules["openings"], original["openings"])])
        self.assertEqual(row["delta_score"], rules["score"] - original["score"])
        self.assertEqual(row["delta_hp"], rules["mean_hp_diff"] - original["mean_hp_diff"])
        self.assertEqual(row["delta_spend"], (rules["elixir_spent"] - original["elixir_spent"]) / 4)
