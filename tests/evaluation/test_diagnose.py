import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

HAS_TORCH = find_spec("numpy") and find_spec("torch")
if HAS_TORCH:
    from data_pipeline.decks import HOG
    from simulator.arena import MAX_TICKS
    from simulator.challengers import CHALLENGERS
    from simulator.diagnose import diagnose
    from simulator.paired import compare_pair


def _idle(obs, legal):
    return 0


@unittest.skipUnless(HAS_TORCH, "Requires NumPy and PyTorch")
class EconomistDiagnostics(unittest.TestCase):
    def test_deals_match_paired_evaluator_and_spend_balances(self):
        def play(obs, legal):
            return next((a for a in range(1, 9) if legal[a]), 0)

        report = diagnose(play, 32005, 4)
        baseline = compare_pair(_idle, play, CHALLENGERS["economist"], 32005, 4)["trained"]
        self.assertEqual({key: report[key] for key in baseline}, baseline)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), diagnose(play, 32005, 4))
        self.assertEqual([r["seed"] for r in report["openings"]], list(range(32005, 32009)))
        for key in ("damage_dealt", "damage_taken", "elixir_spent", "blocked_pressure", "no_defense_available"):
            self.assertEqual(report[key], sum(r[key] for r in report["openings"]))
        spent = sum(n * HOG[card] for card, n in report["cards"].items())
        self.assertEqual(report["elixir_spent"], spent)
        self.assertEqual(report["damage_per_elixir"], report["damage_dealt"] / spent)
        self.assertEqual(report["blocked_per_elixir"], report["blocked_pressure"] / spent)
        self.assertLessEqual(report["blocked_pressure"], report["blockable_pressure"])
        self.assertEqual(report["ticks"], sum(report["cards"].values()) + report["waits"])

    def test_adaptive_opponent_matches_paired_evaluator(self):
        player = CHALLENGERS["economist"]()
        report = diagnose(player, 32010, 3, opponent="adaptive")
        baseline = compare_pair(_idle, player, CHALLENGERS["adaptive"], 32010, 3)["trained"]
        self.assertEqual({key: report[key] for key in baseline}, baseline)
        with self.assertRaises(ValueError):
            diagnose(player, 32010, 3, opponent="unknown")

    def test_counts_terminal_refill_and_overflow(self):
        with patch.dict(CHALLENGERS, economist=lambda: _idle):
            report = diagnose(_idle, 0, 1)
        self.assertEqual(report["draws"], 2)
        self.assertEqual(report["score"], 0.5)
        self.assertIsNone(report["damage_per_elixir"])
        self.assertIsNone(report["blocked_per_elixir"])
        self.assertEqual(report["waits"], 2 * MAX_TICKS)
        self.assertEqual(report["waits_at_eight_or_more"], 2 * (MAX_TICKS - 6))
        self.assertEqual(report["unused_elixir"], 20)
        self.assertEqual(report["overflow_elixir"], 2 * (5 + 24 + 24 - 10))
        self.assertEqual(report["low_reserve_ticks"], 0)
        self.assertEqual(report["threats"], 0)
        self.assertEqual(report["timely_defenses"], 0)

    def test_invalid_seed_and_count(self):
        for seed, pairs in ((-1, 1), (True, 1), (0, 0), (0, True)):
            with self.assertRaises(ValueError):
                diagnose(_idle, seed, pairs)
