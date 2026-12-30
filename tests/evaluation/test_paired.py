import json
import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    from data_pipeline.decks import HOG
    from simulator.arena import Arena, MAX_TICKS
    from simulator.paired import compare_pair


def wait(obs, legal):
    return 0


def opening_fireball(obs, legal):
    if obs[41] == 0:
        for slot, card in enumerate(obs[:32].reshape(4, 8).argmax(axis=1)):
            if tuple(HOG)[card] == "Fireball":
                return 1 + 2 * slot
    return 0


@unittest.skipUnless(find_spec("numpy"), "Self-play requires NumPy")
class PairedEvaluation(unittest.TestCase):
    def test_identical_policies_see_both_hands_and_fresh_opponents(self):
        starts = [[], []]
        opponents = []

        def tracker(log):
            def choose(obs, legal):
                if obs[41] == 0:
                    log.append(obs[:40].tobytes())
                return opening_fireball(obs, legal)
            return choose

        def fresh():
            history = []
            opponents.append(history)

            def choose(obs, legal):
                history.append(obs[41])
                return 0
            return choose

        report = compare_pair(tracker(starts[0]), tracker(starts[1]), fresh, 100, 3)
        expected = [Arena(seed).observe(side)[:40].tobytes()
                    for seed in range(100, 103) for side in (0, 1)]
        for log in starts:
            self.assertCountEqual(log, expected)
        self.assertEqual(len(opponents), 12)
        for history in opponents:
            self.assertEqual(len(history), MAX_TICKS)
            self.assertEqual(history.count(0), 1)
        self.assertEqual(report["rules"], report["trained"])
        self.assertEqual(report["delta"], dict(win_rate=0, score=0, mean_hp_diff=0))
        self.assertEqual(report["ci95"], {k: [0, 0] for k in report["delta"]})
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_draw_credit_and_bootstrap_keep_seats_together(self):
        # Openings 108 and 109 each have Fireball on only one side, in opposite seats.
        report = compare_pair(wait, opening_fireball, lambda: wait, 108, 2)
        self.assertEqual(report["rules"]["draws"], 4)
        self.assertEqual(report["rules"]["score"], 0.5)
        trained = report["trained"]
        self.assertEqual((trained["games"], trained["wins"], trained["draws"], trained["losses"]),
                         (4, 2, 2, 0))
        self.assertEqual(trained["score"], 0.75)
        delta = dict(win_rate=0.5, score=0.25, mean_hp_diff=4)
        self.assertEqual(report["openings"], [delta, delta])
        self.assertEqual(report["delta"], delta)
        self.assertEqual(report["ci95"], {k: [v, v] for k, v in delta.items()})

    def test_losses_and_signed_opening_deltas(self):
        # Fireball costs four and deals eight. Both sides have it at 100, only one at 101.
        report = compare_pair(opening_fireball, wait, lambda: opening_fireball, 100, 2)
        self.assertEqual(report["trained"]["losses"], 3)
        self.assertEqual(report["rules"]["losses"], 1)
        self.assertEqual(report["openings"], [
            dict(win_rate=0, score=-0.5, mean_hp_diff=-8),
            dict(win_rate=-0.5, score=-0.25, mean_hp_diff=-4),
        ])
        self.assertEqual(report["delta"], dict(win_rate=-0.25, score=-0.375, mean_hp_diff=-6))
        self.assertEqual(report["ci95"]["mean_hp_diff"], [-8, -4])

    def test_invalid_seed_and_count(self):
        for seed, pairs in ((-1, 1), (True, 1), (0, 0), (0, 1.5), (0, True)):
            with self.assertRaises(ValueError):
                compare_pair(wait, wait, lambda: wait, seed, pairs)
