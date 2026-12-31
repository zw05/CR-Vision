import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

HAS_TORCH = find_spec("torch") and find_spec("numpy")
if HAS_TORCH:
    from simulator.arena import Arena, MAX_TICKS
    from simulator.diagnose import diagnose


def idle(obs, legal):
    return 0


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch and NumPy")
class TimingTests(unittest.TestCase):
    def test_playable_wait_bands_and_legacy_results(self):
        legacy = diagnose(idle, 34000, 2, opponent=lambda: idle)
        timed = diagnose(idle, 34000, 2, opponent=lambda: idle, timing=True)
        self.assertEqual(json.loads(json.dumps(timed, allow_nan=False)), timed)
        self.assertNotIn("near_full_waits", legacy)
        self.assertNotIn("timely_defenses", legacy["openings"][0])
        for old, new in [(legacy, timed), *zip(legacy["openings"], timed["openings"])]:
            for key in old.keys() - {"openings"}:
                self.assertEqual(new[key], old[key])
        # Starting at five, the idle player reaches 8, 9 and 10 on ticks 6, 8 and 10.
        for key, per_game in dict(waits_at_eight_or_more=MAX_TICKS - 6,
                                  opportunities_at_eight_or_more=MAX_TICKS - 6,
                                  near_full_waits=2, near_full_opportunities=2,
                                  full_elixir_waits=MAX_TICKS - 10,
                                  full_elixir_opportunities=MAX_TICKS - 10,
                                  defense_opportunities=0, missed_blockable_pressure=0).items():
            self.assertEqual(timed[key], 4 * per_game)
            self.assertEqual([row[key] for row in timed["openings"]], [2 * per_game] * 2)

    def test_played_actions_and_forced_waits(self):
        def last_tick(seed):
            arena = Arena(seed)
            arena.tick = MAX_TICKS - 1
            arena.elixir = [9.5, 10]
            arena.legal = lambda seat: [True] + [seat == 0] * 8
            return arena

        with patch("simulator.diagnose.Arena", side_effect=last_tick):
            report = diagnose(lambda obs, legal: int(legal[1]), 34001, 1, opponent=lambda: idle, timing=True)
        self.assertEqual(report["waits"], 1)
        self.assertEqual(report["waits_at_eight_or_more"], 0)
        self.assertEqual(report["opportunities_at_eight_or_more"], 1)
        self.assertEqual(report["near_full_opportunities"], 1)
        self.assertEqual(report["near_full_waits"], 0)
        self.assertEqual(report["full_elixir_opportunities"], 0)

    def test_partial_and_unaffordable_defenses(self):
        def threatened(seed):
            arena = Arena(seed)
            arena.tick = MAX_TICKS - 1
            arena.hands = [[3, 4, 0, 2] for _ in range(2)]
            arena.elixir = [3, 0]
            arena.incoming = [[24, 0], [24, 0]]
            arena.guard = [[3, 0], [3, 0]]
            return arena

        # The first seat plays Ice Spirit for six instead of Cannon for 21.
        with patch("simulator.diagnose.Arena", side_effect=threatened):
            report = diagnose(lambda obs, legal: 3 if legal[3] else 0, 34002, 2,
                              opponent=lambda: idle, timing=True)
        for key, per_pair in dict(threats=2, no_defense_available=1, defense_opportunities=1,
                                  timely_defenses=1, exposed_pressure=42, blockable_pressure=21,
                                  blocked_pressure=6, missed_blockable_pressure=15).items():
            self.assertEqual(report[key], 2 * per_pair)
            self.assertEqual([row[key] for row in report["openings"]], [per_pair] * 2)
