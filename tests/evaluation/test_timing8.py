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
class WaitingTimingTests(unittest.TestCase):
    def test_consecutive_waits_and_legacy_fields(self):
        prior = diagnose(idle, 35001, 1, opponent=lambda: idle, timing=True)
        row = diagnose(idle, 35001, 1, opponent=lambda: idle, timing=True, waiting=True)
        self.assertEqual(row["wait8_decisions"], 4)
        self.assertEqual(row["wait8_next_turns"], 4)
        self.assertEqual(row["spend8_decisions"], 0)
        self.assertEqual(row["wait8_threats"], 0)
        for old, new in [(prior, row), (prior["openings"][0], row["openings"][0])]:
            self.assertNotIn("wait8_decisions", old)
            for key in old.keys() - {"openings"}:
                self.assertEqual(old[key], new[key])

    def test_rotation_loss_and_damage_on_actual_next_turn(self):
        def finish(seed):
            arena = Arena(seed)
            arena.tick = MAX_TICKS - 2
            arena.elixir = [8, 8.5]
            arena.hands = [[3, 0, 1, 4] for _ in range(2)]
            arena.queue = [[5, 6, 7, 2] for _ in range(2)]
            return arena

        # Spend Cannon in the other lane or hold it to block Hog. Fireball
        # on the second tick adds eight damage regardless of the block.
        def attack(obs, legal):
            return 3 if obs[8] else 5

        for action, prefix, loss, damage in [(2, "spend8_", 1, 32), (0, "wait8_", 0, 10)]:
            def defend(obs, legal):
                return (1 if obs[3] else 0) if obs[44] else action

            with patch("simulator.diagnose.Arena", side_effect=finish):
                row = diagnose(defend, 35002, 2, opponent=lambda: attack, timing=True, waiting=True)
            for key, value in dict(decisions=1, next_turns=1, threats=1, affordable=1,
                                   lost_block=loss, unaffordable=0, damage_taken=damage).items():
                self.assertEqual(row[prefix + key], 4 * value)
                self.assertEqual([r[prefix + key] for r in row["openings"]], [2 * value] * 2)

    def test_terminal_decision_has_no_follow_up(self):
        def finish(seed):
            arena = Arena(seed)
            arena.tick = MAX_TICKS - 1
            arena.elixir = [8.5, 9]
            return arena

        with patch("simulator.diagnose.Arena", side_effect=finish):
            row = diagnose(idle, 35003, 1, opponent=lambda: idle, timing=True, waiting=True)
        self.assertEqual(row["wait8_decisions"], 1)
        self.assertEqual(row["wait8_next_turns"], 0)
