import json
import unittest
from importlib.util import find_spec
from unittest.mock import patch

HAS_TORCH = find_spec("torch") and find_spec("numpy")
if HAS_TORCH:
    import torch

    from simulator.arena import Arena, MAX_TICKS
    from simulator.learning import LanePolicy, _public_progress, _selfplay, train


@unittest.skipUnless(HAS_TORCH, "Requires NumPy and PyTorch")
class RewardTests(unittest.TestCase):
    def test_live_potential_uses_only_public_exposure(self):
        env = Arena(1)
        env.hp = [10, 40]
        env.incoming = [[24, 0], [0, 11]]
        env.guard = [[1, 24], [0, 6]]
        self.assertAlmostEqual(_public_progress(env), -0.35)
        env.elixir = [0, 10]
        env.hands.reverse()
        env.queue.reverse()
        self.assertAlmostEqual(_public_progress(env), -0.35)
        for values in (env.hp, env.incoming, env.guard):
            values.reverse()
        self.assertAlmostEqual(_public_progress(env), 0.35)

    def rollout(self, env, first_move, revised=True):
        stats = dict(opponents=dict(self=0), wins_0=0, wins_1=0, draws=0,
                     gamma=1.0 if revised else 0.92, revised_reward=revised)
        moves = torch.zeros((MAX_TICKS, 2, 1), dtype=torch.long)
        moves[0, 0, 0] = first_move
        with patch("simulator.learning.Arena", return_value=env), \
                patch("torch.multinomial", side_effect=iter(moves)):
            _, _, _, returns = _selfplay(LanePolicy(False), [1], stats)
        paired = returns.reshape(-1, 2)
        torch.testing.assert_close(paired[:, 0], -paired[:, 1])
        return paired[:, 0]

    def test_timeout_preserves_first_tick_credit_and_legacy_discount(self):
        def match():
            env = Arena(2)
            env.hands[0][0] = 1  # Fireball deals eight HP on the first tick.
            return env

        revised = self.rollout(match(), 1)
        legacy = self.rollout(match(), 1, revised=False)
        self.assertEqual(len(revised), MAX_TICKS)
        self.assertAlmostEqual(revised[0].item(), 1.016, places=6)
        self.assertAlmostEqual(legacy[0].item(), 0.08 + 0.92 ** (MAX_TICKS - 1), places=6)

    def test_early_lethal_and_expired_pressure(self):
        env = Arena(3)
        env.hp = [8, 8]
        env.hands[0][0] = 1
        returns = self.rollout(env, 1)
        self.assertEqual(len(returns), 1)
        self.assertAlmostEqual(returns.item(), 1.016, places=6)
        env = Arena(4)
        env.hands[0][0] = 0  # Hog pressure expires before landing.
        env.tick = MAX_TICKS - 1
        self.assertEqual(self.rollout(env, 1).item(), 0)

    def test_configuration_is_opt_in_and_serializable(self):
        _, old, stats = train(6, 4, strategic=True, efficient=True)
        _, explicit, repeat = train(6, 4, strategic=True, efficient=True, revised_reward=False)
        self.assertEqual(stats, repeat)
        torch.testing.assert_close(old.state_dict(), explicit.state_dict(), rtol=0, atol=0)
        _, revised, report = train(6, 4, strategic=True, efficient=True, revised_reward=True)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["gamma"], 1.0)
        self.assertEqual(report["reward_config"]["hp_weight"], 0.2)
        self.assertEqual(stats["action_counts"], report["action_counts"])
        self.assertFalse(torch.equal(old.actor[0].weight, revised.actor[0].weight))
        with self.assertRaisesRegex(ValueError, "revised_reward"):
            train(6, 4, revised_reward="yes")
