import json
import unittest
from unittest.mock import patch
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

HAS_TORCH = find_spec("torch") and find_spec("numpy")
if HAS_TORCH:
    import numpy as np
    import torch

    from simulator.arena import Arena, MAX_TICKS
    from simulator.learning import LanePolicy, _selfplay, _rival, load_policy, pick, save_policy, train


@unittest.skipUnless(HAS_TORCH, "Self-play requires PyTorch and NumPy")
class TestLearning(unittest.TestCase):
    def test_reserve_near_cap_and_same_tick_defense(self):
        model = LanePolicy(strategic=True).requires_grad_(False)
        for parameter in model.actor.parameters():
            parameter.zero_()
        env = Arena(2)
        env.hands[0] = [3, 4, 6, 7]  # Cannon, Ice Spirit, Ice Golem, Log
        env.elixir[0] = 3
        self.assertEqual(pick(model, env.observe(0), env.legal(0)), 0)
        env.incoming[0] = [0, 24]
        self.assertEqual(pick(model, env.observe(0), env.legal(0)), 2)
        env.guard[0] = [0, 24]
        self.assertEqual(pick(model, env.observe(0), env.legal(0)), 0)
        env.guard[0] = env.incoming[0] = [0, 0]
        for amount in (9, 9.5, 10):
            env.elixir[0] = amount
            logits, _ = model(torch.from_numpy(env.observe(0))[None], torch.from_numpy(env.legal(0))[None])
            self.assertNotEqual(logits.argmax().item(), 0)
            self.assertEqual(torch.isfinite(logits[0, 0]).item(), amount < 10)

    def test_rivals_are_distinct_and_off_policy_actions_are_excluded(self):
        env = Arena(2)
        env.hands[0] = [0, 3, 4, 5]
        env.incoming[0] = [0, 24]
        self.assertEqual(_rival(env.observe(0), env.legal(0), "rush"), 1)
        self.assertEqual(_rival(env.observe(0), env.legal(0), "counter"), 4)
        model = LanePolicy(avoid_full_wait=False, strategic=True)
        stats = dict(opponents=dict(self=0, rush=0, counter=0), wins_0=0, wins_1=0, draws=0, gamma=0.92)
        # Force all learner actions to wait. Only the rival seats can deal damage.
        with patch("torch.multinomial", side_effect=lambda p, n: torch.zeros((len(p), n), dtype=torch.long)):
            _, _, actions, returns = _selfplay(model, range(8), stats)
        self.assertEqual(stats["opponents"], dict(self=4, rush=2, counter=2))
        self.assertEqual((stats["wins_0"], stats["wins_1"], stats["draws"]), (2, 2, 4))
        self.assertFalse(actions.any())
        self.assertTrue((returns <= 0).all())
        self.assertTrue((returns < 0).any())

    def test_version_two_preserves_full_rule_without_tactical_scores(self):
        model = LanePolicy()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "v2.npz"
            np.savez(path, schema="hog-selfplay.v2", avoid_full_wait=True,
                     **{k: v.numpy() for k, v in model.state_dict().items()})
            old = load_policy(path)
            self.assertTrue(old.avoid_full_wait)
            self.assertFalse(old.strategic)

    def test_seeded_update_includes_partial_batch_and_both_seats(self):
        initial, final, stats = train(42, 17)
        _, second, repeat = train(42, 17)
        self.assertEqual(stats, repeat)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(stats["updates"], 6)
        self.assertEqual(stats["wins_0"] + stats["wins_1"] + stats["draws"], 17)
        self.assertEqual(stats["decisions"], sum(stats["action_counts"]))
        self.assertLessEqual(stats["decisions"], 2 * 17 * MAX_TICKS)
        self.assertEqual(stats["decisions"] % 2, 0)
        self.assertTrue(0 < stats["waits"] < stats["decisions"])
        self.assertFalse(any(p.requires_grad for m in (initial, final) for p in m.parameters()))
        self.assertFalse(torch.equal(initial.actor[0].weight, final.actor[0].weight))
        torch.testing.assert_close(final.state_dict(), second.state_dict(), rtol=0, atol=0)

    def test_greedy_respects_mask(self):
        env = Arena(13)
        model = LanePolicy().requires_grad_(False)
        model.actor[-1].bias.fill_(100)
        self.assertNotEqual(pick(model, env.observe(0), env.legal(0)), 0)
        env.elixir[0] = 0
        self.assertEqual(pick(model, env.observe(0), env.legal(0)), 0)
        with self.assertRaises(ValueError):
            pick(model, env.observe(0), np.zeros(9, bool))

    def test_wait_mask_matches_sampling_and_greedy_at_cap(self):
        env = Arena(26)
        model = LanePolicy().requires_grad_(False)
        model.actor[-1].bias.fill_(-10)
        env.elixir = [10, 9.5]
        obs = torch.from_numpy(np.stack([env.observe(0), env.observe(1), env.observe(0)]))
        mask = torch.from_numpy(np.stack([env.legal(0), env.legal(1), env.legal(0)]))
        mask[2, 1:] = False
        original = mask.clone()
        logits, _ = model(obs, mask)
        probs = logits.softmax(1)
        self.assertTrue(torch.isfinite(probs).all())
        self.assertEqual(probs[0, 0].item(), 0)
        self.assertGreater(probs[1, 0].item(), 0.99)
        self.assertEqual(probs[2, 0].item(), 1)
        self.assertTrue(torch.equal(mask, original))
        self.assertNotEqual(pick(model, obs[0], mask[0]), 0)
        self.assertEqual(pick(model, obs[1], mask[1]), 0)
        self.assertEqual(pick(model, obs[2], mask[2]), 0)

    def test_legacy_checkpoint_is_unconstrained_and_bad_rule_is_rejected(self):
        model = LanePolicy().requires_grad_(False)
        model.actor[-1].bias.fill_(-10)
        env = Arena(26)
        env.elixir[0] = 10
        weights = {k: v.numpy() for k, v in model.state_dict().items()}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.npz"
            np.savez(path, schema="hog-selfplay.v1", **weights)
            self.assertEqual(pick(load_policy(path), env.observe(0), env.legal(0)), 0)
            np.savez(path, schema="hog-selfplay.v2", avoid_full_wait="false", **weights)
            with self.assertRaisesRegex(ValueError, "avoid_full_wait"):
                load_policy(path)

    def test_lane_swap_permutes_play_logits(self):
        model = LanePolicy()
        env = Arena(14)
        env.incoming[0] = [24, 0]
        x = torch.from_numpy(env.observe(0))[None, :]
        mask = torch.from_numpy(env.legal(0))[None, :]
        scores, value = model(x, mask)
        env.incoming[0].reverse()
        swapped, swapped_value = model(torch.from_numpy(env.observe(0))[None, :], mask)
        torch.testing.assert_close(scores[:, [0, 2, 1, 4, 3, 6, 5, 8, 7]], swapped)
        torch.testing.assert_close(value, swapped_value)

    def test_numeric_checkpoint_round_trip_and_bad_weight(self):
        model = LanePolicy()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.npz"
            save_policy(model, path)
            torch.testing.assert_close(model.state_dict(), load_policy(path).state_dict())
            with np.load(path, allow_pickle=False) as data:
                arrays = dict(data)
            arrays["actor.0.weight"][0, 0] = np.nan
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "Invalid weights"):
                load_policy(path)
