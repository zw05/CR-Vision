import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

HAS_TORCH = find_spec("torch") and find_spec("numpy")
if HAS_TORCH:
    import numpy as np
    import torch

    from simulator.learning import LanePolicy, _selfplay, load_policy, save_policy, train


@unittest.skipUnless(HAS_TORCH, "Frozen checkpoint training requires PyTorch and NumPy")
class FrozenTests(unittest.TestCase):
    def test_rotating_pool_is_unchanged_and_seats_balance_across_batches(self):
        pool = {s: LanePolicy(strategic=True).eval() for s in (26, 1026, 2026)}
        before = {s: {k: v.clone() for k, v in model.state_dict().items()} for s, model in pool.items()}
        initial, trained, stats = train(26, 48, strategic=True, frozen=pool, efficient=True)
        self.assertFalse(initial.efficient)
        self.assertTrue(trained.efficient)
        self.assertEqual(stats["opponents"], dict(self=18, rush=9, counter=9, frozen=12))
        self.assertEqual(stats["frozen_seats"], {str(s): [2, 2] for s in pool})
        self.assertEqual(stats["updates"], 9)
        self.assertEqual(stats["full_elixir_waits"], 0)
        json.dumps(stats, allow_nan=False)
        for key, model in pool.items():
            torch.testing.assert_close(model.state_dict(), before[key], rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_only_frozen_rivals_attack_and_their_actions_are_excluded(self):
        actor = LanePolicy(False, True)
        rival = LanePolicy(strategic=True).eval().requires_grad_(False)
        for parameter in rival.actor.parameters():
            parameter.zero_()
        stats = dict(opponents=dict(self=0, rush=0, counter=0, frozen=0), frozen_seats={"26": [0, 0]},
                     wins_0=0, wins_1=0, draws=0, gamma=0.92)
        # All sampled or scripted moves wait. Damage must come from the greedy checkpoints.
        with patch("torch.multinomial", side_effect=lambda p, n: torch.zeros((len(p), n), dtype=torch.long)), \
                patch("simulator.learning._rival", return_value=0):
            _, _, actions, returns = _selfplay(actor, range(16), stats, {26: rival})
        self.assertEqual((stats["wins_0"], stats["wins_1"], stats["draws"]), (2, 2, 12))
        self.assertFalse(actions.any())
        self.assertTrue((returns <= 0).all())
        self.assertTrue((returns < 0).any())

    def test_checkpoint_flag_and_legacy_behavior(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.npz"
            for efficient, version in ((False, "hog-selfplay.v3"), (True, "hog-selfplay.v4")):
                original = LanePolicy(strategic=True, efficient=efficient)
                save_policy(original, path)
                with np.load(path, allow_pickle=False) as arrays:
                    self.assertEqual(arrays["schema"].item(), version)
                loaded = load_policy(path)
                self.assertEqual(loaded.efficient, efficient)
                torch.testing.assert_close(original.state_dict(), loaded.state_dict())
            np.savez(path, schema="hog-selfplay.v4", avoid_full_wait=True, strategic=True, efficient=1)
            with self.assertRaisesRegex(ValueError, "efficient"):
                load_policy(path)
        for pool in ({}, {26: None}, {"26": LanePolicy()}):
            with self.assertRaises(ValueError):
                train(26, 1, strategic=True, frozen=pool)
