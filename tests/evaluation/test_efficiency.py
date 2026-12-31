import unittest
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") and find_spec("numpy")
if HAS_TORCH:
    import torch

    from simulator.arena import Arena, MAX_TICKS
    from simulator.efficiency import efficiency_adjustment
    from simulator.learning import LanePolicy, pick


@unittest.skipUnless(HAS_TORCH, "Requires NumPy and PyTorch")
class EfficiencyTests(unittest.TestCase):
    def setUp(self):
        self.game = Arena(32000)
        self.game.elixir[0] = 6
        self.model = LanePolicy(strategic=True, efficient=True).requires_grad_(False)
        for parameter in self.model.actor.parameters():
            parameter.zero_()

    def choice(self, efficient=True):
        self.model.efficient = efficient
        return pick(self.model, self.game.observe(0), self.game.legal(0))

    def test_conserve_without_pressure_then_cycle_cheaply_before_overflow(self):
        self.game.hands[0] = [1, 3, 4, 6]  # Fireball, Cannon, Ice Spirit, Ice Golem
        self.assertEqual(self.choice(False), 1)
        self.assertEqual(self.choice(), 0)
        self.game.elixir[0] = 9
        self.assertEqual(self.choice(), 5)
        self.game.hp[1] = 8
        self.assertEqual(self.choice(), 1)

    def test_cheapest_sufficient_block_and_heavy_hit(self):
        self.game.hands[0] = [2, 3, 4, 6]  # Musketeer, Cannon, Ice Spirit, Ice Golem
        self.game.incoming[0] = [0, 4]
        self.assertEqual(self.choice(False), 2)
        self.assertEqual(self.choice(), 6)
        self.game.incoming[0] = [0, 24]
        self.assertEqual(self.choice(), 4)

    def test_reserve_penalty_relaxes_for_lethal_hits_and_expires_at_timeout(self):
        game = self.game
        game.hands[0] = [3, 4, 5, 6]
        game.elixir[0] = 3
        game.incoming[0] = [4, 0]
        normal = game.observe(0)
        game.hp[0] = 4
        lethal = game.observe(0)
        game.tick = MAX_TICKS - 1
        x = torch.stack([torch.from_numpy(o) for o in (normal, lethal, game.observe(0))])
        hand = x[:, :32].reshape(-1, 4, 8)
        board = x[:, 44:].reshape(-1, 4, 2).transpose(1, 2)
        adjustment = efficiency_adjustment(x, hand, board)
        self.assertTrue(torch.isfinite(adjustment).all())
        self.assertGreater(adjustment[1, 0], adjustment[0, 0])
        self.assertEqual(adjustment[1, 1], adjustment[0, 1])
        self.assertFalse(adjustment[2].any())
        swapped = efficiency_adjustment(x, hand, board.flip(1))
        torch.testing.assert_close(swapped, adjustment.reshape(-1, 4, 2).flip(2).flatten(1))
