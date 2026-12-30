import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    import numpy as np

    from simulator.arena import Arena, MAX_TICKS, OBS_SIZE


@unittest.skipUnless(find_spec("numpy"), "optional self-play dependency")
class ArenaTests(unittest.TestCase):
    def setUp(self):
        self.game = Arena(12)
        # Fixed opening for targeted interactions, in HOG order.
        for side in (0, 1):
            self.game.hands[side] = [0, 1, 2, 3]
            self.game.queue[side] = [4, 5, 6, 7]

    def test_seeded_opening_and_private_observation(self):
        g = Arena(5)
        self.assertEqual(g.hands, Arena(5).hands)
        self.assertEqual(g.queue, Arena(5, swap=True).queue[::-1])
        obs = g.observe(0)
        self.assertEqual(obs.shape, (OBS_SIZE,))
        self.assertEqual(obs.dtype, np.float32)
        np.testing.assert_array_equal(obs[:40].reshape(5, 8).argmax(1),
                                      g.hands[0] + g.queue[0][:1])
        g.queue[0][1:] = g.queue[0][:0:-1]
        g.hands[1].reverse()
        g.queue[1].reverse()
        g.elixir[1] = 0
        np.testing.assert_array_equal(g.observe(0), obs)

    def test_invalid_second_action_spends_nothing(self):
        g = self.game
        g.elixir[1] = 3
        self.assertEqual(g.legal(1).dtype, np.bool_)
        self.assertEqual(g.legal(1).tolist(), [True] + [False]*6 + [True, True])
        before = g.observe(0)
        for invalid in (1, -1, 9, 7.0, False, np.bool_(False)):
            with self.subTest(action=invalid), self.assertRaises(ValueError):
                g.step(1, invalid)
            np.testing.assert_array_equal(g.observe(0), before)

    def test_cycle_and_regeneration(self):
        g = self.game
        g.step(np.int64(1), 0)
        self.assertEqual(g.elixir, [1.5, 5.5])
        for card in (4, 5, 6, 7):
            self.assertEqual(g.hands[0], [card, 1, 2, 3])
            g.elixir[0] = 10
            g.step(1, 0)
        self.assertEqual(g.hands[0], [0, 1, 2, 3])
        self.assertEqual(g.queue[0], [4, 5, 6, 7])
        while g.tick < 48:
            g.step(0, 0)
        self.assertEqual(g.elixir, [10, 10])
        g.step(1, 0)
        self.assertEqual(g.elixir[0], 7)

    def test_lane_counter(self):
        g = self.game
        self.assertEqual(g.step(1, 0), 0)
        self.assertEqual(g.observe(1)[44], 1)
        self.assertEqual(g.observe(0)[46], 1)
        self.assertEqual(g.step(0, 7), .02)
        self.assertEqual(g.hp, [100, 98])
        self.assertEqual(g.guard[1], [0, 0])

    def test_wrong_lane_and_guard_decay(self):
        g = self.game
        g.step(1, 0)
        self.assertEqual(g.step(0, 8), .24)
        self.assertEqual(g.guard[1], [0, 17])
        g.step(0, 0)
        self.assertEqual(g.guard[1], [0, 12])

    def test_simultaneous_lethal_and_terminal_mask(self):
        g = self.game
        g.hp = [8, 8]
        self.assertEqual(g.step(3, 3), 0)
        self.assertEqual(g.hp, [0, 0])
        self.assertEqual(g.winner, -1)
        self.assertFalse(g.legal(0).any())
        with self.assertRaises(ValueError):
            g.step(0, 0)

    def test_timeout(self):
        g = self.game
        for _ in range(MAX_TICKS - 1):
            self.assertIsNone(g.winner)
            self.assertEqual(g.step(0, 0), 0)
        self.assertEqual(g.step(0, 3), -1.08)
        self.assertEqual(g.winner, 1)

    def test_clipped_damage(self):
        self.game.hp[1] = 1
        self.assertEqual(self.game.step(3, 0), 1.01)
        self.assertEqual(self.game.winner, 0)
