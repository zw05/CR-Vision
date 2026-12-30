import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    from simulator.arena import Arena, MAX_TICKS
    from simulator.challengers import CHALLENGERS


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class ChallengerTests(unittest.TestCase):
    def test_legal_deterministic_and_private(self):
        for factory in CHALLENGERS.values():
            player, twin = factory(), factory()
            arena = Arena(31012)
            while not arena.done:
                mask = arena.legal(0)
                move = player(arena.observe(0), mask)
                self.assertTrue(mask[move])
                arena.hands[1].reverse()
                arena.queue[1].reverse()
                arena.elixir[1] = 0
                self.assertEqual(move, twin(arena.observe(0), arena.legal(0)))
                arena.step(move, 0)

    def test_defense_finish_and_timeout(self):
        for factory in CHALLENGERS.values():
            game = Arena(31013)
            game.hands[0] = [0, 3, 1, 4]  # Hog, Cannon, Fireball, Ice Spirit
            game.incoming[0] = [0, 24]
            self.assertEqual(factory()(game.observe(0), game.legal(0)), 4)
            game.hp[1] = 8
            self.assertIn(factory()(game.observe(0), game.legal(0)), (5, 6))
            game.hp[1] = 100
            game.incoming[0] = [0, 0]
            game.tick = MAX_TICKS - 1
            self.assertIn(factory()(game.observe(0), game.legal(0)), (5, 6))
            game.elixir[0] = 0
            self.assertEqual(factory()(game.observe(0), game.legal(0)), 0)

    def test_lane_memory_is_match_local(self):
        game = Arena(31014)
        game.hands[0] = [2, 3, 4, 6]  # Musketeer attacks and leaves guard.
        game.elixir[0] = 10
        experienced = CHALLENGERS["adaptive"]()
        game.incoming[0] = [0, 24]
        experienced(game.observe(0), game.legal(0))
        game.incoming[0] = [0, 0]
        self.assertEqual(experienced(game.observe(0), game.legal(0)), 2)
        self.assertEqual(CHALLENGERS["adaptive"]()(game.observe(0), game.legal(0)), 1)
