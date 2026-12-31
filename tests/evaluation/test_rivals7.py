import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    from simulator.arena import Arena, MAX_TICKS
    from simulator.rivals7 import RIVALS7


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class Rivals7Tests(unittest.TestCase):
    def setUp(self):
        self.env = Arena(34000)
        self.env.hands[0] = [0, 1, 3, 4]
        self.env.queue[0] = [2, 5, 6, 7]
        self.env.elixir[0] = 8

    def play(self, policy):
        return policy(self.env.observe(0), self.env.legal(0))

    def test_spell_or_two_heavy_attacks_and_reset(self):
        blitz = RIVALS7["blitz"]()
        self.assertEqual(self.play(RIVALS7["siege"]()), 3)  # Fireball
        self.assertEqual(self.play(blitz), 1)  # Hog
        self.env.step(1, 0)
        self.assertEqual(self.play(blitz), 1)  # New Musketeer in the played slot
        self.assertEqual(self.play(RIVALS7["blitz"]()), 0)

    def test_emergency_breaks_attack_and_timeout_drops_pressure(self):
        blitz = RIVALS7["blitz"]()
        self.env.step(self.play(blitz), 0)
        self.env.incoming[0][1] = 24
        self.env.hp[0] = 8
        self.assertEqual(self.play(blitz), 6)  # Cannon in threatened lane
        self.env.incoming[0][1] = 0
        self.env.tick = MAX_TICKS - 1
        for factory in RIVALS7.values():
            self.assertEqual(self.play(factory()), 3)
            self.env.elixir[0] = 0
            self.assertEqual(self.play(factory()), 0)
            self.env.elixir[0] = 4

    def test_legal_and_independent_of_hidden_state(self):
        for factory in RIVALS7.values():
            env = Arena(34001)
            policy, twin, rival = factory(), factory(), factory()
            while not env.done:
                move = policy(env.observe(0), env.legal(0))
                self.assertTrue(env.legal(0)[move])
                env.hands[1].reverse()
                env.queue[1].reverse()
                env.elixir[1] = 10
                self.assertEqual(move, twin(env.observe(0), env.legal(0)))
                env.step(move, rival(env.observe(1), env.legal(1)))
