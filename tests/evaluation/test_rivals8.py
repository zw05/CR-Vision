import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    from simulator.arena import Arena, MAX_TICKS
    from simulator.rivals8 import RIVALS8


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class Rivals8Tests(unittest.TestCase):
    def setUp(self):
        self.env = Arena(35000)
        self.env.hands[0] = [0, 1, 3, 4]
        self.env.queue[0] = [2, 5, 6, 7]
        self.env.elixir[0] = 6

    def play(self, policy):
        return policy(self.env.observe(0), self.env.legal(0))

    def test_sentry_keeps_cannon_affordable_or_rotates_it_into_hand(self):
        sentry = RIVALS8["sentry"]()
        self.assertEqual(self.play(sentry), 0)
        self.env.elixir[0] = 6.5
        self.assertEqual(self.play(sentry), 1)  # Hog leaves three after refill
        self.env.elixir[0] = 6
        self.env.hands[0][2], self.env.queue[0][0] = 2, 3
        self.assertEqual(self.play(sentry), 7)  # Ice Spirit draws Cannon

    def test_riposte_counter_window_and_fresh_match(self):
        riposte = RIVALS8["riposte"]()
        self.env.incoming[0][1] = 24
        self.assertEqual(self.play(riposte), 6)
        self.env.incoming[0][1] = 0
        self.env.tick = 1
        self.assertEqual(self.play(riposte), 1)
        self.assertEqual(self.play(RIVALS8["riposte"]()), 0)
        self.env.tick = 4
        self.assertEqual(self.play(riposte), 0)

    def test_immediate_damage_and_no_elixir(self):
        self.env.tick = MAX_TICKS - 1
        for factory in RIVALS8.values():
            self.env.elixir[0] = 4
            self.assertEqual(self.play(factory()), 3)
            self.env.elixir[0] = 0
            self.assertEqual(self.play(factory()), 0)

    def test_legal_and_independent_of_hidden_state(self):
        for factory in RIVALS8.values():
            env = Arena(35001)
            policy, twin, foe = factory(), factory(), factory()
            while not env.done:
                move = policy(env.observe(0), env.legal(0))
                self.assertTrue(env.legal(0)[move])
                env.hands[1].reverse()
                env.queue[1].reverse()
                env.elixir[1] = 10
                self.assertEqual(move, twin(env.observe(0), env.legal(0)))
                env.step(move, foe(env.observe(1), env.legal(1)))
