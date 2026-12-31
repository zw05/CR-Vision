import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    from simulator.arena import Arena, MAX_TICKS
    from simulator.unseen import UNSEEN


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class UnseenTests(unittest.TestCase):
    def test_punish_remembers_visible_spending_across_ticks(self):
        env = Arena(33002)
        env.hands = [[0, 3, 1, 4] for _ in range(2)]
        env.queue = [[2, 5, 6, 7] for _ in range(2)]
        env.elixir[0] = 6.5
        policy = UNSEEN["punish"]()
        # Save, block the visible four-elixir attack, then strike before recovery.
        for expected, reply in [(0, 1), (3, 0)]:
            action = policy(env.observe(0), env.legal(0))
            self.assertEqual(action, expected)
            env.step(action, reply)
        self.assertEqual(policy(env.observe(0), env.legal(0)), 1)
        self.assertEqual(UNSEEN["punish"]()(env.observe(0), env.legal(0)), 0)

    def test_cascade_baits_left_and_follows_right(self):
        env = Arena(33003)
        env.hands[0] = [0, 3, 4, 5]
        env.queue[0] = [1, 2, 6, 7]
        env.elixir[0] = 7
        policy = UNSEEN["cascade"]()
        action = policy(env.observe(0), env.legal(0))
        self.assertEqual(action, 7)
        env.step(action, 0)
        self.assertEqual(policy(env.observe(0), env.legal(0)), 2)
        self.assertEqual(UNSEEN["cascade"]()(env.observe(0), env.legal(0)), 0)

    def test_only_legal_visible_moves_and_final_tick_damage(self):
        for factory in UNSEEN.values():
            env = Arena(33001)
            policy, twin = factory(), factory()
            while not env.done:
                action = policy(env.observe(0), env.legal(0))
                self.assertTrue(env.legal(0)[action])
                env.hands[1].reverse()
                env.queue[1].reverse()
                env.elixir[1] = 0
                self.assertEqual(action, twin(env.observe(0), env.legal(0)))
                env.step(action, 0)
            env = Arena(33004)
            env.hands[0] = [0, 3, 1, 4]
            env.tick = MAX_TICKS - 1
            self.assertIn(factory()(env.observe(0), env.legal(0)), (5, 6))
            env.elixir[0] = 0
            self.assertEqual(factory()(env.observe(0), env.legal(0)), 0)
