import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    from simulator.arena import Arena, MAX_TICKS, _COSTS
    from simulator.waiting import waiting_action


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class WaitingTests(unittest.TestCase):
    def setUp(self):
        self.arena = Arena(35000)
        self.arena.elixir[0] = 8
        self.arena.hands[0] = [5, 7, 1, 0]  # Skeletons, Log, Fireball, Hog
        self.arena.queue[0] = [3, 4, 6, 2]  # Cannon next

    def choose(self, rule, move=0):
        return waiting_action(self.arena.observe(0), self.arena.legal(0), move, rule)

    def test_scope_keeps_defense_and_respects_legal_mask(self):
        self.assertEqual(self.choose(1, move=4), 4)
        self.assertEqual(self.choose(0), 0)
        legal = self.arena.legal(0)
        legal[1] = False
        self.assertEqual(waiting_action(self.arena.observe(0), legal, 0, 1), 0)
        for amount in (7.5, 9, 9.5, 10):
            self.arena.elixir[0] = amount
            self.assertEqual(self.choose(1), 0)

    def test_rotate_only_at_low_cost_for_stronger_block(self):
        self.assertEqual(self.choose(2), 2)
        self.assertEqual(self.choose(8), 0)
        self.arena.elixir[0] = 8.5
        self.assertEqual(self.choose(2), 2)
        self.arena.queue[0].reverse()  # Musketeer still improves on Log
        self.assertEqual(self.choose(2), 2)
        self.arena.queue[0] = [4, 3, 6, 2]  # Ice Spirit does not
        self.assertEqual(self.choose(2), 0)

    def test_direct_damage_preserves_best_response_except_at_finish(self):
        self.arena.queue[0] = [4, 3, 6, 2]
        self.assertEqual(self.choose(3), 0)  # Keep the Log's nine-point block.
        self.assertEqual(self.choose(6), 6)
        self.arena.hp[1] = 3
        self.assertEqual(self.choose(3), 3)
        self.arena.hp[1] = 100
        self.arena.tick = MAX_TICKS - 1
        self.assertEqual(self.choose(3), 3)
        self.arena.queue[0] = [3, 4, 6, 2]
        self.assertEqual(self.choose(2), 0)

    def test_maximum_spend_leaves_every_card_affordable(self):
        self.arena.step(self.choose(5), 0)
        self.assertEqual(self.arena.elixir[0], 4.5)
        self.assertGreaterEqual(self.arena.elixir[0], max(_COSTS))
        self.assertEqual(self.arena.hands[0][2], 3)
