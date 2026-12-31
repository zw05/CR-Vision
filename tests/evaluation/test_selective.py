import unittest
from importlib.util import find_spec

if find_spec("numpy"):
    from simulator.arena import Arena, MAX_TICKS
    from simulator.selective import selective_action


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class SelectiveTests(unittest.TestCase):
    def setUp(self):
        self.arena = Arena(34000)
        self.arena.hands[0] = [3, 4, 0, 1]  # Cannon, Ice Spirit, Hog, Fireball

    def choose(self, move, rule, **settings):
        return selective_action(self.arena.observe(0), self.arena.legal(0),
                                move, rule, **settings)

    def test_defense_compares_actual_block_and_immediate_damage(self):
        self.arena.incoming[0] = [0, 24]
        self.assertEqual(self.choose(5, 2), (2, "defense"))
        self.assertEqual(self.choose(5, 2, defense=False), (5, None))
        self.assertEqual(self.choose(5, 1), (5, None))
        self.assertEqual(self.choose(8, 2), (2, "defense"))
        self.arena.guard[0][1] = 12
        # Six more HP saved would sacrifice eight direct damage.
        self.assertEqual(self.choose(8, 2), (8, None))
        self.arena.guard[0][1] = 18
        self.assertEqual(self.choose(4, 2), (4, None))

    def test_survival_allows_costlier_block_but_preserves_direct_lethal(self):
        self.arena.incoming[0] = [24, 0]
        self.assertEqual(self.choose(3, 1), (3, None))
        self.arena.hp[0] = 18
        self.assertEqual(self.choose(3, 1), (1, "defense"))
        self.arena.hp[1] = 8
        self.assertEqual(self.choose(7, 1), (7, None))

    def test_waiting_respects_reserve_and_legal_mask(self):
        self.arena.incoming[0] = [24, 0]
        self.arena.elixir[0] = 4
        self.assertEqual(self.choose(0, 1), (0, None))
        self.arena.tick = 48
        self.assertEqual(self.choose(0, 1), (1, "defense"))
        self.arena.elixir[0] = 3
        self.arena.tick = MAX_TICKS - 1
        self.assertEqual(self.choose(0, 1), (1, "defense"))
        self.arena.elixir[0] = 2
        self.arena.hp[0] = 1
        self.assertEqual(self.choose(0, 1), (0, None))

    def test_tempo_replaces_only_high_productive_waits(self):
        self.arena.elixir[0] = 7.5
        self.assertEqual(self.choose(0, 6), (0, None))
        for amount in (8, 9, 9.5):
            self.arena.elixir[0] = amount
            self.assertEqual(self.choose(0, 6), (6, "tempo"))
            self.assertEqual(self.choose(0, 6, tempo=False), (0, None))
            self.assertEqual(self.choose(0, 3), (3, "tempo"))
            self.assertEqual(self.choose(0, 1), (0, None))
            self.assertEqual(self.choose(7, 6), (7, None))
        self.arena.tick = MAX_TICKS - 1
        self.assertEqual(self.choose(0, 6), (0, None))
        self.assertEqual(self.choose(0, 3), (0, None))
        self.assertEqual(self.choose(0, 7), (7, "tempo"))

    def test_existing_shield_and_disjoint_defense_gate(self):
        self.arena.elixir[0] = 9
        self.arena.hands[0][2] = 2  # Musketeer
        self.arena.guard[1][1] = 16
        self.assertEqual(self.choose(0, 6), (0, None))
        self.arena.incoming[1][1] = 3
        self.assertEqual(self.choose(0, 6), (6, "tempo"))
        self.arena.incoming[0][1] = 11
        self.assertEqual(self.choose(0, 6), (6, "defense"))
        self.assertEqual(self.choose(0, 6, defense=False), (0, None))
