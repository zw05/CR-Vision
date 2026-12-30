import json
import unittest
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") and find_spec("numpy")
if HAS_TORCH:
    import numpy as np
    import torch

    from data_pipeline.decks import HOG
    from simulator.arena import Arena, MAX_TICKS
    from simulator.evaluate import _defense, _scripted, evaluate, replay
    from simulator.learning import LanePolicy


@unittest.skipUnless(HAS_TORCH, "optional self-play dependencies")
class Matches(unittest.TestCase):
    def test_timely_blocks_only_count_uncovered_pressure_in_the_threatened_lane(self):
        env = Arena(8)
        env.hands[0] = [3, 4, 6, 7]
        env.incoming[0] = [0, 24]
        env.guard[0] = [0, 4]
        totals = dict(threats=0, no_defense_available=0, timely_defenses=0,
                      exposed_pressure=0, blockable_pressure=0, blocked_pressure=0)
        _defense(env, 0, env.legal(0), 1, totals)
        self.assertEqual(totals["blocked_pressure"], 0)
        _defense(env, 0, env.legal(0), 2, totals)
        self.assertEqual(totals["blocked_pressure"], 20)
        env.elixir[0] = 0
        _defense(env, 0, env.legal(0), 0, totals)
        self.assertEqual(totals, dict(threats=3, no_defense_available=1, timely_defenses=1,
                                      exposed_pressure=60, blockable_pressure=40, blocked_pressure=20))

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.active = LanePolicy().eval()
            self.idle = LanePolicy(avoid_full_wait=False).eval()
        with torch.no_grad():
            self.active.actor[-1].bias.fill_(100)
            self.idle.actor[-1].bias.fill_(-100)

    def test_replay_mirrors_both_seats(self):
        record = replay(self.idle, self.active, 300)
        self.assertEqual(json.loads(json.dumps(record)), replay(self.idle, self.active, 300))
        game = Arena(record["seed"])
        mirror = Arena(record["seed"], swap=True)
        for a, b in record["actions"]:
            for side, action in enumerate((a, b)):
                np.testing.assert_array_equal(game.observe(side), mirror.observe(1-side))
                np.testing.assert_array_equal(game.legal(side), mirror.legal(1-side))
                self.assertTrue(game.legal(side)[action])
            self.assertAlmostEqual(game.step(a, b), -mirror.step(b, a))
            self.assertEqual(game.hp, mirror.hp[::-1])
        self.assertTrue(game.done and mirror.done)
        self.assertEqual(record["ticks"], game.tick)
        self.assertEqual(record["hp"], game.hp)
        self.assertEqual(record["winner"], game.winner)
        self.assertEqual((game.winner, mirror.winner), (0, 1))

    def test_same_policy_pairs_cancel_opening_advantage(self):
        report = evaluate(self.active, self.active, 301, 2)
        self.assertEqual(json.loads(json.dumps(report)), evaluate(self.active, self.active, 301, 2))
        for key in ("vs_initial", "vs_random", "vs_scripted"):
            results = report[key]
            self.assertEqual(results["games"], 4)
            self.assertEqual(results["wins"] + results["draws"] + results["losses"], 4)
            self.assertEqual(results["win_rate"], results["wins"] / 4)
            self.assertLess(results["opponent_wait_rate"], 1)
            self.assertGreater(results["wait_rate"], 0)
            self.assertEqual(results["max_playable_wait_streak"], 0)
        same = report["vs_initial"]
        self.assertEqual(same["wins"], same["losses"])
        self.assertEqual(same["mean_hp_diff"], 0)
        self.assertEqual(same["wait_rate"], same["opponent_wait_rate"])

    def test_draws_and_waits_count_toward_totals(self):
        same = evaluate(self.idle, self.idle, 302, 1)["vs_initial"]
        self.assertEqual(same["draws"], 2)
        self.assertEqual(same["ticks"], 2 * MAX_TICKS)
        self.assertEqual(same["win_rate"], 0)
        self.assertEqual(same["wait_rate"], 1)
        # Starting at five, an idle player reaches nine after eight ticks and ten after ten.
        self.assertEqual(same["near_full_waits"], 4)
        self.assertEqual(same["near_full_opportunities"], 4)
        self.assertEqual(same["full_elixir_waits"], 2 * (MAX_TICKS - 10))
        self.assertEqual(same["full_elixir_opportunities"], same["full_elixir_waits"])
        self.assertEqual(same["max_playable_wait_streak"], MAX_TICKS)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                evaluate(self.idle, self.active, 302, invalid)

    def test_guarded_idle_policy_counts_both_seats_without_counting_opponent(self):
        guarded = LanePolicy(avoid_full_wait=True).eval()
        guarded.load_state_dict(self.idle.state_dict())
        report = evaluate(self.idle, guarded, 302, 1)
        for key in ("vs_initial", "vs_random", "vs_scripted"):
            stats = report[key]
            self.assertGreater(stats["full_elixir_opportunities"], 0)
            self.assertEqual(stats["full_elixir_waits"], 0)
            self.assertEqual(stats["near_full_waits"], stats["near_full_opportunities"])
            self.assertEqual(stats["max_playable_wait_streak"], 10)

    def test_scripted_defends_and_saves_for_hog(self):
        game = Arena(303)
        game.hands[0] = [list(HOG).index(card) for card in
                         ("Cannon", "Hog Rider", "Skeletons", "The Log")]
        game.guard[1] = [10, 0]
        self.assertEqual(_scripted(game.observe(0), game.legal(0)), 4)
        game.elixir[0] = 3
        self.assertEqual(_scripted(game.observe(0), game.legal(0)), 0)
        game.incoming[0] = [0, 24]
        self.assertEqual(_scripted(game.observe(0), game.legal(0)), 2)
