import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from simulator.selfplay_notebook import build


class SelfPlayNotebookTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Requires PyTorch and NumPy")
    def test_single_run_uses_fixed_policy_and_keeps_before_scores(self):
        from simulator.pilot import run_pilot

        with TemporaryDirectory() as tmp:
            report = run_pilot(tmp, seed=26, games=4, pairs=1)
            self.assertTrue(report["training"]["avoid_full_wait"])
            self.assertEqual(report["before"]["seed"], 30)
            self.assertEqual(report["after"]["seed"], 30)
            self.assertEqual(report["example"]["seed"], 30)
            with self.assertRaises(ValueError):
                run_pilot(tmp, seed=26, games=4, pairs=1, eval_seed=29)

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Requires PyTorch and NumPy")
    def test_portable_pilot(self):
        scope = {}
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            for cell in build()["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"])
                    self.assertNotIn("from simulator.", code)
                    self.assertNotIn("from data_pipeline.", code)
                    exec(code, scope)
                    if cell["id"] == "settings":
                        scope.update(OUTPUT=tmp, SEEDS=[26, 1026], GAMES=8, PAIRS=2)
            comparison = json.loads((Path(tmp) / "comparison.json").read_bytes())
            self.assertEqual([(r["seed"], r["arm"]) for r in comparison["runs"]],
                             [(26, "v2"), (26, "strategic"), (1026, "v2"), (1026, "strategic")])
            for run in comparison["runs"]:
                path = Path(tmp) / str(run["seed"]) / run["arm"]
                policy = scope["load_policy"](path / "policy.npz")
                self.assertTrue(policy.avoid_full_wait)
                self.assertEqual(policy.strategic, run["arm"] == "strategic")
                self.assertEqual(run["training"]["opponents"], dict(self=4, rush=2, counter=2)
                                 if policy.strategic else dict(self=8, rush=0, counter=0))
                self.assertEqual(run["evaluation"]["seed"], comparison["eval_seed"])
                if policy.avoid_full_wait:
                    self.assertEqual(run["training"]["full_elixir_waits"], 0)
                    self.assertEqual(run["example"]["full_elixir_waits"], 0)
                    for key, row in run["evaluation"].items():
                        if key.startswith("vs_"):
                            self.assertEqual(row["full_elixir_waits"], 0)
            for seeds, first_eval in [([1, 1], 100), ([1, 20], 27)]:
                with self.assertRaises(ValueError):
                    scope["compare_seeds"](tmp, seeds, 8, 2, first_eval)
            path = Path(tmp) / "26" / "strategic"
            report = json.loads((path / "metrics.json").read_bytes())
            self.assertEqual(report["training"]["games"], 8)
            self.assertGreaterEqual(report["after"]["seed"], report["seed"] + 8)
            self.assertEqual(report["after"]["vs_initial"]["games"], 4)
            self.assertTrue((path / "policy.npz").is_file())
            example = json.loads((path / "replay.json").read_bytes())
            arena = scope["Arena"](example["seed"])
            for actions in example["actions"]:
                arena.step(*actions)
            self.assertTrue(arena.done)
            self.assertEqual((arena.winner, arena.hp), (example["winner"], example["hp"]))
