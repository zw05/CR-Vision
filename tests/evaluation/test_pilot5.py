import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from simulator.pilot5_notebook import build


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Requires NumPy and PyTorch")
class Pilot5Tests(unittest.TestCase):
    def test_switches_only_one_cost_category(self):
        from simulator.arena import Arena
        from simulator.pilot5 import _substitute
        game = Arena(7)
        game.hands[0] = [0, 1, 2, 3]
        for move, alt, relation in [(1, 0, -1), (7, 1, 1), (1, 4, 0)]:
            for mode in (-1, 0, 1):
                policy = _substitute(lambda *_: move, lambda *_: alt, mode)
                self.assertEqual(policy(game.observe(0), game.legal(0)), alt if mode == relation else move)

    def test_notebook_comparison(self):
        import torch
        from simulator.learning import LanePolicy, load_policy, save_policy
        from simulator.pilot4 import PILOT_SEEDS
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp) / "selfplay"
            output = Path(tmp) / "pilot5"
            for s in PILOT_SEEDS:
                path = root / str(s) / "strategic"
                path.mkdir(parents=True)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(s)
                    save_policy(LanePolicy(strategic=True), path / "policy.npz")
            (root / "comparison.json").write_text(json.dumps(dict(
                seeds=PILOT_SEEDS, eval_seed=20000, games=512, pairs=50)))
            scope = {}
            for cell in build()["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"])
                    self.assertNotIn("from simulator.", code)
                    exec(code, scope)
                    if cell["id"] == "settings":
                        scope.update(INPUT=tmp, OUTPUT=output, GAMES=16, PAIRS=1)
            report = json.loads((output / "summary.json").read_bytes())
            self.assertEqual(len(json.loads((output / "diagnosis.json").read_bytes())), 7)
            self.assertEqual(len(list(output.rglob("policy.npz"))), 6)
            self.assertEqual(len(report["contrasts"]), 5)
            for s, arms in report["results"].items():
                self.assertEqual(set(arms), {"pilot3", "efficiency", "frozen"})
                self.assertEqual(arms["frozen"]["economist"]["seed"], 50000)
                self.assertEqual(report["training"][s]["frozen"]["opponents"]["frozen"], 4)
                self.assertTrue(load_policy(output / s / "frozen/policy.npz").efficient)
            with self.assertRaises(ValueError):
                scope["run_pilot5"](tmp, output, seed=40000)
