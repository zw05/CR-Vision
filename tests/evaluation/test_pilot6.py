import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from simulator.pilot6_notebook import build


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Requires NumPy and PyTorch")
class Pilot6Tests(unittest.TestCase):
    def test_private_notebook_uses_matched_inputs_and_fresh_deals(self):
        import torch
        from simulator.learning import LanePolicy, save_policy
        from simulator.pilot4 import PILOT_SEEDS

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            data = Path(tmp) / "inputs" / "pilot5"
            output = Path(tmp) / "out"
            meta = dict(schema="hog-pilot5.v1", games_per_run=16, seed=50000, training={})
            for s in PILOT_SEEDS:
                path = data / str(s) / "efficiency"
                path.mkdir(parents=True)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(s)
                    save_policy(LanePolicy(strategic=True, efficient=True), path / "policy.npz")
                meta["training"][str(s)] = dict(efficiency=dict(
                    gamma=0.92, games=16, updates=3, opponents=dict(self=8, rush=4, counter=4)))
            (data / "summary.json").write_text(json.dumps(meta))
            scope = {}
            for cell in build()["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"])
                    self.assertNotIn("from simulator.", code)
                    exec(code, scope)
                    if cell["id"] == "settings":
                        scope.update(INPUT=tmp, OUTPUT=output, GAMES=16, PAIRS=1,
                                     FIRST_OPENING=70000, DIAGNOSTIC_PAIRS=1)
            report = json.loads((output / "summary.json").read_bytes())
            self.assertEqual(len(list(output.rglob("policy.npz"))), 3)
            self.assertEqual(len(json.loads((output / "overrides.json").read_bytes())), 6)
            self.assertEqual(len(report["rules"]), 4)
            self.assertEqual(len(report["results"]), 3)
            self.assertEqual(len(report["contrasts"]), 3)
            for s, training in report["training"].items():
                self.assertEqual(training["gamma"], 1)
                self.assertEqual(training["opponents"], meta["training"][s]["efficiency"]["opponents"])
                for group in report["results"][s].values():
                    self.assertTrue(all(r["seed"] == 70000 for r in group.values()))
            for key in report["contrasts"]["revised_minus_rules"]:
                def delta(comparison):
                    return report["contrasts"][comparison][key]["delta"]["score"]
                self.assertAlmostEqual(delta("revised_minus_rules"),
                                       delta("revised_minus_pilot5") + delta("pilot5_minus_rules"))
            with self.assertRaises(ValueError):
                scope["run_pilot6"](tmp, output, seed=50000)
            with self.assertRaises(ValueError):
                scope["run_pilot6"](tmp, output, games=32)
