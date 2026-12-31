import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from simulator.pilot7_notebook import build


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Requires NumPy and PyTorch")
class Pilot7Tests(unittest.TestCase):
    def test_portable_evaluation_reuses_frozen_policies_and_openings(self):
        import torch
        from simulator.learning import LanePolicy, save_policy
        from simulator.pilot4 import PILOT_SEEDS

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            data = Path(tmp) / "pilot5"
            output = Path(tmp) / "out"
            meta = dict(schema="hog-pilot5.v1", games_per_run=512, seed=50000, training={})
            for s in PILOT_SEEDS:
                path = data / str(s) / "efficiency"
                path.mkdir(parents=True)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(s)
                    model = LanePolicy(strategic=True, efficient=True)
                    # Encourage waiting long enough to exercise both substitutions.
                    with torch.no_grad():
                        model.actor[-1].bias.fill_(-4)
                    save_policy(model, path / "policy.npz")
                meta["training"][s] = dict(efficiency=dict(
                    gamma=0.92, games=512, updates=96, opponents=dict(self=256, rush=128, counter=128)))
            (data / "summary.json").write_text(json.dumps(meta))
            scope = {}
            for cell in build()["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"])
                    self.assertNotIn("from simulator.", code)
                    exec(code, scope)
                    if cell["id"] == "settings":
                        scope.update(INPUT=tmp, OUTPUT=output, PAIRS=1, FIRST_OPENING=99000)
            report = json.loads((output / "summary.json").read_bytes())
            self.assertEqual(report["groups"]["new"], ["siege", "blitz"])
            self.assertEqual(len(report["groups"]["familiar"]), 4)
            self.assertFalse(list(output.rglob("*.npz")))
            for opp, baseline in report["rules"].items():
                openings = json.loads((output / f"{opp}.json").read_bytes())
                self.assertEqual(openings["rules"][0]["seed"], 99000)
                deltas = []
                for s, variants in report["results"].items():
                    for arm, table in variants.items():
                        row = table[opp]
                        self.assertEqual(row["games"], 2)
                        self.assertEqual(openings[s][arm][0]["seed"], 99000)
                        self.assertEqual(openings[s][arm][0]["score"], row["score"])
                        self.assertEqual(row["full_elixir_waits"], 0)
                        for key in ("defense", "tempo"):
                            if arm not in (key, "combined"):
                                self.assertEqual(row["substitutions"][key], 0)
                    deltas.append(variants["combined"][opp]["score"] - baseline["score"])
                contrast = report["contrasts"]["combined_minus_rules"][opp]
                self.assertAlmostEqual(contrast["delta"]["score"], sum(deltas) / len(deltas))
            for key in ("defense", "tempo"):
                self.assertGreater(sum(row["substitutions"][key] for variants in report["results"].values()
                                       for row in variants["combined"].values()), 0)
            with self.assertRaises(ValueError):
                scope["run_pilot7"](tmp, output, seed=60000)
