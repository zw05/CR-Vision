import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from simulator.pilot8_notebook import build


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "Requires NumPy and PyTorch")
class Pilot8Tests(unittest.TestCase):
    def test_portable_comparison_preserves_pilot7(self):
        import torch
        from simulator.learning import LanePolicy
        from simulator.pilot4 import PILOT_SEEDS

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), torch.random.fork_rng(devices=[]):
            output = Path(tmp)
            torch.manual_seed(8)
            models = {s: LanePolicy(strategic=True, efficient=True) for s in PILOT_SEEDS}
            with torch.no_grad():
                for model in models.values():
                    model.actor[-1].bias.fill_(-4)
            scope = {}
            for cell in build()["cells"]:
                if cell["cell_type"] != "code":
                    continue
                if cell["id"] == "run":
                    scope.update(INPUT=tmp, OUTPUT=output, PAIRS=1, FIRST_OPENING=99001,
                                 _load_efficiency=lambda inputs, games: (models, {}))
                exec("".join(cell["source"]), scope)
            report = json.loads((output / "summary.json").read_bytes())
            self.assertEqual(len(report["groups"]["new"]), 2)
            self.assertEqual(len(report["groups"]["familiar"]), 6)
            self.assertEqual(len(report["rules"]), 8)
            for name in report["rules"]:
                records = json.loads((output / f"{name}.json").read_bytes())
                self.assertEqual(records["rules"][0]["seed"], 99001)
                changes = []
                for s, variants in report["results"].items():
                    for arm, results in variants.items():
                        opening, = records[s][arm]
                        self.assertEqual(opening["seed"], 99001)
                        self.assertEqual(opening["score"], results[name]["score"])
                        self.assertEqual(opening["wait8_decisions"], results[name]["wait8_decisions"])
                        self.assertEqual(results[name]["games"], 2)
                    changes.append(variants["waiting"][name]["score"] - variants["defense"][name]["score"])
                delta = report["contrasts"]["waiting_minus_defense"][name]["delta"]["score"]
                self.assertAlmostEqual(delta, sum(changes) / len(changes))
            with torch.inference_mode():
                for arm in ("pilot5", "defense", "combined"):
                    prior = scope["_evaluate_arm"](scope["_cached_pick"](models[26]),
                        scope["_cached_pick"](scope["rules_only"](models[26])), arm,
                        scope["UNSEEN"]["punish"], 99001, 1)
                    current = report["results"]["26"][arm]["punish"]
                    for key in ("score", "damage_taken", "cards", "waits", "timely_defenses"):
                        self.assertEqual(prior[key], current[key])
            with self.assertRaises(ValueError):
                scope["run_pilot8"](tmp, output, seed=71000)
