import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from simulator.pilot4_notebook import build

HAS_TORCH = find_spec("numpy") and find_spec("torch")
if HAS_TORCH:
    import torch

    from simulator.learning import LanePolicy, save_policy
    from simulator.pilot4 import PILOT_SEEDS, rules_only, run_pilot4, summarize_pairs


@unittest.skipUnless(HAS_TORCH, "Requires NumPy and PyTorch")
class Pilot4Tests(unittest.TestCase):
    def test_ablation_only_changes_actor(self):
        model = LanePolicy(strategic=True)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        rules = rules_only(model)
        self.assertTrue(rules.strategic and rules.avoid_full_wait)
        self.assertTrue(all(torch.count_nonzero(v) == 0 for v in rules.actor.parameters()))
        torch.testing.assert_close(model.critic.state_dict(), rules.critic.state_dict())
        torch.testing.assert_close(model.state_dict(), before)
        for invalid in (LanePolicy(), LanePolicy(False, True)):
            with self.assertRaises(ValueError):
                rules_only(invalid)

    def test_average_within_opening_before_bootstrap(self):
        rows = []
        for sign in (1, -1):
            def metrics(x):
                return dict(score=x, win_rate=x, mean_hp_diff=x)
            rows.append(dict(seed=40000, pairs=2, openings=[metrics(sign), metrics(-sign)],
                             delta=metrics(0), rules=metrics(0), trained=metrics(0)))
        self.assertEqual(summarize_pairs(rows)["ci95"]["score"], [0, 0])
        rows[1]["seed"] += 1
        with self.assertRaises(ValueError):
            summarize_pairs(rows)

    def test_portable_notebook_and_separate_outputs(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "inputs" / "notebooks" / "selfplay"
            output = Path(tmp) / "evaluation"
            with self.assertRaises(ValueError):
                run_pilot4(tmp, output)
            for seed in PILOT_SEEDS:
                path = data / str(seed) / "strategic"
                path.mkdir(parents=True)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    save_policy(LanePolicy(strategic=True), path / "policy.npz")
            (data / "comparison.json").write_text(json.dumps(dict(
                seeds=PILOT_SEEDS, games=512, pairs=50, eval_seed=20000)))
            with self.assertRaises(ValueError):
                run_pilot4(tmp, output, seed=20000)
            scope = {}
            for cell in build()["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"])
                    self.assertNotIn("from simulator.", code)
                    exec(code, scope)
                    if cell["id"] == "settings":
                        scope.update(INPUT=tmp, OUTPUT=output, PAIRS=1)
            report = json.loads((output / "summary.json").read_text())
            self.assertEqual(report["games"], 48)
            self.assertEqual(len(report["results"]), 12)
            self.assertEqual(len(json.loads((output / "openings.json").read_text())), 12)
            for row in report["results"]:
                if row["opponent"] == "frozen":
                    self.assertNotEqual(row["opponent_checkpoint"], row["checkpoint"])
                if row["opponent"] == "tactics":
                    self.assertEqual(row["rules"]["score"], 0.5)
            self.assertFalse(list(output.glob("*.npz")))
