"""Exercise the checked-in notebook on tiny fabricated CPU-only exports."""

import io
import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.decks import HOG

NOTEBOOK = Path(__file__).resolve().parents[2] / "kaggle/hog_pretrain.ipynb"
FIRST = dict(card="Hog Rider", history=[], hand=None, next_card=None,
             elixir=None, delay_ms=None, x=None, y=None)
PLAY = dict(card="Ice Spirit", history=["Hog Rider"], hand=["Ice Spirit", "Cannon", "Fireball", "Ice Golem"],
            next_card="The Log", elixir=1, delay_ms=0, x=0, y=1)


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "optional pretraining dependencies")
class Pretrain(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cells = json.loads(NOTEBOOK.read_bytes())["cells"]

    def run_cells(self, train, validation, *, approved=True):
        data = dict(schema="hog-pretrain.v1", kaggle_authorized=approved,
                    rows=dict(train=len(train), validation=len(validation)))
        (self.root / "hog-manifest.json").write_text(json.dumps(data))
        for split, rows in [("train", train), ("validation", validation)]:
            (self.root / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
        env = dict(OUTPUT=self.root, DEVICE="cpu", EPOCHS=2)
        with redirect_stdout(io.StringIO()):
            for cell in self.cells:
                if cell["cell_type"] == "code":
                    # Preserve the default authorization branch when redirecting the Kaggle mount.
                    code = "".join(cell["source"]).replace('"/kaggle/input"', repr(str(self.root)))
                    exec(code, env)
        return env

    def test_partial_observations_and_safe_reload(self):
        past = PLAY | dict(card="Skeletons", hand=None, elixir=None, next_card=None, delay_ms=1200, x=None, y=None)
        env = self.run_cells([FIRST, PLAY, past], [PLAY | dict(delay_ms=900), past | dict(delay_ms=200)])
        self.assertEqual(env["deck"], HOG)
        report = json.loads((self.root / "hog-metrics.json").read_bytes())
        self.assertEqual(report["all"]["rows"], 2)
        self.assertEqual(report["known_hand"]["rows"], 1)
        self.assertEqual(report["known_hand"]["accuracy"], 1)
        self.assertEqual(report["known_hand"]["frequency"], 1)
        self.assertEqual(report["gap_seconds"]["train_rows"], 2)
        self.assertEqual(report["placement"]["validation_rows"], 1)
        self.assertEqual(report["placement"]["median_mae"], 0)
        policy, heads = env["restore"](self.root / "hog-model.npz")
        self.assertEqual(heads, ["card", "gap_seconds", "placement"])
        # The pre-play state differs, but the prior plays are identical.
        logits, seconds, xy = policy(env["val_x"], env["val_mask"])
        self.assertAlmostEqual(seconds[0].item(), seconds[1].item(), places=5)
        self.assertEqual(logits[0].isfinite().sum().item(), 1)
        self.assertTrue(((xy >= 0) & (xy <= 1)).all())
        encode = env["encode"]
        self.assertEqual(encode(past)[:2], encode(past | dict(card="Fireball", delay_ms=50, x=1, y=0))[:2])
        for bad in [dict(hand=["Ice Spirit"] * 4), dict(card="Cannon"), dict(delay_ms=-1),
                    dict(x=None), dict(y=1.1), dict(next_card="Ice Spirit"), dict(opponent_hand=[])]:
            with self.subTest(change=bad), self.assertRaises(ValueError):
                encode(PLAY | bad)

    def test_untrained_heads_are_unscored(self):
        env = self.run_cells([FIRST, FIRST | dict(card="Cannon")], [PLAY])
        self.assertEqual(env["enabled"], ["card"])
        for key in ("placement", "gap_seconds"):
            self.assertIsNone(env["metrics"][key]["mae"])
            self.assertIsNone(env["metrics"][key]["median_mae"])

    def test_default_rejects_local_only_exports(self):
        for flag in (False, 1):
            with self.assertRaisesRegex(ValueError, "authorization"):
                self.run_cells([FIRST, PLAY], [PLAY], approved=flag)
        self.assertFalse((self.root / "hog-model.npz").exists())
