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
                        scope.update(OUTPUT=tmp, GAMES=8, PAIRS=2)
            path = Path(tmp)
            report = json.loads((path / "metrics.json").read_bytes())
            self.assertEqual(report["training"]["games"], 8)
            self.assertEqual(report["before"]["seed"], report["after"]["seed"])
            self.assertGreaterEqual(report["after"]["seed"], report["seed"] + 8)
            self.assertEqual(report["after"]["vs_initial"]["games"], 4)
            self.assertTrue((path / "policy.npz").is_file())
            example = json.loads((path / "replay.json").read_bytes())
            arena = scope["Arena"](example["seed"])
            for actions in example["actions"]:
                arena.step(*actions)
            self.assertTrue(arena.done)
            self.assertEqual((arena.winner, arena.hp), (example["winner"], example["hp"]))
