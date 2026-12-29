import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data_pipeline.importer import normalize

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PIPELINE = FIXTURES.parents[2] / "data_pipeline"


def example(name="review"):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


class TestImport(unittest.TestCase):
    def test_examples(self):
        schema = json.loads((PIPELINE / "schema.json").read_text(encoding="utf-8"))
        for name in ("review", "practice"):
            lines = (FIXTURES / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
            rows = normalize(example(name), f"demo-{name}")
            self.assertEqual(rows, list(map(json.loads, lines)))
            for row in rows:
                self.assertEqual(set(row), set(schema["required"]))
                self.assertFalse(row["training_eligible"])

    def test_unknown_and_zero(self):
        data = example()
        data["source"] = "live-screen"
        a, b, c = normalize(data, "m")
        self.assertEqual(a["t_ms"], 12400)
        self.assertEqual(a["t_ms"] / 1000, 12.4)
        self.assertEqual(b["target"]["action"], "Example card")
        self.assertIsNone(b["obs"]["elixir"])
        self.assertEqual(c["obs"]["elixir"], 0)
        self.assertIsNone(c["target"]["lane"])

    def test_ties_and_stable_sort(self):
        data = example()
        data["annotations"].reverse()
        rows = normalize(data, "m")
        self.assertEqual([r["provenance"]["row"] for r in rows], [2, 3, 1])

    def test_range_errors(self):
        data = example()
        data["annotations"][0]["seconds"] = -0.1
        data["annotations"][2]["elixir"] = 11
        with self.assertRaisesRegex(ValueError, r"2 rejected of 3\nrow 1: seconds.*\nrow 3: elixir"):
            normalize(data, "m")

    def test_require_id(self):
        data = example()
        with self.assertRaisesRegex(ValueError, "match_id"):
            normalize(data)
        data["match_id"] = "abc"
        self.assertEqual(normalize(data)[0]["match_id"], "abc")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            normalize(data, "xyz")

    def test_practice_no_future_inputs(self):
        data = example("practice")
        first = normalize(data, "p")[0]
        data["result"] = "Azure wins"
        data["plays"][1]["card"] = "Different card"
        data["plays"][0]["after"] = 9
        self.assertEqual(first, normalize(data, "p")[0])
        self.assertEqual(first["target"]["route"], "North")
        self.assertIsNone(first["target"]["lane"])
        self.assertEqual(first["obs"], dict(elixir=5.18, hand=None, next_card=None, board=None))

    def test_repeat_cli_no_append_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.jsonl"
            cmd = [sys.executable, "-B", PIPELINE / "importer.py",
                   FIXTURES / "review.json", out, "--match-id", "demo-review"]
            for _ in range(2):
                subprocess.run(cmd, check=True, capture_output=True)
            original = out.read_bytes()
            self.assertEqual(len(original.splitlines()), 3)
            cmd[-1] = "different"
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(out.read_bytes(), original)
