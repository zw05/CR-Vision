"""No public gameplay, persistent training data, network or Kaggle account required."""
import io
import json
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_pipeline import hog_cloud as cloud
from data_pipeline.hog import convert
from data_pipeline.hog_notebook import build
from test_hog import il_sample


class CloudPreparation(unittest.TestCase):
    def test_gates_before_access(self):
        with patch.object(cloud, "remote") as api:
            for source, ref, cloud_ok, train in [
                ("katacr", "ref", True, True), ("il", "", True, True),
                ("il", "ref", 1, True), ("il", "ref", True, False),
                ("replays", "ref", True, "yes"), ("videos", "ref", False, False),
            ]:
                with self.assertRaises(ValueError):
                    cloud.authorize(source, ref, cloud_ok, train)
            api.assert_not_called()
        with self.assertRaises(ValueError):
            cloud.attached(Path.cwd())

    def test_match_isolation_duplicate_and_privacy(self):
        records = list(cloud.demo_records())
        records.append(dict(records[0], match_id="renamed-private-copy"))
        records.append(dict(records[1], match_id="same-match", duplicate_id=records[1]["match_id"]))
        records[-1]["events"] = records[-1]["events"][:4]
        with TemporaryDirectory() as tmp, patch.object(cloud, "authorize") as auth:
            root = Path(tmp)
            report = cloud.prepare(records, root, "replays", "private-proof", True, True)
            auth.assert_called_once_with("replays", "private-proof", True, True)
            self.assertEqual(report["skipped"], {"duplicate": 2})
            self.assertGreater(report["matches"]["test"], 0)
            self.assertEqual(sum(report["matches"].values()), 40)
            self.assertFalse((root / "test.jsonl").exists())
            for path in root.iterdir():
                self.assertNotIn("private", path.read_text())
                self.assertNotIn("demo-", path.read_text())
            for split in ("train", "validation"):
                rows = [json.loads(line) for line in (root / f"{split}.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 8 * report["matches"][split])
                for row in rows:
                    self.assertEqual(cloud.assignment(f"demo-{round(40*row['x'])}"), split)
            with self.assertRaises(FileExistsError):
                cloud.prepare([], root, "replays", "private-proof", True, True)

    def test_bad_shard_never_reaches_parser(self):
        checks = "".join("0"*64 + f"  actions/part-{i:06}.parquet\n" for i in range(64))
        with patch.object(cloud, "remote", side_effect=[io.BytesIO(checks.encode()), io.BytesIO(b"bad")]):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                next(cloud.il_shards("actions"))

    @unittest.skipUnless(find_spec("pyarrow"), "optional Parquet dependency")
    def test_parquet_join(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        sample = il_sample()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in [("replays", [sample["replay"]]), ("actions", sample["actions"])]:
                pq.write_table(pa.Table.from_pylist(rows), root / name)
            combined = list(cloud.il_records(lambda name: [root / name]))
            self.assertEqual(len(combined), 1)
            self.assertEqual(convert(combined[0]), convert(sample))

    @unittest.skipUnless(find_spec("torch") and find_spec("pyarrow"), "optional pretraining dependencies")
    def test_portable_notebook(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch("urllib.request.urlopen") as fetch:
            env = {"DEVICE": "cpu"}
            for cell in build()["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"]).replace('"/kaggle/working"', repr(tmp))
                    exec(code, env)
            fetch.assert_not_called()
            self.assertFalse(env["INPUT"].exists())
            self.assertEqual(set(p.name for p in (Path(tmp) / "demo").iterdir()),
                             {"hog-model.npz", "hog-metrics.json", "run-summary.json"})
            self.assertEqual(env["enabled"], ["card", "gap_seconds", "placement"])
            self.assertEqual(env["summary"]["source"], "demo")
            self.assertTrue(env["summary"]["import_validation"]["mismatched_tag_rejected"])
            for task in ("placement", "gap_seconds"):
                scores = env["metrics"][task]
                self.assertLess(scores["mae"], scores["median_mae"])
