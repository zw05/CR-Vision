import csv
import json
from importlib.util import find_spec
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from data_pipeline.kaggle import export, read
from data_pipeline.decks import deck_id
from vision.observations import reading

TESTS = Path(__file__).resolve().parents[1]


def save(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


class KaggleExport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reviewed = self.root / "reviewed.json"
        self.zip = self.root / "out.zip"
        self.entries = []
        (self.root / "annotations").mkdir()
        for i, split in enumerate(("train", "validation", "test")):
            match = f"private-{i}"
            self.entries.append(dict(match_id=match, split=split, authorized=True, reviewed=True,
                                     player_id=f"p{i}", duplicate_id=f"group{i}"))
            folder = self.root / "extracted_frames" / match
            folder.mkdir(parents=True)
            label = read(TESTS / "vision/frame.json") | {"match_id": match}
            frame = dict(row=3, action_ms=12400, action="Cannon", frame_ms=12300, size=label["size"])
            save(folder / "manifest.json", dict(video_sha256=str(i)*64, frames=[
                frame, frame | {"row": 4, "action_ms": 13000}]))
            if split == "test":
                continue  # Holdout annotations and labels are deliberately absent.
            source = read(TESTS / "web/recording.json")
            source["annotations"].append(source["annotations"][2] | {"seconds": 13})
            source["annotations"].append(source["annotations"][2] | {"seconds": 14})
            save(self.root / "annotations" / f"{match}.json", source)
            save(folder / "4.json", label | {"row": 4})
            label["hand"][1].update(reading("Hog Rider"))
            save(folder / "3.json", label)
        self.train = self.root / "extracted_frames/private-0"

    def build(self, within_player=False):
        save(self.reviewed, self.entries)
        return export(self.root, self.reviewed, self.zip, within_player)

    def test_minimal_archive_and_locked_test(self):
        report = self.build()
        self.assertEqual(report["schema"], "card-choice.v1")
        self.assertEqual(report["rows"], {"train": 1, "validation": 1})
        self.assertEqual(report["skipped"], dict(opponent=2, wait=2, incomplete=2, unlabeled=2))
        with ZipFile(self.zip) as archive:
            self.assertEqual(set(archive.namelist()), {"train.csv", "validation.csv", "manifest.json"})
            self.assertEqual(json.loads(archive.read("manifest.json")), report)
            for split in ("train", "validation"):
                self.assertEqual(archive.read(split + ".csv"),
                                 b"hand_1,hand_2,hand_3,hand_4,next_card,elixir,action\n"
                                 b"Cannon,Hog Rider,Ice Spirit,Fireball,Skeletons,5,Cannon\n")
        with self.assertRaises(FileExistsError):
            self.build()

    def add_custom(self):
        deck = {"Cannon": 6, "Comet": "variable", "Ice Spirit": 1, "Fireball": 4,
                "Skeletons": 1, "Shield": 2, "Thunder": 4, "Cloud": 3}
        for i, split in [(3, "train"), (4, "validation")]:
            match = f"private-{i}"
            self.entries.append(dict(match_id=match, split=split, authorized=True, reviewed=True,
                                     player_id=f"player{i}", duplicate_id=f"source{i}"))
            folder = self.train.parent / match
            folder.mkdir()
            source = read(TESTS / "web/recording.json") | {"deck": deck}
            source["annotations"][2]["action"] = "Comet"
            save(self.root / "annotations" / f"{match}.json", source)
            frame = read(self.train / "manifest.json")["frames"][0] | {"action": "Comet"}
            save(folder / "manifest.json", dict(video_sha256=str(i)*64, frames=[frame]))
            label = read(self.train / "3.json")
            label["hand"][1].update(reading("Comet"))
            save(folder / "3.json", label | dict(match_id=match, deck_id=deck_id(deck),
                                                 hand_costs=[6, i, 1, 4]))
        return deck_id(deck)

    def test_mixed_decks_and_costs(self):
        key = self.add_custom()
        report = self.build()
        self.assertEqual(report["schema"], "card-choice.v2")
        self.assertEqual(set(report["decks"]), {"hog-2.6", key})
        self.assertEqual(report["rows"], {"train": 2, "validation": 2})
        with ZipFile(self.zip) as archive:
            for split, cost in [("train", "3"), ("validation", "4")]:
                raw = archive.read(split + ".csv").decode()
                self.assertNotIn("private-", raw)
                hog, custom = list(csv.DictReader(raw.splitlines()))
                self.assertEqual((hog["deck_id"], hog["cost_1"]), ("hog-2.6", "3"))
                self.assertEqual((custom["deck_id"], custom["cost_1"], custom["cost_2"]), (key, "6", cost))

    def test_recheck_deck_snapshot_and_affordability(self):
        self.add_custom()
        path = self.train.parent / "private-3/3.json"
        original = read(path)
        for change in ({"deck_id": "hog-2.6"}, {"hand_costs": [6, 7, 1, 4]},
                       {"hand_costs": [3, 3, 1, 4]}, {"next_card": reading("Hog Rider")}):
            save(path, original | change)
            with self.assertRaises(ValueError):
                self.build()
            self.assertFalse(self.zip.exists())

    @unittest.skipUnless(find_spec("sklearn"), "optional notebook dependency")
    def test_notebook_on_legacy_and_mixed_exports(self):
        notebook = read(TESTS.parent / "kaggle/card_choice.ipynb")
        for version in (1, 2):
            if version == 1:
                # The classifier needs at least two training actions.
                source = self.root / "annotations/private-0.json"
                notes = read(source)
                notes["annotations"][3]["action"] = "Ice Spirit"
                save(source, notes)
                manifest = read(self.train / "manifest.json")
                manifest["frames"][1]["action"] = "Ice Spirit"
                save(self.train / "manifest.json", manifest)
                save(self.train / "4.json", read(self.train / "3.json") | {"row": 4})
            else:
                key = self.add_custom()
            self.zip = self.root / f"v{version}.zip"
            self.build()
            folder = self.root / f"v{version}"
            with ZipFile(self.zip) as archive:
                archive.extractall(folder)
            env = {"folder_path": folder}
            # Execute only the checked-in notebook, redirecting its two Kaggle paths.
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    code = "".join(cell["source"]).replace('Path("/kaggle/input")', "folder_path")
                    exec(code.replace('Path("/kaggle/working")', "folder_path"), env)
            metrics = read(folder / "metrics.json")
            self.assertEqual(metrics["validation_rows"], version)
            model = read(folder / "card-model.json")
            self.assertEqual(len(model["decks"]), version)
            if version == 2:
                self.assertIn("Comet", model["classes"])
                self.assertEqual(metrics["by_deck"][key]["train_rows"], 1)
                self.assertNotIn("Cannon", env["legal"](env["validation"][1]))

    def test_block_unapproved_or_overlapping_matches(self):
        original = self.entries[0]
        for change in (dict(reviewed=False), dict(authorized=1), dict(match_id="../x"),
                       dict(match_id="private-1"), dict(player_id="P1"), dict(duplicate_id="group2")):
            self.entries[0] = original | change
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.build()
            self.assertFalse(self.zip.exists())
        self.entries[0] = original
        path = self.train / "manifest.json"
        save(path, read(path) | {"video_sha256": "2"*64})
        with self.assertRaisesRegex(ValueError, "video_sha256"):
            self.build()

    def test_one_player_only_by_request(self):
        with self.assertRaisesRegex(ValueError, "single player"):
            self.build(True)
        for item in self.entries:
            item["player_id"] = "only"
        with self.assertRaisesRegex(ValueError, "player_id"):
            self.build()
        self.assertTrue(self.build(True)["within_player"])

    def test_reject_stale_illegal_or_empty_train(self):
        path = self.train / "3.json"
        original = read(path)
        for change in (dict(match_id="other"), dict(row=1), dict(t_ms=12400), dict(size=[721, 1280]),
                       dict(elixir=reading(1)), dict(elixir=reading(None, 0, "obscured"))):
            save(path, original | change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.build()
            self.assertFalse(self.zip.exists())
