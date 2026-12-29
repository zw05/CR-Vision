import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from data_pipeline.kaggle import export, read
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
