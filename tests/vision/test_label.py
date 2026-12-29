import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vision.label import label
from data_pipeline.decks import HOG, deck_id


class PlayerLabels(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "annotations").mkdir()
        (self.root / "annotations/demo.json").write_bytes(Path("tests/web/recording.json").read_bytes())
        self.folder = self.root / "extracted_frames/demo"
        self.folder.mkdir(parents=True)
        self.frame = dict(row=3, action_ms=12400, action="Cannon", frame_ms=12300, size=[720, 1280])
        # Only the header is read to check image dimensions.
        (self.folder / "3.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 720, 1280))

    def save(self, **changes):
        (self.folder / "manifest.json").write_text(json.dumps({"frames": [self.frame]}), encoding="utf8")
        options = dict(hand=["Cannon", "Hog Rider", "Ice Spirit", "Fireball"],
                       next_card="Skeletons", elixir=5, x=[120, 240, 360, 480])
        return label(self.root, "demo", 3, **(options | changes))

    def test_saves_once(self):
        path = self.save()
        self.assertEqual(path, self.folder / "3.json")
        data = json.loads(path.read_bytes())
        self.assertEqual(data["hand"][0], dict(x=120, value="Cannon", confidence=1, missing_reason=None))
        self.assertEqual(data["t_ms"], 12300)
        with self.assertRaises(FileExistsError):
            self.save(elixir=8)
        self.assertEqual(json.loads(path.read_bytes()), data)

    def test_custom_costs_and_variable_hand(self):
        deck = HOG.copy()
        del deck["Hog Rider"]
        deck["Copy"] = "variable"
        deck["Cannon"] = 5
        path = self.root / "annotations/demo.json"
        path.write_text(json.dumps(json.loads(path.read_bytes()) | {"deck": deck}))
        hand = ["Cannon", "Copy", "Ice Spirit", "Fireball"]
        with self.assertRaisesRegex(ValueError, "player's deck"):
            self.save()
        with self.assertRaisesRegex(ValueError, "variable"):
            self.save(hand=hand)
        with self.assertRaisesRegex(ValueError, "affordable"):
            self.save(hand=hand, hand_costs=[5, 4, 1, 4], elixir=4)
        for costs in ([3, 2, 1, 4], [5, 20, 1, 4], [5, False, 1, 4], [5, 3]):
            with self.assertRaisesRegex(ValueError, "costs"):
                self.save(hand=hand, hand_costs=costs)
        saved = json.loads(self.save(hand=hand, hand_costs=[5, 3, 1, 4]).read_bytes())
        self.assertEqual(saved["deck_id"], deck_id(dict(reversed(deck.items()))))
        self.assertEqual(saved["hand_costs"], [5, 3, 1, 4])

    def test_rejects_invalid_hud_and_stale_frames(self):
        for options in [dict(x=[240, 120, 360, 480]), dict(next_card="Cannon"), dict(elixir=2)]:
            with self.assertRaises(ValueError):
                self.save(**options)
        for field, value in [("action_ms", 13000), ("frame_ms", 12400), ("size", [480, 640])]:
            before = self.frame[field]
            self.frame[field] = value
            with self.assertRaises(ValueError):
                self.save()
            self.frame[field] = before
        self.assertFalse((self.folder / "3.json").exists())
