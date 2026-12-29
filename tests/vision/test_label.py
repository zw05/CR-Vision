import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from vision.label import label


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
