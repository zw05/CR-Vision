"""Exercise saved clips through recognition, per-play review and mixed export."""
import json
import random
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from data_pipeline.decks import HOG
from data_pipeline.kaggle import export

AVAILABLE = all(find_spec(m) for m in ("av", "PIL", "numpy"))
if AVAILABLE:
    import av
    from PIL import Image
    from vision.scan import HUDReader, REGIONS, accept, boxes, profile_path, reference, scan


def demo(root, custom=False):
    session = ("b" if custom else "a") * 32
    deck = dict(HOG)
    if custom:
        del deck["Cannon"]
        deck["Comet"] = 3
    action = "Comet" if custom else "Cannon"
    source = dict(source="recording", annotations=[])
    if custom:
        source["deck"] = deck
    for name in ("annotations", "recordings", "vision_profiles"):
        (root / name).mkdir(exist_ok=True)
    (root / "annotations" / f"{session}.json").write_text(json.dumps(source))
    # Broad random patterns give each synthetic card a distinct visual identity.
    rng = random.Random(42)
    tiles = {name: Image.frombytes("RGB", (6, 6), rng.randbytes(108)).resize((48, 48))
             for name in deck}
    rects = [(8+60*i, 100, 56+60*i, 148) for i in range(5)] + [(20, 158, 280, 174)]
    profile = dict(templates={name: [reference(tile)] for name, tile in tiles.items()},
                   filled=[203, 43, 201], empty=[30, 29, 48],
                   regions={key: [x/320, y/180, u/320, v/180]
                            for key, (x,y,u,v) in zip(REGIONS, rects)})
    profile_path(root, deck).write_text(json.dumps(profile))
    scale = 2 if custom else 1
    fmt, codec = ("webm", "libvpx") if custom else ("mp4", "mpeg4")
    with av.open(str(root / "recordings" / f"{session}.{fmt}"), "w", format=fmt) as video:
        stream = video.add_stream(codec, rate=20)
        stream.cctx.width, stream.cctx.height = 320*scale, 180*scale
        for i in range(60):
            hand = [action, "Ice Spirit", "Hog Rider", "Fireball", "Skeletons"]
            meter = 7
            if i >= 20:
                hand[0], hand[4], meter = "Skeletons", "The Log", 4
            if i >= 40:
                hand[1], hand[4], meter = "The Log", "Musketeer", 3
            image = Image.new("RGB", (320, 180), "#233140")
            for name, rect in zip(hand, rects):
                image.paste(tiles[name], rect)
            image.paste(tuple(profile["empty"]), rects[-1])
            image.paste(tuple(profile["filled"]), (20, 158, 20+26*meter, 174))
            video.mux(stream.encode(av.VideoFrame.from_image(image.resize((320*scale, 180*scale)))))
        video.mux(stream.encode())
    return session


@unittest.skipUnless(AVAILABLE, "optional vision dependencies")
class Scans(unittest.TestCase):
    def test_saved_videos_to_reviewed_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries, runs = [], []
            for custom, split in [(False, "train"), (True, "validation")]:
                session = demo(root, custom)
                folder = scan(root, session)
                runs.append(folder)
                original = root / "annotations" / f"{session}.json"
                self.assertEqual(json.loads(original.read_bytes())["annotations"], [])
                info = json.loads((folder / "manifest.json").read_bytes())
                self.assertEqual(info["samples"], 30)
                self.assertEqual(len(info["frames"]), 2, info)
                first, second = info["frames"]
                self.assertEqual(first["action"], "Comet" if custom else "Cannon")
                self.assertEqual(second["action"], "Ice Spirit")
                self.assertEqual((first["frame_ms"], first["action_ms"]), (900, 1000))
                self.assertTrue((folder / "1.png").is_file())
                self.assertTrue((folder / "1.after.png").is_file())
                self.assertGreater(first["after_ms"], first["action_ms"])
                self.assertFalse((folder / "1.json").exists())
                entries.append(dict(match_id=session, vision_run=folder.name, split=split, player_id=session,
                                    duplicate_id=session, reviewed=True, authorized=True))
            reviewed, output = root / "reviewed.json", root / "dataset.zip"
            reviewed.write_text(json.dumps(entries))
            with self.assertRaisesRegex(ValueError, "unconfirmed"):
                export(root, reviewed, output)
            for run in runs:
                accept(run, 1)
                with self.assertRaises(FileExistsError):
                    accept(run, 1)
            report = export(root, reviewed, output)
            self.assertEqual(report["rows"], {"train": 1, "validation": 1})
            self.assertEqual(report["skipped"], {"unconfirmed": 2})
            with ZipFile(output) as archive:
                self.assertIn(b"Comet,Ice Spirit,Hog Rider,Fireball,Skeletons,7,Comet", archive.read("validation.csv"))
            label = runs[0] / "1.json"
            confirmed = json.loads(label.read_bytes())
            for change in (dict(confirmed=False), dict(deck_id="other-deck")):
                label.write_text(json.dumps(confirmed | change))
                with self.assertRaisesRegex(ValueError, "missing vision confirmation or deck mismatch"):
                    export(root, reviewed, root / "rejected.zip")
            entries[0]["vision_run"] = "../other"
            reviewed.write_text(json.dumps(entries))
            with self.assertRaisesRegex(ValueError, "invalid vision_run"):
                export(root, reviewed, root / "rejected.zip")
            self.assertNotEqual(scan(root, session), runs[-1])
            self.assertTrue((runs[-1] / "1.json").is_file())

    def test_calibration_checks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = demo(root)
            path = profile_path(root, HOG)
            profile = json.loads(path.read_bytes())
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Calibrate"):
                scan(root, session)
            profile["regions"]["Slot 2"] = profile["regions"]["Slot 1"]
            with self.assertRaisesRegex(ValueError, "left to right"):
                boxes(profile, (320, 180))
            profile["templates"]["Cannon"] = profile["templates"]["Hog Rider"]
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                HUDReader(profile, HOG)
