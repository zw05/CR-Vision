import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from data_pipeline.decks import HOG
from data_pipeline.hog_video import alpha_candidates, inventory


class HogVideo(unittest.TestCase):
    def test_alpha_manifest(self):
        cards = [c.lower().replace(" ", "_") for c in HOG]
        other = cards[:-1] + ["arrows"]
        clip = dict(stem="match_0", shard="shard-0000", speed_multiplier=4,
                    decks=dict(player0=other, player1=cards))
        lines = [clip, clip, dict(clip, stem="match_1", decks=dict(player0=cards, player1=cards)),
                 dict(clip, stem="match_2", decks=dict(player0=other, player1=other))]
        hits = list(alpha_candidates(map(json.dumps, lines)))
        self.assertEqual([h["sides"] for h in hits], [["player1"], ["player0", "player1"]])
        self.assertEqual(hits[0]["speed_multiplier"], 4)
        for change in (dict(shard="../x"), dict(stem="../clip"), dict(decks=None)):
            with self.assertRaises(ValueError):
                list(alpha_candidates([json.dumps(clip | change)]))

    def test_inventory_is_read_only(self):
        frame = (True, SimpleNamespace(shape=(1600, 720, 3)))
        bad = (False, None)
        good, broken, truncated, unindexed = [Mock() for _ in range(4)]
        good.read.side_effect, good.get.side_effect = [frame, frame], [30, 300]
        broken.read.return_value = bad
        truncated.read.side_effect, truncated.get.side_effect = [frame, bad], [30, 240]
        unindexed.read.return_value = frame
        unindexed.get.side_effect = [float("nan"), 0]
        captures = [good, broken, truncated, unindexed]
        cv2 = SimpleNamespace(VideoCapture=Mock(side_effect=captures), error=RuntimeError,
                              CAP_PROP_FPS=5, CAP_PROP_FRAME_COUNT=7, CAP_PROP_POS_FRAMES=1)
        with tempfile.TemporaryDirectory() as folder, patch.dict("sys.modules", cv2=cv2):
            root = Path(folder)
            (root / "nested").mkdir()
            files = {"a.MP4": b"ok", "b.mov": b"bad", "c.mp4": b"cut", "d.ogv": b"", "e.webm": b"live",
                     "nested/copy.mp4": b"ok", "sidecar.json": b"{}"}
            for name, data in files.items():
                (root / name).write_bytes(data)
            report = inventory(root)
            json.dumps(report, allow_nan=False)
            self.assertEqual({k: (root / k).read_bytes() for k in files}, files)
            self.assertEqual(report["summary"], dict(files=6, accepted=2, rejected=4, duplicates=1,
                             total_bytes=14, accepted_bytes=6, duration_s=10, unknown_duration=1,
                             unverified_last_frame=1, resolutions={"720x1600": 2}))
            self.assertEqual(report["rejected"][-1]["duplicate_of"], "a.MP4")
            self.assertEqual([v["reason"] for v in report["rejected"]],
                             ["first frame unreadable", "last frame unreadable", "empty", "duplicate"])
            good.set.assert_called_once_with(1, 299)
            for capture in captures:
                capture.release.assert_called_once()
