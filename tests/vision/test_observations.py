import unittest
import json
from pathlib import Path

from data_pipeline.importer import normalize
from vision.observations import join, observation, reading


class Frames(unittest.TestCase):
    def test_review_join(self):
        tests = Path(__file__).resolve().parents[1]
        frame = json.loads((tests / "vision/frame.json").read_text())
        markers = normalize(json.loads((tests / "web/recording.json").read_text()), "synthetic-web")
        self.assertEqual(join(markers, frame)["frame_ms"], 12300)
        self.assertIsNone(markers[2]["obs"]["hand"])
        for invalid in (markers[:2], markers + markers):
            with self.assertRaises(ValueError):
                join(invalid, frame)

    def setUp(self):
        self.marker = dict(match_id="a", actor="Player", t_ms=12400, provenance={"row": 3})
        self.frame = dict(match_id="a", actor="Player", t_ms=12300, size=[720, 1280],
                          hand=[dict(x=i*140, **reading(card)) for i, card in
                                enumerate(["Cannon", "Ice Spirit", "Fireball", "The Log"], 1)],
                          next_card=reading("Hog Rider"), elixir=reading(0))

    def test_resolution_and_order(self):
        expected = observation(self.marker, self.frame)
        self.frame["size"] = [1080, 1920]
        self.frame["hand"].reverse()
        for slot in self.frame["hand"]:
            slot["x"] = slot["x"] * 3 // 2
        self.assertEqual(observation(self.marker, self.frame)["hand"], expected["hand"])

    def test_bounds(self):
        for n in (0, 10):
            self.frame["elixir"] = reading(n)
            self.assertEqual(observation(self.marker, self.frame)["elixir"]["value"], n)
        for n in (-1, 11, True, float("nan")):
            self.frame["elixir"] = reading(n)
            with self.assertRaises(ValueError):
                observation(self.marker, self.frame)

    def test_missing(self):
        self.frame["hand"][1] = dict(x=280, **reading(None, 0, "obscured"))
        self.frame["elixir"] = reading(None, 0, "cropped")
        obs = observation(self.marker, self.frame)
        self.assertIsNone(obs["hand"][1]["value"])
        self.assertEqual(obs["hand"][1]["missing_reason"], "obscured")
        self.assertIsNone(obs["elixir"]["value"])
        with self.assertRaises(ValueError):
            reading(None)

    def test_rotation_and_identity(self):
        before = observation(self.marker, self.frame)
        self.frame["hand"][0].update(self.frame["next_card"])
        for changes in (dict(t_ms=12400), dict(t_ms=12401), dict(actor="Opponent"),
                        dict(match_id="other")):
            with self.assertRaises(ValueError):
                observation(self.marker, self.frame | changes)
        self.assertEqual(before["hand"][0]["value"], "Cannon")
        self.assertEqual(before["row"], 3)
        self.assertNotIn("enemy", observation(self.marker, self.frame | {"enemy": "secret"}))
        with self.assertRaises(ValueError):
            observation(self.marker | {"actor": "Opponent"}, self.frame)
