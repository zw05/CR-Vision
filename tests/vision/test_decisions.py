import unittest

from data_pipeline.decks import HOG
from vision.decisions import detect
from vision.observations import reading


START = ("Cannon", "Hog Rider", "Fireball", "Ice Spirit", "Skeletons")
AFTER = ("Skeletons", "Hog Rider", "Fireball", "Ice Spirit", "The Log")


def sample(t, cards=START, meter=5):
    return dict(t_ms=t, hand=[reading(c) for c in cards[:4]],
                next_card=reading(cards[4]), elixir=reading(meter))


class Decisions(unittest.TestCase):
    def test_stream_keeps_original_preplay_and_emits_once(self):
        before = sample(400) | {"_image": object()}
        stream = iter([*[sample(t) for t in range(0, 400, 100)], before,
                       *[sample(t, AFTER, 2) for t in range(500, 1000, 100)]])
        plays = detect(stream, HOG)
        play = next(plays)
        self.assertIs(play["before"], before)
        self.assertEqual((play["action"], play["slot"], play["action_ms"]), ("Cannon", 1, 500))
        self.assertEqual(next(stream)["t_ms"], 700)  # bounded lookahead
        self.assertEqual(list(plays), [])

    def test_animation_gap_and_second_play(self):
        obscured = sample(200)
        obscured["hand"][0] = reading(None, 0, "rotating")
        final = (*AFTER[:3], "The Log", "Ice Golem")
        frames = [sample(0), sample(100), obscured, sample(300, AFTER, 2.1),
                  sample(400, AFTER, 2.2), sample(500, final, 1.2), sample(600, final, 1.2)]
        frames[3]["elixir"]["confidence"] = 0.82
        first, second = detect(frames, HOG)
        self.assertEqual(first["confidence"], 0.82)
        self.assertEqual(first["action_ms"], 300)
        self.assertEqual(second["action"], "Ice Spirit")
        self.assertEqual(second["slot"], 4)
        self.assertIs(second["before"], frames[4])

    def test_meter_and_hand_can_lag_each_other(self):
        for cards, meter in [(START, 2), (AFTER, 5)]:
            frames = [sample(0), sample(100), sample(200, cards, meter), sample(300, cards, meter),
                      sample(400, AFTER, 2.2), sample(500, AFTER, 2.2)]
            play, = detect(frames, HOG)
            self.assertEqual(play["action_ms"], 200)
            self.assertIs(play["before"], frames[1])

    def test_reject_bad_rotation_missing_spend_and_uncertain_pairs(self):
        before = [sample(0), sample(100)]
        for cards in (START, (*AFTER[:4], "Cannon"), ("The Log", *AFTER[1:4], "Ice Golem"),
                      ("Skeletons", "The Log", "Fireball", "Ice Spirit", "Ice Golem"),
                      (*AFTER[:4], "unknown"), (*AFTER[:4], "Skeletons")):
            self.assertEqual(list(detect(before + [sample(t, cards, 2) for t in (200, 300)], HOG)), [])
        for amount in (5, 4, 1, None, -1, 11):
            pair = [sample(t, AFTER, amount) for t in (200, 300)] if amount is not None else [
                sample(t, AFTER) | {"elixir": reading(None, 0, "hidden")} for t in (200, 300)]
            self.assertEqual(list(detect(before + pair, HOG)), [])
        after = [sample(200, AFTER, 2), sample(300, AFTER, 2)]
        self.assertEqual(list(detect(before[:1] + after, HOG)), [])
        self.assertEqual(list(detect(before + after[:1] + [sample(400), sample(500)], HOG)), [])
        after[1]["next_card"]["confidence"] = 0.3
        self.assertEqual(list(detect(before + after, HOG)), [])

    def test_custom_costs_and_unknown_gap(self):
        deck = HOG | {"Cannon": 2}
        frames = [sample(0), sample(100), *[sample(t, AFTER, 3) for t in range(200, 1300, 100)]]
        self.assertEqual(len(list(detect(frames, deck))), 1)
        self.assertEqual(len(list(detect(frames, HOG | {"Cannon": "variable"}))), 1)
        self.assertEqual(list(detect(frames, HOG)), [])
        frames = [sample(0), sample(100), sample(2000, AFTER, 3), sample(2100, AFTER, 3)]
        self.assertEqual(list(detect(frames, deck)), [])
        with self.assertRaises(ValueError):
            list(detect([sample(100), sample(100)], HOG))
