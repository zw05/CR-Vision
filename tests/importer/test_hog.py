"""Synthetic fixtures only. No replay binaries, footage or network access."""
import json
import unittest

from data_pipeline.decks import HOG
from data_pipeline.hog import convert, il_hog, is_hog


SLUGS = ["skeletons", "musketeer", "ice_golem", "hog_rider", "fireball", "the_log", "cannon", "ice_spirit"]
OTHER = SLUGS[:-1] + ["electro_spirit"]


def match(*events):
    return dict(schema="hog-replay.v1", match_id="demo", decks=dict(player0=SLUGS, player1=OTHER),
                events=list(events))


def il_sample():
    def side(slugs):
        return dict(players=[dict(deck=[{"card_key": name.replace("_", "-")} for name in slugs])])

    actions = [dict(replay_tag="sample", source_index=i, side="opponent", kind="play_card",
                    replay_tick_20hz=tick, card_key=card, native_x=5000, native_y=7500)
               for i, (tick, card) in enumerate([(12, "the-log"), (14, None), (34, "ice-golem")])]
    actions[1].update(kind="activate_ability", side="team")
    payload = dict(schema_version="royaleapi-battle-replay.v1", source=dict(replay_tag="sample"),
                   battle=dict(team=side(OTHER), opponent=side(SLUGS)), events=[{}, {}, {}])
    replay = dict(replay_tag="sample", payload_json=json.dumps(payload), event_count=len(actions))
    return dict(schema="il-replay-1115.v1", replay=replay, actions=actions[::-1])


class HogReplay(unittest.TestCase):
    def test_exact_deck(self):
        for deck in (list(HOG), SLUGS, [{"card": c} for c in SLUGS]):
            self.assertTrue(is_hog(deck))
        for deck in (None, OTHER, SLUGS[:-1], SLUGS + ["arrows"], SLUGS[:-1] + ["the-log"],
                     SLUGS[:-1] + ["ice-spirit-ev1"], SLUGS[:-1] + ["ice-spirit-hero"]):
            self.assertFalse(is_hog(deck))
        replay = match(dict(player="player1", card="the_log", t_ms=20))
        replay["decks"]["player0"] = OTHER
        self.assertEqual(convert(replay), ("demo", []))

    def test_own_history_only_with_ties_and_mirror_match(self):
        replay = match(dict(player="player0", t_ms=100, card="hog-rider", x=0, y=1, hand=SLUGS[:4],
                            next_card="fireball", elixir=4.5, obs_ms=50),
                       dict(player="player1", t_ms=110, card="The Log", elixir=9, obs_ms=80),
                       *[dict(player="player0", t_ms=110+i, card=name) for i, name in enumerate(SLUGS[4:])],
                       dict(player="player0", t_ms=113, card="Skeletons"))
        _, rows = convert(replay)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0], dict(card="Hog Rider", history=[], delay_ms=None, x=0.0, y=1.0,
                                      hand=["Skeletons", "Musketeer", "Ice Golem", "Hog Rider"],
                                      next_card="Fireball", elixir=4.5))
        self.assertEqual(rows[1]["delay_ms"], 10)
        self.assertEqual(rows[1]["previous_xy"], [0, 1])
        self.assertNotIn("previous_xy", rows[2])
        self.assertEqual(rows[2]["previous_delay_ms"], 10)
        self.assertEqual(rows[-1], dict(card="Skeletons", delay_ms=0, previous_delay_ms=1, x=None, y=None, hand=None,
                                       next_card=None, elixir=None, history=["Fireball", "The Log", "Cannon", "Ice Spirit"]))
        replay["decks"]["player1"] = list(HOG)
        _, both = convert(replay)
        self.assertEqual(both[1]["history"], [])
        self.assertIsNone(both[1]["delay_ms"])
        self.assertEqual(both[:1] + both[2:], rows)

    def test_invalid_observations_and_events(self):
        event = dict(player="player0", card="hog_rider", t_ms=40, obs_ms=25)
        for change in (dict(player="unknown"), dict(card="arrows"), dict(x=0.5), dict(x=0, y=float("nan")),
                       dict(x=1.01, y=0), dict(t_ms=True), dict(t_ms=-1), dict(t_ms=1), dict(elixir=3),
                       dict(kind="activate_ability"), dict(next_card="Hog Rider"), dict(elixir=True),
                       dict(hand=SLUGS[-4:]), dict(hand=SLUGS[:4], next_card="skeletons"),
                       dict(elixir=7, obs_ms=15), dict(elixir=7, obs_ms=None), dict(next_card="cannon", obs_ms=40)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                convert(match(dict(player="player0", card="Skeletons", t_ms=20), event | change))
        for bad in (None, {}, match() | {"decks": {}}, match() | {"schema": "unknown"}):
            with self.assertRaises(ValueError):
                convert(bad)

    def test_joined_replay_preserves_known_labels_only(self):
        replay = il_sample()
        self.assertTrue(il_hog(replay["replay"]))
        tag, rows = convert(replay)
        self.assertEqual(tag, "sample")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1], dict(card="Ice Golem", history=["The Log"], delay_ms=1100, x=None,
                                       y=None, hand=None, next_card=None, elixir=None))

    def test_bad_join(self):
        for change in (dict(replay_tag="other"), dict(kind="unexpected"), dict(source_index=0),
                       dict(replay_tick_20hz=2.5), dict(side="player0")):
            replay = il_sample()
            replay["actions"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                convert(replay)
        replay = il_sample()
        replay["actions"].pop()
        with self.assertRaises(ValueError):
            convert(replay)
        replay["replay"]["replay_tag"] = "other"
        with self.assertRaises(ValueError):
            il_hog(replay["replay"])
