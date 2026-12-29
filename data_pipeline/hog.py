"""Convert one authorized 1v1 replay to exact Hog 2.6 pretraining examples."""
import json

from data_pipeline.decks import HOG
from data_pipeline.importer import number

IL_SIDES = {"team": "player0", "opponent": "player1"}


def _name(value):
    if isinstance(value, dict):
        value = value.get("card_key", value.get("card"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing card name")
    return value.strip().replace("_", " ").replace("-", " ").title()


def _deck(cards):
    if not isinstance(cards, list) or len(cards) != 8:
        raise ValueError("expected eight cards")
    names = set(map(_name, cards))
    if len(names) != 8:
        raise ValueError("duplicate deck card")
    return names


def is_hog(deck):
    """Names, slugs and AlphaClash sidecar entries. Keep variant suffixes distinct."""
    try:
        return _deck(deck) == HOG.keys()
    except ValueError:
        return False


def _integer(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {field}")
    return value


def _il_decks(replay):
    if not isinstance(replay, dict) or not isinstance(replay.get("payload_json"), str):
        raise ValueError("missing payload_json")
    payload = json.loads(replay["payload_json"])
    tag = replay.get("replay_tag")
    if (not isinstance(tag, str) or not tag.strip() or tag.strip() != tag
            or not isinstance(payload, dict) or payload.get("schema_version") != "royaleapi-battle-replay.v1"
            or not isinstance(payload.get("source"), dict) or payload["source"].get("replay_tag") != tag
            or not isinstance(payload.get("events"), list)
            or _integer(replay.get("event_count"), "event_count") != len(payload["events"])):
        raise ValueError("incompatible replay payload or action count")
    decks = {}
    for side, player in IL_SIDES.items():
        try:
            players = payload["battle"][side]["players"]
            if not isinstance(players, list) or len(players) != 1:
                raise ValueError("expected a 1v1 replay")
            decks[player] = players[0]["deck"]
        except (TypeError, KeyError) as exc:
            raise ValueError("missing player deck") from exc
    return decks


def il_hog(replay):
    """Check a replays table row before joining it to its actions."""
    return HOG.keys() in [_deck(deck) for deck in _il_decks(replay).values()]


def _il_replay(record):
    """One replays row and its joined actions rows from IL_Replay_1115."""
    replay, actions = record.get("replay"), record.get("actions")
    decks = _il_decks(replay)
    tag = replay["replay_tag"]
    if not isinstance(actions, list) or len(actions) != replay["event_count"]:
        raise ValueError("mismatched action count")
    plays = {}
    for action in actions:
        if (not isinstance(action, dict) or action.get("replay_tag") != tag
                or action.get("side") not in tuple(IL_SIDES)
                or action.get("kind") not in ("play_card", "activate_ability")):
            raise ValueError("invalid or mismatched action")
        index = _integer(action.get("source_index"), "source_index")
        if index in plays:
            raise ValueError("duplicate source_index")
        tick = _integer(action.get("replay_tick_20hz"), "replay_tick_20hz")
        # Native coordinates need independently verified perspective and scale.
        plays[index] = (dict(player=IL_SIDES[action["side"]], t_ms=tick * 50, card=action.get("card_key"))
                        if action["kind"] == "play_card" else None)
    return tag, decks, [plays[i] for i in sorted(plays) if plays[i] is not None]


def _snapshot(event, card, now, previous):
    hand, draw, elixir = (event.get(k) for k in ("hand", "next_card", "elixir"))
    if any(v is not None for v in (hand, draw, elixir)):
        observed = _integer(event.get("obs_ms"), "obs_ms")
        if observed >= now or (previous is not None and observed <= previous):
            raise ValueError("observation must precede the play and follow any previous own play")
    if hand is not None:
        if not isinstance(hand, list) or len(hand) != 4:
            raise ValueError("expected four cards in hand")
        hand = list(map(_name, hand))
        if len(set(hand)) != 4 or not set(hand) <= HOG.keys() or card not in hand:
            raise ValueError("invalid hand or played card missing")
    if draw is not None:
        draw = _name(draw)
        if draw not in HOG or draw == card or draw in (hand or []):
            raise ValueError("invalid next card")
    if elixir is not None and number(elixir, "elixir", 10) < HOG[card]:
        raise ValueError("unaffordable play")
    return hand, draw, elixir


def convert(record):
    """Return (match_id, rows). Both perspectives stay in the same split."""
    if not isinstance(record, dict):
        raise ValueError("expected a replay object")
    if record.get("schema") == "il-replay-1115.v1":
        match, decks, events = _il_replay(record)
    elif record.get("schema") == "hog-replay.v1":
        match, decks, events = (record.get(key) for key in ("match_id", "decks", "events"))
    else:
        raise ValueError("unknown replay schema")
    if not isinstance(match, str) or not match.strip() or match != match.strip():
        raise ValueError("invalid match_id")
    if not isinstance(decks, dict) or set(decks) != {"player0", "player1"}:
        raise ValueError("expected decks for player0 and player1")
    if not isinstance(events, list):
        raise ValueError("expected ordered events")
    names = {player: _deck(cards) for player, cards in decks.items()}
    histories = {player: [] for player in decks}
    last, prior, rows = {}, {}, []
    clock = 0
    for event in events:
        if not isinstance(event, dict) or event.get("player") not in ("player0", "player1"):
            raise ValueError("invalid player")
        if event.get("kind", "play_card") != "play_card":
            raise ValueError("expected card plays only")
        player = event["player"]
        now = _integer(event.get("t_ms"), "t_ms")
        if now < clock:
            raise ValueError("events out of order")
        clock = now
        card = _name(event.get("card"))
        if names[player] != HOG.keys():
            continue
        if card not in HOG:
            raise ValueError("card outside Hog 2.6")
        previous = last.get(player)
        hand, draw, elixir = _snapshot(event, card, now, previous)
        x, y = event.get("x"), event.get("y")
        if x is not None or y is not None:
            x, y = float(number(x, "x", 1)), float(number(y, "y", 1))
        history = histories[player]
        row = dict(card=card, history=history[-4:], delay_ms=None if previous is None else now - previous,
                   x=x, y=y, hand=hand, next_card=draw, elixir=elixir)
        if player in prior:
            past = prior[player]
            if past["delay_ms"] is not None:
                row["previous_delay_ms"] = past["delay_ms"]
            if past["x"] is not None:
                row["previous_xy"] = [past["x"], past["y"]]
        rows.append(row)
        prior[player] = row
        history.append(card)
        last[player] = now
    return match, rows
