"""Save one manually reviewed player's hand, next draw and elixir for a pre-play PNG."""

import argparse
import json
import re
import struct
from pathlib import Path

from data_pipeline.importer import normalize
from data_pipeline.decks import HOG, affordable, deck_id
from vision.observations import join, reading


def label(root, session_id, row, hand, next_card, elixir, x, confidence=1.0, hand_costs=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", session_id) or type(row) is not int or row < 1:
        raise ValueError("Expected a session ID and a positive marker row")
    if len(hand) != 4 or len(x) != 4 or list(x) != sorted(x):
        raise ValueError("Supply four cards and slot centers from left to right")

    folder = root / "extracted_frames" / session_id
    manifest = json.loads((folder / "manifest.json").read_bytes())
    frames = [f for f in manifest["frames"] if f["row"] == row]
    if len(frames) != 1:
        raise ValueError("Expected one extracted frame for this row")
    frame = frames[0]
    with (folder / f"{row}.png").open("rb") as image:
        header = image.read(24)
    if (len(header) != 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
            or list(struct.unpack(">II", header[16:])) != frame["size"]):
        raise ValueError("PNG dimensions do not match the manifest")

    source = json.loads((root / "annotations" / f"{session_id}.json").read_bytes())
    markers = [m for m in normalize(source, session_id) if m["provenance"]["row"] == row]
    label_data = dict(match_id=session_id, actor="Player", row=row,
                      t_ms=frame["frame_ms"], size=frame["size"],
                      hand=[dict(x=pos, **reading(card, confidence)) for pos, card in zip(x, hand)],
                      next_card=reading(next_card, confidence), elixir=reading(elixir, confidence))
    observation = join(markers, label_data)
    marker = markers[0]
    if frame["action_ms"] != marker["t_ms"] or frame["action"] != marker["target"]["action"]:
        raise ValueError("Markers changed since extraction")
    deck = source.get("deck", HOG)
    if frame["action"] not in affordable(observation, deck, hand_costs):
        raise ValueError("Played card must be visible in hand and affordable")
    label_data["deck_id"] = deck_id(deck)
    if hand_costs is not None:
        label_data["hand_costs"] = hand_costs
    path = folder / f"{row}.json"
    with path.open("x", encoding="utf8") as out:
        json.dump(label_data, out, indent=2)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_id")
    parser.add_argument("row", type=int)
    parser.add_argument("--hand", nargs=4, required=True)
    parser.add_argument("--next-card", required=True)
    parser.add_argument("--elixir", type=float, required=True)
    parser.add_argument("--x", type=int, nargs=4, required=True, help="Left-to-right slot centers in pixels")
    parser.add_argument("--confidence", type=float, default=1.0)
    parser.add_argument("--hand-costs", type=int, nargs=4, help="Visible left-to-right costs when a card has variable cost")
    try:
        print(label(Path("local_data"), **vars(parser.parse_args())))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
