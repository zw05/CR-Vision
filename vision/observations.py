"""Align manually labeled HUD samples with imported player markers."""
from math import isfinite
import argparse
import json
from pathlib import Path


def reading(value, confidence=1.0, reason=None):
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be between zero and one")
    if value is None:
        if not isinstance(reason, str) or not reason.strip() or confidence != 0:
            raise ValueError("missing values require a reason and zero confidence")
    elif reason is not None or confidence == 0:
        raise ValueError("observed values need positive confidence and no missing reason")
    return dict(value=value, confidence=confidence, missing_reason=reason)


def observation(marker, frame):
    """Use one explicit frame, never interpolate from the next observed hand."""
    if marker["actor"] != "Player" or frame["actor"] != "Player":
        raise ValueError("only the visible player's HUD is supported")
    if marker["match_id"] != frame["match_id"] or not marker["match_id"].strip():
        raise ValueError("different or empty match")
    t = frame["t_ms"]
    if type(t) is not int or not 0 <= t < marker["t_ms"]:
        raise ValueError("frame must strictly precede action")
    width, height = frame["size"]
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("invalid frame size")

    def field(sample, numeric=False):
        value = sample["value"]
        if value is not None:
            if numeric:
                if type(value) not in (float, int) or not isfinite(value) or not 0 <= value <= 10:
                    raise ValueError("invalid elixir")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError("invalid card")
        return reading(value, sample["confidence"], sample["missing_reason"])

    slots = sorted(frame["hand"], key=lambda slot: slot["x"])
    if len(slots) != 4 or len({s["x"] for s in slots}) != 4 or any(
        type(s["x"]) is not int or not 0 <= s["x"] < width for s in slots
    ):
        raise ValueError("label four distinct slot centers, including obscured slots")
    return {
        "schema": "preplay.v1", "match_id": marker["match_id"],
        "row": marker["provenance"]["row"], "actor": "Player",
        "frame_ms": t, "size": [width, height],
        "hand": [field(slot) for slot in slots],
        "next_card": field(frame["next_card"]), "elixir": field(frame["elixir"], True),
    }


def join(markers, frame):
    matches = [m for m in markers if m["match_id"] == frame["match_id"]
               and m["provenance"]["row"] == frame["row"]]
    if len(matches) != 1:
        raise ValueError("expected exactly one matching marker")
    marker = matches[0]
    if marker["schema"] != "decision.v1" or marker["source"] not in ("recording", "live-screen"):
        raise ValueError("expected an imported review marker")
    return observation(marker, frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("markers", type=Path)
    parser.add_argument("frame", type=Path)
    args = parser.parse_args()
    with args.markers.open(encoding="utf8") as rows:
        print(json.dumps(join(map(json.loads, rows), json.loads(args.frame.read_text(encoding="utf8")))))
