"""Convert one CR-Vision dashboard export to decision.v1 JSON Lines."""

import argparse
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

if __package__:
    from .decks import check_deck
else:  # python data_pipeline/importer.py
    from decks import check_deck


def number(value, field, maximum=None):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    if maximum is not None and value > maximum:
        raise ValueError(f"{field} must be at most {maximum}")
    return value


def normalize(export, match_id=None):
    if not isinstance(export, dict):
        raise ValueError("expected an export object")
    if match_id is not None and export.get("match_id", match_id) != match_id:
        raise ValueError("conflicting match IDs")
    match_id = export.get("match_id", match_id)
    if not isinstance(match_id, str) or not match_id.strip():
        raise ValueError("provide a match_id or --match-id")
    source = export.get("source")
    if source not in ("recording", "live-screen", "scripted-practice-v1"):
        raise ValueError("unsupported source")
    practice = source == "scripted-practice-v1"
    if not practice and "deck" in export:
        check_deck(export["deck"])
    skill = "Unknown" if practice else export.get("skill", "Unknown")
    if skill not in ("Unknown", "Casual", "Competitive", "Professional"):
        raise ValueError("unsupported skill")
    events = export.get("plays" if practice else "annotations")
    if not isinstance(events, list):
        raise ValueError("missing event array")
    duration = number(export.get("seconds"), "duration") if practice else None
    rows, errors = [], []
    for index, event in enumerate(events, 1):
        try:
            if not isinstance(event, dict):
                raise ValueError("expected an event object")
            seconds = number(event.get("seconds"), "seconds", duration)
            t_ms = int((Decimal(str(seconds))*1000).to_integral_value(ROUND_HALF_UP))
            actor = event.get("player")
            if actor not in (("Azure", "Ember") if practice else ("Player", "Opponent")):
                raise ValueError("invalid player")
            action = event.get("card" if practice else "action")
            if not isinstance(action, str) or not action.strip():
                raise ValueError("missing card or action")
            lane = route = None
            if practice:
                route = event.get("route")
                if route not in ("North", "South"):
                    raise ValueError("invalid route")
                elixir = number(event.get("before"), "before", 10)
                number(event.get("after"), "after", 10)
                number(event.get("cost"), "cost", 10)
            else:
                lane = event.get("lane")
                if lane == "Unknown":
                    lane = None
                if lane not in (None, "Left", "Center", "Right"):
                    raise ValueError("invalid lane")
                elixir = event.get("elixir")
                if elixir == "Unknown":
                    elixir = None
                if elixir is not None:
                    number(elixir, "elixir", 10)
            rows.append({
                "schema": "decision.v1", "match_id": match_id.strip(),
                "source": source, "skill": skill, "t_ms": t_ms, "actor": actor,
                "obs": {"hand": None, "next_card": None, "elixir": elixir, "board": None},
                "target": {"action": action.strip(), "delay_ms": None, "lane": lane, "route": route},
                "provenance": {"row": index}, "training_eligible": False,
            })
        except ValueError as exc:
            errors.append(f"row {index}: {exc}")
    if errors:
        raise ValueError(f"{len(errors)} rejected of {len(events)}\n" + "\n".join(errors))
    return sorted(rows, key=lambda row: row["t_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--match-id")
    args = parser.parse_args()
    try:
        rows = normalize(json.loads(args.input.read_text(encoding="utf-8-sig")), args.match_id)
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        try:
            with args.output.open("xb") as out:
                out.write(payload)
        except FileExistsError:
            if args.output.read_bytes() != payload:
                raise ValueError("output differs, choose a new file") from None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(rows)} rows, 0 rejected, 0 training eligible")


if __name__ == "__main__":
    main()
