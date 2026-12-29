"""Offline synthetic card selection. The test split is never scored."""
import json
from collections import Counter
from pathlib import Path

from vision.observations import observation, reading

ROOT = Path(__file__).resolve().parent
COST = {"Hog Rider": 4, "Fireball": 4, "Musketeer": 4, "Cannon": 3,
        "Ice Spirit": 1, "Skeletons": 1, "Ice Golem": 2, "The Log": 2}


def split(matches, manifest):
    if set(manifest) != {"train", "validation", "test"} or not all(manifest.values()):
        raise ValueError("expected three nonempty partitions")
    ids = [m for group in manifest.values() for m in group]
    by_id = {m["match_id"]: m for m in matches}
    if len(by_id) != len(matches) or len(set(ids)) != len(ids) or set(ids) != set(by_id):
        raise ValueError("each match must occur exactly once")
    owners = {}
    partitions = {name: [] for name in manifest}
    for name, keys in manifest.items():
        for key in keys:
            match = by_id[key]
            if match["source"] != "synthetic":
                raise ValueError("synthetic fixture only")
            for field in ("duplicate_id", "player_id"):
                value = match.get(field)
                if value and owners.setdefault((field, value), name) != name:
                    raise ValueError(f"{field} crosses partitions")
            partitions[name].append(match)
    return partitions


def snapshot(match):
    marker = dict(match_id=match["match_id"], actor="Player", t_ms=match["t_ms"],
                  provenance={"row": 1})
    frame = dict(match_id=match["match_id"], actor="Player", t_ms=match["frame_ms"],
                 size=[720, 1280], elixir=reading(match["elixir"]),
                 next_card=reading(match["next_card"]),
                 hand=[dict(x=120*i, **reading(card))
                       for i, card in enumerate(match["hand"], 1)])
    return observation(marker, frame)


def affordable(obs):
    hand = [slot["value"] for slot in obs["hand"]]
    cards = hand + [obs["next_card"]["value"]]
    if len(set(cards)) != 5 or not set(cards) <= COST.keys():
        raise ValueError("expected five distinct known cards")
    return [card for card in hand if COST[card] <= obs["elixir"]["value"]]


def predict(obs, counts):
    # max keeps the leftmost slot on equal counts.
    return max(affordable(obs), key=lambda card: counts.get(card, 0), default=None)


def benchmark(matches, manifest):
    groups = split(matches, manifest)
    counts, excluded, coverage = Counter(), Counter(), Counter()
    for match in groups["train"]:
        if match["action"] == "Wait":
            continue
        if match["action"] not in affordable(snapshot(match)):
            raise ValueError("illegal training label")
        counts[match["action"]] += 1
    if not counts:
        raise ValueError("no training card labels")
    predictions = []
    for match in groups["validation"]:
        obs = snapshot(match)
        guess = predict(obs, counts)
        target = match["action"]
        if target == "Wait":
            excluded["wait"] += 1
            continue
        if target not in affordable(obs):
            raise ValueError("illegal validation label")
        predictions.append(dict(match_id=match["match_id"], predicted=guess, actual=target))
        coverage[match["skill"]] += 1
    correct = sum(p["predicted"] == p["actual"] for p in predictions)
    n = len(predictions)
    return dict(source="synthetic", matches={k: len(v) for k, v in groups.items()},
                training_counts=counts, validation=dict(scored=n, correct=correct,
                accuracy=correct/n if n else None, exclusions=excluded,
                scored_by_skill=coverage, predictions=predictions))


def load():
    return [json.loads((ROOT / name).read_text(encoding="utf8"))
            for name in ("synthetic.json", "splits.json")]


if __name__ == "__main__":
    report = benchmark(*load())
    output = ROOT.parent / "local_data" / "metrics.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(output, report["validation"])
