"""Build a local card-choice ZIP from explicitly approved review sessions."""
import argparse
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from data_pipeline.decks import HOG, deck_id, hand_costs
from data_pipeline.importer import normalize
from vision.observations import join


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def approved(root, entries, within_player):
    if not isinstance(entries, list):
        raise ValueError("expected an array of reviewed matches")
    seen, players, groups = set(), set(), {}
    for item in entries:
        match, split = item["match_id"], item["split"]
        if item.get("authorized") is not True or item.get("reviewed") is not True:
            raise ValueError(f"{match} needs authorization and review")
        if split not in ("train", "validation", "test"):
            raise ValueError("unknown split")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", match) or match.lower() in seen:
            raise ValueError(f"invalid or repeated match_id: {match}")
        seen.add(match.lower())
        folder = root / "extracted_frames" / match
        run = item.get("vision_run")
        if "vision_run" in item:
            if not isinstance(run, str) or not re.fullmatch("[0-9a-f]{32}", run):
                raise ValueError("invalid vision_run")
            folder = root / "vision_runs" / match / run
        manifest = read(folder / "manifest.json")
        if run and manifest.get("schema") != "vision.v1":
            raise ValueError("unknown vision run format")
        digest = manifest["video_sha256"]
        if not re.fullmatch("[a-fA-F0-9]{64}", digest):
            raise ValueError(f"{match} needs a video SHA-256 digest")
        for field, value in (("player_id", item["player_id"]), ("duplicate_id", item["duplicate_id"]),
                             ("video_sha256", digest)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{match} needs {field}")
            key = (field, value.strip().casefold())
            if field == "player_id" and within_player:
                players.add(key)
                if len(players) > 1:
                    raise ValueError("--within-player requires a single player")
            elif groups.setdefault(key, split) != split:
                raise ValueError(f"{field} crosses splits")
        if split != "test":
            yield match, split, folder, manifest["frames"], run


def samples(root, match, folder, frames, skipped, run):
    source = read(folder / "annotations.json" if run else root / "annotations" / f"{match}.json")
    if source["source"] not in ("recording", "live-screen"):
        raise ValueError(f"{match} requires gameplay review annotations")
    by_row = {}
    for frame in frames:
        row = frame["row"]
        if type(row) is not int or row < 1 or row in by_row:
            raise ValueError(f"{match} invalid or duplicate extraction row")
        by_row[row] = frame
    markers = normalize(source, match)
    deck = source.get("deck", HOG)
    key = deck_id(deck)
    for marker in markers:
        row = marker["provenance"]["row"]
        action = marker["target"]["action"]
        path = folder / f"{row}.json"
        if marker["actor"] != "Player":
            skipped["opponent"] += 1
        elif action == "Wait":
            skipped["wait"] += 1
        elif not path.exists():
            skipped["unconfirmed" if run else "unlabeled"] += 1
        else:
            label = read(path)
            if run and (label.get("confirmed") is not True or label.get("deck_id") != key):
                raise ValueError(f"{match} row {row}: missing vision confirmation or deck mismatch")
            if label.get("deck_id", key) != key:
                raise ValueError(f"{match} row {row}: deck changed since labeling")
            frame = by_row.get(row)
            if (not frame or frame["action_ms"] != marker["t_ms"] or frame["action"] != action
                    or frame["frame_ms"] != label["t_ms"] or frame["size"] != label["size"]):
                raise ValueError(f"{match} row {row}: extraction and labels disagree")
            obs = join([marker], label)
            values = [field["value"] for field in (*obs["hand"], obs["next_card"], obs["elixir"])]
            if None in values:
                skipped["incomplete"] += 1
            else:
                costs = hand_costs(obs, deck, label.get("hand_costs"))
                if action not in values[:4] or costs[values.index(action)] > values[-1]:
                    raise ValueError(f"{match} row {row}: illegal card label")
                yield key, deck, [*values, action, key, *costs]


def export(root, reviewed, output, within_player=False):
    splits = {"train": [], "validation": []}
    decks = {}
    skipped = Counter()
    sessions = list(approved(root, read(reviewed), within_player))
    for match, split, folder, frames, run in sessions:
        for key, deck, row in samples(root, match, folder, frames, skipped, run):
            decks[key] = deck
            splits[split].append(row)
    counts = {name: len(rows) for name, rows in splits.items()}
    if not all(counts.values()):
        raise ValueError(f"need eligible train and validation rows: {counts}, skipped {dict(skipped)}")
    report = dict(schema="card-choice.v1", within_player=within_player, rows=counts, skipped=skipped)
    columns = ["hand_1", "hand_2", "hand_3", "hand_4", "next_card", "elixir", "action"]
    # Preserve the original file format when every eligible example uses Hog 2.6.
    if decks != {"hog-2.6": HOG}:
        report.update(schema="card-choice.v2", decks=decks)
        columns.extend(["deck_id", "cost_1", "cost_2", "cost_3", "cost_4"])
    with ZipFile(output, "x") as archive:
        for name, rows in splits.items():
            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(row[:len(columns)] for row in rows)
            archive.writestr(ZipInfo(name + ".csv"), buf.getvalue(), compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo("manifest.json"), json.dumps(report, sort_keys=True, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("local_data"))
    parser.add_argument("--within-player", action="store_true",
                        help="evaluate one player on different matches, keeping source groups separate")
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.root, args.reviewed, args.output, args.within_player), indent=2))
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
