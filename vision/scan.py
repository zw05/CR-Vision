"""Scan an imported recording with the deck's locally calibrated HUD profile."""
import argparse
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image

from data_pipeline.decks import HOG, affordable, deck_id
from data_pipeline.importer import normalize
from vision.cards import CardReader
from vision.decisions import detect
from vision.elixir import ElixirReader
from vision.extract import open_video, saved_session, timeline, video_digest
from vision.observations import join

REGIONS = ("Slot 1", "Slot 2", "Slot 3", "Slot 4", "Next", "Elixir")


def profile_path(root, deck):
    return root / "vision_profiles" / (deck_id(deck) + ".json")


def reference(crop):
    crop = crop.convert("RGB")
    crop.thumbnail((96, 96))
    CardReader({"sample": [crop]})
    buffer = io.BytesIO()
    crop.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def boxes(profile, size):
    w, h = size
    regions = []
    for name in REGIONS:
        if name not in profile["regions"]:
            raise ValueError(f"Draw the {name} region first")
        rect = profile["regions"][name]
        a, b, c, d = [round(v * n) for v, n in zip(rect, (w, h, w, h))]
        if not (0 <= a < c <= w and 0 <= b < d <= h):
            raise ValueError(f"{name} is outside the image")
        min_w, min_h = (40, 3) if name == "Elixir" else (8, 8)
        if c - a < min_w or d - b < min_h:
            raise ValueError(f"{name} region too small")
        regions.append((a, b, c, d))
    if any(left[2] > right[0] for left, right in zip(regions[:3], regions[1:4])):
        raise ValueError("Draw four separate hand slots from left to right")
    return regions


class HUDReader:
    def __init__(self, profile, deck):
        self.profile = profile
        missing = [name for name in deck if not profile["templates"].get(name)]
        if missing:
            raise ValueError("Add references for " + ", ".join(missing))
        images = {name: [Image.open(io.BytesIO(base64.b64decode(data)), formats=["PNG"])
                         for data in profile["templates"][name]] for name in deck}
        self.cards = CardReader(images)
        if any(self.cards.read(img)["value"] != name for name in images for img in images[name]):
            raise ValueError("Ambiguous card references. Check for duplicate artwork.")
        if "filled" not in profile or "empty" not in profile:
            raise ValueError("Sample both filled and empty elixir colors")
        self.meter = ElixirReader(profile["filled"], profile["empty"])

    def read(self, image, ms):
        areas = boxes(self.profile, image.size)
        cards = [self.cards.read(image.crop(rect)) for rect in areas[:5]]
        for slot, (left, _, right, _) in zip(cards, areas[:4]):
            slot["x"] = (left + right) // 2
        return dict(t_ms=ms, size=list(image.size), hand=cards[:4], next_card=cards[4],
                    elixir=self.meter.read(image.crop(areas[5])))


def scan(root, session, progress=None):
    source, video = saved_session(root, session)
    normalize(source, session)
    deck = source.get("deck", HOG)
    path = profile_path(root, deck)
    if not path.is_file():
        raise ValueError("Calibrate this deck first with python -m vision.studio")
    reader = HUDReader(json.loads(path.read_bytes()), deck)
    dest = root / "vision_runs" / session / uuid4().hex
    dest.parent.mkdir(parents=True, exist_ok=True)
    frames, notes = [], []
    summary = dict(samples=0, complete=0)

    def samples(log):
        due = 0
        with open_video(video) as container:
            for ms, frame in timeline(container):
                if ms < due:
                    continue
                due = (ms // 100 + 1) * 100
                image = frame.to_image()
                sample = reader.read(image, ms)
                log.write(json.dumps(sample) + "\n")
                summary["samples"] += 1
                fields = sample["hand"] + [sample["next_card"], sample["elixir"]]
                if all(f["value"] is not None for f in fields):
                    summary["complete"] += 1
                if progress and summary["samples"] % 20 == 1:
                    progress(ms, len(frames))
                yield dict(sample, _image=image)

    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        with (folder / "samples.jsonl").open("w", encoding="utf8") as log:
            for row, event in enumerate(detect(samples(log), deck), 1):
                sample = event["before"].copy()
                sample.pop("_image").save(folder / f"{row}.png")
                # The later frame is visual evidence for reviewers only.
                event["after"]["_image"].save(folder / f"{row}.after.png")
                sample.update(match_id=session, row=row, actor="Player", deck_id=deck_id(deck))
                (folder / f"{row}.candidate.json").write_text(json.dumps(sample), encoding="utf8")
                frames.append(dict(row=row, action_ms=event["action_ms"], action=event["action"],
                                   frame_ms=sample["t_ms"], after_ms=event["after"]["t_ms"],
                                   size=sample["size"], slot=event["slot"],
                                   confidence=event["confidence"]))
                notes.append(dict(seconds=event["action_ms"]/1000, player="Player", action=event["action"],
                                  elixir=sample["elixir"]["value"], lane="Unknown"))
        if not summary["samples"]:
            raise ValueError("No frames decoded")
        generated = dict(source=source["source"], skill=source.get("skill", "Unknown"),
                         deck=deck, annotations=notes)
        normalize(generated, session)
        manifest = dict(schema="vision.v1", video_sha256=video_digest(video), frames=frames, **summary)
        for filename, data in [("annotations.json", generated), ("manifest.json", manifest)]:
            (folder / filename).write_text(json.dumps(data, indent=2), encoding="utf8")
        folder.rename(dest)
    return dest


def accept(folder, row, costs=None):
    """Only explicitly confirmed candidates become labels readable by the exporter."""
    source = json.loads((folder / "annotations.json").read_bytes())
    markers = normalize(source, folder.parent.name)
    if type(row) is not int or not 1 <= row <= len(markers):
        raise ValueError("Unknown proposal")
    label = json.loads((folder / f"{row}.candidate.json").read_bytes())
    marker = markers[row-1]
    obs = join([marker], label)
    if marker["target"]["action"] not in affordable(obs, source["deck"], costs):
        raise ValueError("Check the hand, cost and elixir before accepting")
    if costs is not None:
        label["hand_costs"] = costs
    label["confirmed"] = True
    with (folder / f"{row}.json").open("x", encoding="utf8") as out:
        json.dump(label, out, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="+")
    args = parser.parse_args()
    for session in args.sessions:
        try:
            result = scan(Path("local_data"), session)
            info = json.loads((result / "manifest.json").read_bytes())
            print(result, len(info["frames"]), "proposals.", info["complete"], "of", info["samples"], "complete readings.")
        except (OSError, KeyError, ValueError, TypeError) as exc:
            parser.error(str(exc))
