"""Save review candidates preceding one session's player card markers."""
import argparse
import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.importer import normalize


def candidates(video, markers, lead_ms):
    import av

    # Use presentation time, including for variable-rate screen recordings.
    formats = {".webm": "matroska", ".mp4": "mov", ".mov": "mov", ".ogv": "ogg"}
    with video.open("rb") as file, av.open(file, format=formats[video.suffix]) as container:
        if not container.streams.video:
            raise ValueError("missing video track")
        start = None if container.start_time is None else Fraction(container.start_time, av.time_base)
        marker = next(markers, None)
        previous = None
        for frame in container.decode(video=0):
            if frame.pts is None:
                raise ValueError("missing frame timestamp")
            pts = frame.pts * frame.time_base
            if start is None:
                start = pts
            ms = math.ceil((pts - start) * 1000)
            if ms < 0:
                continue
            if previous and ms < previous[0]:
                raise ValueError("video timestamps out of order")
            while marker and ms > marker["t_ms"] - lead_ms:
                if previous:
                    yield marker, *previous
                marker = next(markers, None)
            if not marker:
                return
            previous = ms, frame
        # Do not extrapolate the final frame to markers beyond the video.


def extract(root, session, lead_ms=150):
    if not re.fullmatch("[a-f0-9]{32}", session) or lead_ms < 1:
        raise ValueError("expected a saved session ID and positive lead time")
    source = json.loads((root / "annotations" / f"{session}.json").read_text(encoding="utf8"))
    folder = {"recording": "recordings", "live-screen": "live_sessions"}[source["source"]]
    videos = list((root / folder).glob(session + ".*"))
    if len(videos) != 1:
        raise ValueError("expected one saved video for this session")
    video = videos[0]
    markers = [m for m in normalize(source, session)
               if m["actor"] == "Player" and m["target"]["action"] != "Wait"]
    if not markers:
        raise ValueError("no player card markers")
    dest = root / "extracted_frames" / session
    if dest.exists():
        raise ValueError(f"{dest} already exists. Move it aside before re-extracting.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with video.open("rb") as file:
        for block in iter(lambda: file.read(1024**2), b""):
            digest.update(block)
    frames = []
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)
        for marker, ms, frame in candidates(video, iter(markers), lead_ms):
            row = marker["provenance"]["row"]
            image = frame.to_image()
            image.save(out / f"{row}.png")
            frames.append(dict(row=row, frame_ms=ms, action_ms=marker["t_ms"],
                               action=marker["target"]["action"], size=list(image.size)))
        if not frames:
            raise ValueError("no frames in range, check marker times and lead time")
        manifest = dict(video_sha256=digest.hexdigest(), lead_ms=lead_ms, frames=frames)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        out.rename(dest)
    return len(frames), len(markers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--lead-ms", type=int, default=150)
    args = parser.parse_args()
    try:
        saved, total = extract(Path("local_data"), args.session, args.lead_ms)
    except ImportError:
        parser.error("Install the decoder with python -m pip install -r vision/requirements.txt")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {saved}/{total} candidate frames in local_data/extracted_frames/{args.session}")
