"""Read-only inventory of approved video attachments and AlphaClash metadata."""
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from data_pipeline.hog import is_hog


def alpha_candidates(lines):
    """Yield unique AlphaClash clips listing the exact deck on either side."""
    seen = set()
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("decks"), dict):
            raise ValueError(f"invalid manifest row {line_no}")
        sides = [p for p in ("player0", "player1") if is_hog(row["decks"].get(p))]
        if not sides:
            continue
        stem, shard = row.get("stem"), row.get("shard")
        if (not isinstance(stem, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", stem)
                or not isinstance(shard, str) or not re.fullmatch(r"shard-[0-9]+", shard)):
            raise ValueError(f"invalid clip path on manifest row {line_no}")
        if stem in seen:
            continue
        seen.add(stem)
        yield dict(stem=stem, shard=shard, sides=sides, arena=row.get("arena"),
                   duration_s=row.get("duration_s"), speed_multiplier=row.get("speed_multiplier"),
                   has_deck_png=row.get("has_deck_png"))


def _probe_video(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        ok, first = cap.read()
        if not ok or first is None:
            raise ValueError("first frame unreadable")
        height, width = first.shape[:2]
        rate, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = rate if math.isfinite(rate) and rate > 0 else None
        frames = int(count) if math.isfinite(count) and count >= 1 else None
        last = None
        if frames and cap.set(cv2.CAP_PROP_POS_FRAMES, frames - 1):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError("last frame unreadable")
            if frame.shape[:2] != (height, width):
                raise ValueError("resolution changed")
            last = True
        return dict(width=width, height=height, fps=fps, frames=frames,
                    duration_s=frames / fps if frames and fps else None, last_frame=last)
    except cv2.error as exc:
        raise ValueError("video probe failed") from exc
    finally:
        cap.release()


def inventory(folder):
    """Hash once per file and probe once per unique video. No files are modified."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("expected an attached video directory")
    accepted, rejected, seen = [], [], {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in (".mov", ".mp4", ".webm", ".ogv") or not path.is_file():
            continue
        row = dict(path=path.relative_to(folder).as_posix(), bytes=0)
        try:
            if not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("outside attachment folder")
            row["bytes"] = path.stat().st_size
            if not row["bytes"]:
                raise ValueError("empty")
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            key = row["sha256"] = digest.hexdigest()
            if key in seen:
                row["duplicate_of"] = seen[key]
                raise ValueError("duplicate")
            seen[key] = row["path"]
            row.update(_probe_video(path))
            accepted.append(row)
        except (OSError, ValueError) as exc:
            rejected.append(dict(row, reason=str(exc) if isinstance(exc, ValueError) else "read failed"))
    sizes = Counter(f"{v['width']}x{v['height']}" for v in accepted)
    summary = dict(files=len(accepted) + len(rejected), accepted=len(accepted), rejected=len(rejected),
                   duplicates=sum("duplicate_of" in v for v in rejected),
                   total_bytes=sum(v["bytes"] for v in accepted + rejected),
                   accepted_bytes=sum(v["bytes"] for v in accepted),
                   duration_s=sum(v["duration_s"] or 0 for v in accepted),
                   unknown_duration=sum(v["duration_s"] is None for v in accepted),
                   unverified_last_frame=sum(v["last_frame"] is None for v in accepted),
                   resolutions=dict(sizes))
    return dict(accepted=accepted, rejected=rejected, summary=summary)
