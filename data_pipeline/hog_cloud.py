"""Kaggle-side input checks, pinned source discovery and match-level splits."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import json
import re

from data_pipeline.decks import HOG
from data_pipeline.hog import convert, il_hog

REPOS = {
    "il": ("A1A2CV3/IL_Replay_1115", "90273c9116825a50c9f4bea0b643368cb77bff56"),
    "alpha": ("josefbednar/alphaclash-replays", "cfcf165fa6fb0499aa75b49fc5936efec556ca61"),
}


def catalog():
    """Check release versions without opening any gameplay files."""
    for source, (repo, revision) in REPOS.items():
        with urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=30) as response:
            current = json.load(response)["sha"]
        yield dict(source=source, repository=repo, audited_revision=revision,
                   latest_revision=current, changed=current != revision)


def authorize(source, evidence, cloud, training):
    if source not in ("il", "alpha", "replays", "videos"):
        raise ValueError("Unsupported source. KataCR replay archives remain reference only.")
    if cloud is not True or not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("Record the source, revision and permission for private cloud processing first")
    if source in ("il", "replays") and training is not True:
        raise ValueError("Training permission required")
    if not Path("/kaggle/input").is_dir() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Run real-data preparation inside a Kaggle notebook")


def attached(folder):
    path = Path(folder).resolve()
    if not path.is_dir() or Path("/kaggle/input").resolve() not in path.parents:
        raise ValueError("Select one attached dataset folder under /kaggle/input")
    return path


def remote(source, name):
    repo, revision = REPOS[source]
    return urlopen(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}", timeout=90)


def il_shards(table):
    """Verify and discard each pinned shard before downloading the next."""
    with remote("il", "SHA256SUMS") as checks:
        files = []
        total = 0
        for line in checks:
            entry = re.fullmatch(r"([a-fA-F0-9]{64})\s+\*?(?:\./)?(replays|actions)/(part-[\w-]+\.parquet)",
                                 line.decode().strip())
            if entry:
                total += 1
                if entry[2] == table:
                    files.append((entry[1].lower(), entry[3]))
    if total != 64 or not files or len(set(name for _, name in files)) != len(files):
        raise ValueError(f"Missing or repeated {table} checksums")
    for digest, name in sorted(files):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / name
            check = sha256()
            with remote("il", table + "/" + name) as response, path.open("wb") as f:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    check.update(chunk)
                    f.write(chunk)
            if check.hexdigest() != digest:
                raise ValueError("Parquet checksum mismatch")
            yield path


def il_records(shards=il_shards):
    import pyarrow.parquet as pq

    def batches(table, columns):
        for path in shards(table):
            with pq.ParquetFile(path) as data:
                yield from data.iter_batches(columns=columns, batch_size=4096)

    # Only exact Hog matches survive in memory. The action shards need not align
    # with the replay shards, and the two tables may have different row orders.
    selected = {}
    seen = set()
    for batch in batches("replays", ["replay_tag", "event_count", "payload_json"]):
        for row in batch.to_pylist():
            tag = row["replay_tag"]
            if tag in seen:
                raise ValueError("Repeated replay tag")
            seen.add(tag)
            if il_hog(row):
                selected[tag] = dict(schema="il-replay-1115.v1", replay=row, actions=[])
    print("Replays inspected", len(seen), "Exact Hog matches", len(selected))
    if not selected:
        return
    columns = ["replay_tag", "source_index", "replay_tick_20hz", "side", "kind", "card_key"]
    for batch in batches("actions", columns):
        for index, tag in enumerate(batch.column("replay_tag").to_pylist()):
            if tag in selected:
                selected[tag]["actions"].append({k: batch.column(k)[index].as_py() for k in columns})
    yield from selected.values()


def replay_lines(folder):
    files = sorted(folder.rglob("*.jsonl"))
    if not files:
        raise ValueError("Attach a dataset with hog-replay.v1 JSONL files")
    for path in files:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                row = json.loads(line)
                if row.get("schema") != "hog-replay.v1":
                    raise ValueError("Expected hog-replay.v1")
                yield row


def assignment(group):
    # Both perspectives and alternate edits with the same group stay together.
    bucket = int(sha256(group.casefold().encode()).hexdigest()[:8], 16) % 10
    return "test" if bucket == 0 else "validation" if bucket == 1 else "train"


def prepare(records, folder, source, evidence, cloud=False, training=False):
    """Write only anonymous model inputs to a fresh temporary directory."""
    if source == "demo":
        records = demo_records()
        evidence = "generated demonstration"
    else:
        authorize(source, evidence, cloud, training)
        if source not in ("il", "replays"):
            raise ValueError("A video inventory cannot train the model")
    seen, groups, signatures = set(), set(), set()
    matches, rows, skipped = Counter(), Counter(), Counter()
    labels, train_cards = Counter(), set()
    with (folder / "train.jsonl").open("x", encoding="utf8") as train, \
         (folder / "validation.jsonl").open("x", encoding="utf8") as validation:
        for record in records:
            tag, examples = convert(record)
            if tag.casefold() in seen:
                raise ValueError("Repeated match ID")
            seen.add(tag.casefold())
            if not examples:
                skipped["no_eligible_plays"] += 1
                continue
            group = record.get("duplicate_id", tag)
            if not isinstance(group, str) or not group.strip() or group != group.strip():
                raise ValueError("Invalid duplicate group")
            # Drop alternate copies, including a replay with renamed identifiers.
            signature = sha256(json.dumps(examples, sort_keys=True).encode()).digest()
            prior = group.casefold() in groups or signature in signatures
            groups.add(group.casefold())
            signatures.add(signature)
            if prior:
                skipped["duplicate"] += 1
                continue
            split = assignment(group)
            matches[split] += 1
            if split == "test":
                continue
            for row in examples:
                if split == "train":
                    train_cards.add(row["card"])
                rows[split] += 1
                for field in ("hand", "next_card", "elixir", "delay_ms", "x"):
                    if row[field] is not None:
                        labels[split + "_" + ("placement" if field == "x" else field)] += 1
                out = train if split == "train" else validation
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
    if not rows["validation"] or len(train_cards) < 2:
        raise ValueError(f"Need validation plays and two distinct training cards. Matches {dict(matches)}, skipped {dict(skipped)}")
    report = dict(schema="hog-pretrain.v1", source=source, revision=REPOS.get(source, (None, None))[1],
                  permission_ref=sha256(evidence.strip().encode()).hexdigest(), kaggle_authorized=True,
                  matches=matches, rows=rows, skipped=skipped, labels=labels)
    (folder / "hog-manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def validate_importers():
    """Exercise both file readers with isolated, generated fixtures."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    def replay(tag, deck):
        other = list(HOG)[:-1] + ["Arrows"]
        battle = {side: dict(players=[dict(deck=[dict(card_key=c.lower().replace(" ", "-")) for c in names])])
                  for side, names in [("team", deck), ("opponent", other)]}
        payload = dict(schema_version="royaleapi-battle-replay.v1", source=dict(replay_tag=tag),
                       battle=battle, events=[{}, {}, {}])
        return dict(replay_tag=tag, event_count=3, payload_json=json.dumps(payload))

    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        native = next(demo_records())
        (root / "input.jsonl").write_text(json.dumps(native), encoding="utf8")
        _, rows = convert(next(replay_lines(root)))
        assert len(rows) == 8 and rows[2]["previous_delay_ms"] == 2000
        assert rows[1]["previous_xy"] == [0, 0] and rows[0]["hand"] == list(HOG)[:4]
        tables = [replay("exact", list(HOG)), replay("other", list(HOG)[:-1] + ["Zap"])]
        actions = [dict(replay_tag=tag, side="team", source_index=i, replay_tick_20hz=t,
                        kind="play_card" if card else "activate_ability", card_key=card)
                   for tag in ("other", "exact")
                   for i, t, card in [(2, 42, "ice-spirit"), (1, 25, None), (0, 20, "hog-rider")]]
        for table, data in [("replays", tables), ("actions", actions)]:
            pq.write_table(pa.Table.from_pylist(data), root / table)
        joined, = il_records(lambda name: [root / name])
        tag, plays = convert(joined)
        assert tag == "exact" and [r["card"] for r in plays] == ["Hog Rider", "Ice Spirit"]
        assert plays[1]["delay_ms"] == 1100 and plays[1]["history"] == ["Hog Rider"]
        assert all(r[k] is None for r in plays for k in ("hand", "next_card", "elixir", "x", "y"))
        joined["actions"][0]["replay_tag"] = "other"
        try:
            convert(joined)
        except ValueError:
            pass
        else:
            raise AssertionError("Mismatched action accepted")
    return dict(synthetic=True, jsonl_plays=len(rows), parquet_matches=len(tables),
                exact_matches=1, ordered_plays=len(plays), gap_ms=plays[1]["delay_ms"],
                mismatched_tag_rejected=True)


def demo_records():
    """Generated examples exercise plumbing only. No recorded plays."""
    for i in range(40):
        events = []
        for j in range(8):
            cards = list(HOG)
            pos = (i + j) % 8
            cards = cards[pos:] + cards[:pos]
            ms = (j + 1) * (2000 + i)
            events.append(dict(player="player0", t_ms=ms, card=cards[0], x=i/40, y=j/8,
                               hand=cards[:4], next_card=cards[4], elixir=6, obs_ms=ms-100))
        yield dict(schema="hog-replay.v1", match_id=f"demo-{i}",
                   decks=dict(player0=list(HOG), player1=list(HOG)), events=events)
