"""Paired Pilot 4 evaluation of the frozen Pilot 3 strategic actors."""
import hashlib
import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch

from simulator.challengers import CHALLENGERS
from simulator.learning import load_policy, pick
from simulator.paired import compare_pair, paired_summary

PILOT_SEEDS = (26, 1026, 2026)


def rules_only(model):
    """Keep tactics, wait constraint and tie-breaking. Remove only the actor's correction."""
    if not model.strategic or not model.avoid_full_wait:
        raise ValueError("Expected a strategic Pilot 3 policy with the full-elixir rule")
    rules = deepcopy(model).eval().requires_grad_(False)
    for parameter in rules.actor.parameters():
        parameter.zero_()
    return rules


def summarize_pairs(rows):
    """Average fixed checkpoint/opponent effects within each opening before resampling."""
    first = rows[0]
    if any((r["seed"], r["pairs"]) != (first["seed"], first["pairs"]) for r in rows):
        raise ValueError("Opening ranges must match")
    openings = [{metric: sum(r["openings"][i][metric] for r in rows) / len(rows)
                 for metric in first["delta"]} for i in range(first["pairs"])]
    result = paired_summary(openings)
    for arm in ("rules", "trained"):
        result[arm] = {k: sum(r[arm][k] for r in rows) / len(rows) for k in first["delta"]}
    return result


def load_pilot3(inputs):
    """Load the same private strategic opponents for evaluation and frozen training."""
    manifests = list(Path(inputs).rglob("selfplay/comparison.json"))
    if len(manifests) != 1:
        raise ValueError("Attach only the private Pilot 3 notebook output with selfplay/comparison.json")
    manifest = manifests[0]
    source = json.loads(manifest.read_bytes())
    if (source["seeds"] != list(PILOT_SEEDS) or source["eval_seed"] != 20000
            or source["games"] != 512 or source["pairs"] != 50):
        raise ValueError("Unexpected Pilot 3 manifest")
    torch.set_num_threads(1)
    models, hashes = {}, {}
    for s in PILOT_SEEDS:
        path = manifest.parent / str(s) / "strategic" / "policy.npz"
        models[s] = load_policy(path)
        if not models[s].strategic or not models[s].avoid_full_wait or models[s].efficient:
            raise ValueError("Expected an original strategic Pilot 3 checkpoint")
        hashes[s] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(set(hashes.values())) != len(PILOT_SEEDS):
        raise ValueError("Expected three different checkpoints")
    return models, hashes


def run_pilot4(inputs, output, seed=40000, pairs=100):
    if type(seed) is not int or seed < 40000 or type(pairs) is not int or pairs < 1:
        raise ValueError("Use fresh openings starting at 40000 or higher and a positive pair count")
    models, hashes = load_pilot3(inputs)
    matches = []
    for index, s in enumerate(PILOT_SEEDS):
        rules = partial(pick, rules_only(models[s]))
        trained = partial(pick, models[s])
        # Rotate to a different checkpoint to avoid a trained policy playing itself.
        rival = PILOT_SEEDS[(index + 1) % len(PILOT_SEEDS)]
        opponents = dict(CHALLENGERS, tactics=lambda: rules,
                         frozen=lambda: partial(pick, models[rival]))
        for name, factory in opponents.items():
            print("Evaluating", s, name, flush=True)
            row = compare_pair(rules, trained, factory, seed, pairs)
            row.update(checkpoint=s, opponent=name)
            if name == "frozen":
                row["opponent_checkpoint"] = rival
            matches.append(row)

    # The two unseen challengers are the primary test. Head-to-head checks stay separate.
    primary = summarize_pairs([r for r in matches if r["opponent"] in CHALLENGERS])
    by_opponent = {name: summarize_pairs([r for r in matches if r["opponent"] == name])
                   for name in opponents}
    details = [{k: v for k, v in row.items() if k != "openings"} for row in matches]
    summary = dict(schema="hog-ppo-evaluation.v1", seed=seed, pairs=pairs, checkpoint_sha256=hashes,
                   games=len(matches) * pairs * 4, primary=primary, by_opponent=by_opponent, results=details)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "openings.json").write_text(json.dumps(matches, allow_nan=False), encoding="utf8")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    return summary
