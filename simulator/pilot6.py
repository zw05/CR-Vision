"""Pilot 6. Diagnose Pilot 5 decisions and change only the PPO reward for retraining."""
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from simulator.challengers import CHALLENGERS
from simulator.diagnose import diagnose
from simulator.learning import load_policy, pick, save_policy, train
from simulator.overrides import investigate_overrides
from simulator.pilot4 import PILOT_SEEDS, rules_only
from simulator.pilot5 import _contrast
from simulator.unseen import UNSEEN


def _load_efficiency(inputs, games):
    manifests = list(Path(inputs).rglob("pilot5/summary.json"))
    if len(manifests) != 1:
        raise ValueError("Attach exactly one Pilot 5 notebook output")
    manifest = manifests[0]
    source = json.loads(manifest.read_bytes())
    if source["schema"] != "hog-pilot5.v1" or source["games_per_run"] != games or source["seed"] != 50000:
        raise ValueError("Expected the matching Pilot 5 training budget and evaluation split")
    models, hashes = {}, {}
    for s in PILOT_SEEDS:
        stats = source["training"][str(s)]["efficiency"]
        if (stats["gamma"] != 0.92 or stats["games"] != games or stats["updates"] != games // 16 * 3
                or stats["opponents"] != dict(self=games // 2, rush=games // 4, counter=games // 4)):
            raise ValueError("Pilot 5 training settings do not match")
        path = manifest.parent / str(s) / "efficiency" / "policy.npz"
        model = load_policy(path)
        if not (model.efficient and model.strategic and model.avoid_full_wait):
            raise ValueError("Expected the Pilot 5 efficiency policy")
        models[s] = model
        hashes[s] = hashlib.sha256(path.read_bytes()).hexdigest()
    if len(set(hashes.values())) != len(PILOT_SEEDS):
        raise ValueError("Duplicate Pilot 5 checkpoints")
    return models, hashes


def _summarize_overrides(replays):
    """Cluster by opening across all checkpoints, seats and familiar opponents."""
    result = {}
    for kind in replays[0]["classes"]:
        cases = [r["classes"][kind] for r in replays]
        changes = np.mean([case["score_changes"] for case in cases], axis=0)
        samples = np.random.default_rng(4).choice(changes, (5000, len(changes))).mean(axis=1)
        result[kind] = dict(count=sum(case["count"] for case in cases),
                            delta_score=float(changes.mean()),
                            ci95=np.percentile(samples, [2.5, 97.5]).tolist())
    return result


def _train_revised(s, games, folder):
    initial, model, stats = train(s, games, strategic=True, efficient=True, revised_reward=True)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "policy.npz"
    save_policy(model, path)
    restored = load_policy(path)
    if not (restored.efficient and restored.strategic and restored.avoid_full_wait) or any(
            not torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters())):
        raise RuntimeError("Checkpoint changed during reload")
    if all(torch.equal(a, b) for a, b in zip(initial.actor.parameters(), restored.actor.parameters())):
        raise RuntimeError("Actor failed to update")
    if stats["gamma"] != 1 or stats["full_elixir_waits"]:
        raise RuntimeError("Unexpected reward or wait behavior")
    (folder / "training.json").write_text(json.dumps(stats, allow_nan=False), encoding="utf8")
    return restored, {k: v for k, v in stats.items() if k != "losses"}


def run_pilot6(inputs, output, games=512, pairs=100, seed=60000, diagnostic_pairs=50):
    if type(games) is not int or not 16 <= games <= 512 or games % 16:
        raise ValueError("Use complete 16-game batches within the Pilot 5 budget")
    if type(seed) is not int or seed < 60000 or type(pairs) is not int or pairs < 1:
        raise ValueError("Use fresh openings from 60000 onward and a positive pair count")
    if type(diagnostic_pairs) is not int or not 1 <= diagnostic_pairs <= 100:
        raise ValueError("Use 1 to 100 historical opening pairs")
    torch.set_num_threads(1)
    models, hashes = _load_efficiency(inputs, games)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    replays = []
    for s, model in models.items():
        print("Replaying decisions", s, flush=True)
        for opponent in CHALLENGERS:
            replay = investigate_overrides(model, 50000, diagnostic_pairs, opponent)
            replays.append(dict(checkpoint=s, **replay))
    (root / "overrides.json").write_text(json.dumps(replays, allow_nan=False), encoding="utf8")

    # Train and freeze all three revised models before scoring any new opening.
    revised, training = {}, {}
    for s in PILOT_SEEDS:
        print("Training revised reward", s, flush=True)
        revised[s], training[s] = _train_revised(s, games, root / str(s))
    opponents = {**UNSEEN, **CHALLENGERS}

    def score(policy):
        return {name: diagnose(partial(pick, policy), seed, pairs, opponent=factory)
                for name, factory in opponents.items()}

    rules = score(rules_only(models[26]))
    rows = {}
    for s in PILOT_SEEDS:
        print("Evaluating", s, flush=True)
        rows[str(s)] = dict(rules=rules, pilot5=score(models[s]), revised=score(revised[s]))
    groups = {"unseen": tuple(UNSEEN), "familiar": tuple(CHALLENGERS),
              **{k: (k,) for k in opponents}}
    contrasts = {f"{after}_minus_{before}": {k: _contrast(rows, before, after, names)
                 for k, names in groups.items()} for before, after in (
                     ("pilot5", "revised"), ("rules", "revised"), ("rules", "pilot5"))}
    openings = {"rules": {opp: r.pop("openings") for opp, r in rules.items()}}
    for s, arms in rows.items():
        del arms["rules"]
        openings[s] = {arm: {opp: r.pop("openings") for opp, r in cases.items()}
                       for arm, cases in arms.items()}
    summary = dict(schema="hog-pilot6.v1", seed=seed, pairs=pairs, diagnostic_pairs=diagnostic_pairs,
                   checkpoint_sha256=hashes, training=training, overrides=_summarize_overrides(replays),
                   results=rows, rules=rules, contrasts=contrasts)
    (root / "openings.json").write_text(json.dumps(openings, allow_nan=False), encoding="utf8")
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    return summary
