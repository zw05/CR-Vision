"""Pilot 7. Compare two decision changes on frozen Pilot 5 efficiency checkpoints."""
import json
from pathlib import Path

import torch

from simulator.challengers import CHALLENGERS
from simulator.diagnose import diagnose
from simulator.learning import pick
from simulator.pilot4 import PILOT_SEEDS, rules_only
from simulator.pilot5 import _contrast
from simulator.pilot6 import _load_efficiency
from simulator.rivals7 import RIVALS7
from simulator.selective import selective_action
from simulator.unseen import UNSEEN


def _cached_pick(model):
    # Share only stateless greedy choices between arms. Drop the cache per opponent.
    choices = {}

    def choose(obs, legal):
        key = obs.tobytes(), legal.tobytes()
        if key not in choices:
            choices[key] = pick(model, obs, legal)
        return choices[key]
    return choose


def _evaluate_arm(ppo, rules, arm, opponent, seed, pairs):
    defense = arm in ("defense", "combined")
    tempo = arm in ("tempo", "combined")
    counts = dict(defense=0, tempo=0)

    def choose(obs, legal):
        move = ppo(obs, legal)
        # A switch requires exposed pressure or a high-elixir wait.
        threatened = obs[44] > obs[48] or obs[45] > obs[49]
        if not ((defense and threatened) or (tempo and not move and obs[40] >= 0.8)):
            return move
        action, reason = selective_action(obs, legal, move, rules(obs, legal),
                                          defense=defense, tempo=tempo)
        if reason:
            counts[reason] += 1
        return action

    row = diagnose(choose, seed, pairs, opponent=opponent, timing=True)
    row["substitutions"] = counts
    return row


@torch.inference_mode()
def run_pilot7(inputs, output, pairs=100, seed=71000):
    if type(seed) is not int or seed < 71000 or type(pairs) is not int or not 1 <= pairs <= 100:
        raise ValueError("Use 1 to 100 fresh opening pairs from 71000 onward")
    torch.set_num_threads(1)
    models, hashes = _load_efficiency(inputs, 512)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    arms = ("pilot5", "defense", "tempo", "combined")
    known = {**CHALLENGERS, **UNSEEN}
    opponents = {**known, **RIVALS7}
    rules_model = rules_only(models[26])
    baseline = {}
    rows = {str(s): {arm: {} for arm in arms} for s in PILOT_SEEDS}
    for name, factory in opponents.items():
        print("Evaluating", name, flush=True)
        rules = _cached_pick(rules_model)
        baseline[name] = diagnose(rules, seed, pairs, opponent=factory, timing=True)
        for s, model in models.items():
            ppo = _cached_pick(model)
            for arm in arms:
                rows[str(s)][arm][name] = _evaluate_arm(ppo, rules, arm, factory, seed, pairs)

    # Pair every arm to exactly the same deterministic rules results and deals.
    for variants in rows.values():
        variants["rules"] = baseline
    groups = {"new": tuple(RIVALS7), "familiar": tuple(known), **{k: (k,) for k in opponents}}
    contrasts = {f"{after}_minus_{before}": {k: _contrast(rows, before, after, names)
                 for k, names in groups.items()} for before, after in (
                     ("pilot5", "combined"), ("pilot5", "defense"), ("pilot5", "tempo"),
                     ("rules", "combined"))}
    for variants in rows.values():
        del variants["rules"]
    for name in opponents:
        records = {"rules": baseline[name].pop("openings")}
        for s, variants in rows.items():
            records[s] = {arm: stats[name].pop("openings") for arm, stats in variants.items()}
        (root / f"{name}.json").write_text(json.dumps(records, allow_nan=False), encoding="utf8")

    summary = dict(schema="hog-pilot7.v1", seed=seed, pairs=pairs, checkpoint_sha256=hashes,
                   groups={k: groups[k] for k in ("new", "familiar")},
                   rules=baseline, results=rows, contrasts=contrasts)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    return summary
