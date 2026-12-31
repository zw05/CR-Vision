"""Matched waiting decisions with the frozen Pilot 7 defense candidate."""
import json
from pathlib import Path

import torch

from simulator.challengers import CHALLENGERS
from simulator.diagnose import diagnose
from simulator.pilot4 import PILOT_SEEDS, rules_only
from simulator.pilot5 import _contrast
from simulator.pilot6 import _load_efficiency
from simulator.pilot7 import _cached_pick
from simulator.rivals7 import RIVALS7
from simulator.rivals8 import RIVALS8
from simulator.selective import selective_action
from simulator.unseen import UNSEEN
from simulator.waiting import waiting_action


def _waiting_arm(ppo, rules, arm, opponent, seed, pairs):
    switches = 0

    def choose(obs, legal):
        nonlocal switches
        move = ppo(obs, legal)
        if arm == "pilot5":
            return move
        threatened = obs[44] > obs[48] or obs[45] > obs[49]
        if not threatened and (move or obs[40] < 0.8):
            return move
        rule = rules(obs, legal)
        action, reason = selective_action(obs, legal, move, rule, defense=True, tempo=arm == "combined")
        if reason == "tempo":
            switches += 1
        if arm == "waiting" and not action:
            action = waiting_action(obs, legal, action, rule)
            switches += int(bool(action))
        return action

    result = diagnose(choose, seed, pairs, opponent=opponent, timing=True, waiting=True)
    result["waits_replaced"] = switches
    return result


@torch.inference_mode()
def run_pilot8(inputs, output, pairs=100, seed=81000):
    if type(seed) is not int or seed < 81000 or type(pairs) is not int or not 1 <= pairs <= 100:
        raise ValueError("Use 1 to 100 fresh opening pairs from 81000 onward")
    torch.set_num_threads(1)
    models, hashes = _load_efficiency(inputs, 512)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    known = {**CHALLENGERS, **UNSEEN, **RIVALS7}
    opponents = {**known, **RIVALS8}
    groups = {"new": tuple(RIVALS8), "familiar": tuple(known), "punish_cascade": tuple(UNSEEN)}
    arms = ("pilot5", "defense", "combined", "waiting")
    baseline = {}
    rows = {str(s): {arm: {} for arm in arms} for s in PILOT_SEEDS}
    rules_model = rules_only(models[26])
    for name, factory in opponents.items():
        print("Evaluating", name, flush=True)
        rules = _cached_pick(rules_model)
        baseline[name] = diagnose(rules, seed, pairs, opponent=factory, timing=True, waiting=True)
        for s, model in models.items():
            ppo = _cached_pick(model)
            for arm in arms:
                rows[str(s)][arm][name] = _waiting_arm(ppo, rules, arm, factory, seed, pairs)

    for variants in rows.values():
        variants["rules"] = baseline
    contrasts = {}
    for before, after in (("defense", "waiting"), ("rules", "defense"),
                          ("pilot5", "defense"), ("defense", "combined")):
        contrasts[f"{after}_minus_{before}"] = {
            label: _contrast(rows, before, after, names)
            for label, names in {**groups, **{k: (k,) for k in opponents}}.items()}
    for variants in rows.values():
        del variants["rules"]
    for name in opponents:
        records = {"rules": baseline[name].pop("openings")}
        for s, variants in rows.items():
            records[s] = {arm: stats[name].pop("openings") for arm, stats in variants.items()}
        (root / f"{name}.json").write_text(json.dumps(records, allow_nan=False), encoding="utf8")
    summary = dict(schema="hog-pilot8.v1", seed=seed, pairs=pairs, checkpoint_sha256=hashes,
                   groups=groups, rules=baseline, results=rows, contrasts=contrasts)
    (root / "summary.json").write_text(json.dumps(summary, allow_nan=False), encoding="utf8")
    return summary
