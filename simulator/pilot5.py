"""Pilot 5. Separate the historical Economist diagnosis from fresh paired evaluation."""
import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch

from simulator.arena import _COSTS
from simulator.challengers import CHALLENGERS
from simulator.diagnose import diagnose
from simulator.learning import load_policy, pick, save_policy, train
from simulator.paired import paired_summary
from simulator.pilot4 import PILOT_SEEDS, load_pilot3, rules_only


def _substitute(policy, rules, relation):
    """Replace only decisions where the rules spend less, more or the same amount."""
    def choose(obs, legal):
        move, alternative = policy(obs, legal), rules(obs, legal)
        if move == alternative:
            return move
        hand = obs[:32].reshape(4, 8).argmax(1)
        def cost(action):
            return _COSTS[hand[(action - 1) // 2]] if action else 0
        difference = cost(alternative) - cost(move)
        return alternative if (difference > 0) - (difference < 0) == relation else move
    return choose


def investigate(pool, pairs):
    rules = partial(pick, rules_only(pool[2026]))
    policies = {str(s): partial(pick, model) for s, model in pool.items()}
    policies["rules"] = rules
    for name, relation in (("spend_less", -1), ("spend_more", 1), ("same_cost", 0)):
        policies[name] = _substitute(policies["2026"], rules, relation)
    return {label: diagnose(policy, 40000, pairs) for label, policy in policies.items()}


def _contrast(rows, before, after, opponents):
    # Resample complete openings, with all seats, seeds and opponents kept together.
    comparisons = [(rows[str(s)][before][opp]["openings"], rows[str(s)][after][opp]["openings"])
                   for s in PILOT_SEEDS for opp in opponents]
    deltas = []
    for i in range(len(comparisons[0][0])):
        deltas.append({k: sum(b[i][k] - a[i][k] for a, b in comparisons) / len(comparisons)
                       for k in ("score", "win_rate", "mean_hp_diff")})
    return paired_summary(deltas)


def run_pilot5(inputs, output, games=512, pairs=100, seed=50000):
    if type(seed) is not int or seed < 50000 or type(pairs) is not int or not 1 <= pairs <= 100:
        raise ValueError("Use fresh evaluation openings and 1 to 100 paired deals")
    if type(games) is not int or games < 16 or games % 16 or max(PILOT_SEEDS) + games > 40000:
        raise ValueError("Use complete 16-game batches before the diagnostic openings")
    pool, hashes = load_pilot3(inputs)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    print("Replaying Pilot 4 Economist openings", flush=True)
    history = investigate(pool, pairs)
    if pairs == 100:
        for name, expected in {"rules": 0.2875, "26": 0.3325, "1026": 0.4275, "2026": 0.2025}.items():
            if history[name]["score"] != expected:
                raise RuntimeError(f"Pilot 4 score mismatch for {name}")
    opening_data = {"history": {name: row.pop("openings") for name, row in history.items()}}
    (root / "diagnosis.json").write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf8")
    rows, training = {}, {}
    # With the correction disabled the efficient rules are identical across seeds.
    control = rules_only(pool[2026])
    control.efficient = True
    tactics = {opp: diagnose(partial(pick, control), seed, pairs, opponent=opp) for opp in CHALLENGERS}
    snapshots = {s: [p.clone() for p in model.parameters()] for s, model in pool.items()}
    for s in PILOT_SEEDS:
        rows[str(s)], training[str(s)] = {"tactics": deepcopy(tactics)}, {}
        for arm in ("pilot3", "efficiency", "frozen"):
            print("Seed", s, arm, flush=True)
            model = pool[s]
            if arm != "pilot3":
                initial, trained, stats = train(s, games, strategic=True, efficient=True,
                                                frozen=pool if arm == "frozen" else None)
                folder = root / str(s) / arm
                folder.mkdir(parents=True, exist_ok=True)
                save_policy(trained, folder / "policy.npz")
                model = load_policy(folder / "policy.npz")
                if not (model.efficient and model.strategic and model.avoid_full_wait) or any(
                        not torch.equal(a, b) for a, b in zip(trained.parameters(), model.parameters())):
                    raise RuntimeError("Checkpoint settings or weights changed")
                if all(torch.equal(a, b) for a, b in zip(initial.actor.parameters(), model.actor.parameters())):
                    raise RuntimeError("Actor did not update")
                if stats["full_elixir_waits"] or (arm == "frozen" and stats["opponents"]["frozen"] != games // 4):
                    raise RuntimeError("Unexpected training schedule or wait behavior")
                (folder / "training.json").write_text(json.dumps(stats, allow_nan=False), encoding="utf8")
                training[str(s)][arm] = {k: v for k, v in stats.items() if k != "losses"}
            rows[str(s)][arm] = {opp: diagnose(partial(pick, model), seed, pairs, opponent=opp)
                                 for opp in CHALLENGERS}
    for s, model in pool.items():
        if any(not torch.equal(a, b) for a, b in zip(snapshots[s], model.parameters())):
            raise RuntimeError("Frozen opponent changed")
    contrasts = {}
    for before, after in (("pilot3", "efficiency"), ("efficiency", "frozen"), ("pilot3", "frozen"),
                          ("tactics", "frozen"), ("tactics", "efficiency")):
        contrasts[f"{after}_minus_{before}"] = {
            key: _contrast(rows, before, after, group)
            for key, group in (("both", tuple(CHALLENGERS)), ("economist", ("economist",)),
                               ("adaptive", ("adaptive",)))}
    opening_data["tactics"] = {opp: data.pop("openings") for opp, data in tactics.items()}
    for s, arms in rows.items():
        del arms["tactics"]
        opening_data[s] = {arm: {opp: data.pop("openings") for opp, data in opponents.items()}
                           for arm, opponents in arms.items()}
    report = dict(schema="hog-pilot5.v1", games_per_run=games, seed=seed, pairs=pairs,
                  checkpoint_sha256=hashes, training=training, results=rows, tactics=tactics, contrasts=contrasts)
    (root / "openings.json").write_text(json.dumps(opening_data, allow_nan=False), encoding="utf8")
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    return report
