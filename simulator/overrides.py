"""Matched interventions on disagreements between PPO and the efficient rules."""
from collections import Counter

from simulator.arena import _PLAYS
from simulator.diagnose import diagnose
from simulator.learning import pick
from simulator.paired import paired_summary
from simulator.pilot4 import rules_only


def _override_class(obs, move, rule):
    if move == rule:
        return None

    def blocked(action):
        if not action:
            return 0
        slot, lane = divmod(action - 1, 2)
        card = obs[slot * 8:slot * 8 + 8].argmax()
        exposed = round(float(obs[44 + lane] - obs[48 + lane]) * 24)
        return min(max(0, exposed), _PLAYS[card][1])

    # Give lost immediate defense priority over a delay or a different play.
    if blocked(move) < blocked(rule):
        return "less_block"
    if not rule:
        return "spend"
    if not move:
        return "delay"
    return "alternate"


def investigate_overrides(model, seed, pairs, opponent):
    """Baseline counts describe original trajectories. Each replay reverts one class.

    Effects are replay minus PPO. Counts can change on later ticks, so the four
    interventions are separate experiments and their effects do not add.
    """
    if not model.efficient:
        raise ValueError("Expected an efficient strategic checkpoint")
    rules = rules_only(model)
    decisions = {}
    counts, replacements = Counter(), Counter()

    def chooser(revert=None):
        def decide(obs, legal):
            # Only the actor and rules are stateless. The opponent resets each game.
            key = obs.tobytes(), legal.tobytes()
            if key not in decisions:
                move, rule = pick(model, obs, legal), pick(rules, obs, legal)
                decisions[key] = move, rule, _override_class(obs, move, rule)
            move, rule, reason = decisions[key]
            if reason is not None:
                if revert is None:
                    counts[reason] += 1
                elif reason == revert:
                    replacements[reason] += 1
                    return rule
            return move
        return decide

    baseline = diagnose(chooser(), seed, pairs, opponent=opponent)
    fields = ("wins", "draws", "losses", "score", "win_rate", "mean_hp_diff",
              "elixir_spent", "blocked_pressure", "ticks")
    games = baseline["games"]
    classes = {}
    for name in ("less_block", "spend", "delay", "alternate"):
        replay = diagnose(chooser(name), seed, pairs, opponent=opponent) if counts[name] else baseline
        changes = [{k: b[k] - a[k] for k in ("win_rate", "score", "mean_hp_diff")}
                   for a, b in zip(baseline["openings"], replay["openings"])]
        paired = paired_summary(changes)
        classes[name] = dict(count=counts[name], replacements=replacements[name], score=replay["score"],
                             delta_score=paired["delta"]["score"], score_ci95=paired["ci95"]["score"],
                             score_changes=[entry["score"] for entry in changes],
                             delta_hp=paired["delta"]["mean_hp_diff"],
                             delta_spend=(replay["elixir_spent"] - baseline["elixir_spent"]) / games,
                             delta_blocked=(replay["blocked_pressure"] - baseline["blocked_pressure"]) / games)
    return dict(seed=seed, pairs=pairs, opponent=opponent, games=games,
                baseline={k: baseline[k] for k in fields}, overrides=sum(counts.values()), classes=classes)
