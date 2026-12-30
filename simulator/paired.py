"""Compare greedy policies on the same deals with each policy playing both seats."""
import numpy as np

from simulator.arena import Arena


_PAIRED_METRICS = ("win_rate", "score", "mean_hp_diff")


def paired_summary(openings):
    """Percentile intervals over opening deltas, conditional on the fixed policies."""
    if not openings:
        raise ValueError("Expected at least one opening")
    values = np.array([[row[key] for key in _PAIRED_METRICS] for row in openings], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Opening deltas must be finite")
    # Keep both seats and all metrics together on each bootstrap draw.
    rng = np.random.default_rng(4)
    indices = rng.integers(len(values), size=(5000, len(values)))
    samples = values[indices].mean(axis=1)
    bounds = np.percentile(samples, [2.5, 97.5], axis=0).T
    return dict(delta=dict(zip(_PAIRED_METRICS, values.mean(axis=0).tolist())),
                ci95=dict(zip(_PAIRED_METRICS, bounds.tolist())))


def _paired_leg(policy, opponent, opening, seat):
    arena = Arena(opening)
    players = (opponent, policy) if seat else (policy, opponent)
    while not arena.done:
        first = players[0](arena.observe(0), arena.legal(0))
        second = players[1](arena.observe(1), arena.legal(1))
        arena.step(first, second)
    win = int(arena.winner == seat)
    return win, win + 0.5 * (arena.winner == -1), arena.hp[seat] - arena.hp[1 - seat]


def compare_pair(rules, trained, opponent_factory, seed, pairs):
    """Return trained minus rules. Candidate policies are stateless, opponents reset per game."""
    if type(seed) is not int or seed < 0 or type(pairs) is not int or pairs < 1:
        raise ValueError("Expected a nonnegative seed and positive integer pairs")
    report = dict(seed=seed, pairs=pairs)
    by_opening = {}
    for name, policy in (("rules", rules), ("trained", trained)):
        legs = np.array([[_paired_leg(policy, opponent_factory(), opening, seat) for seat in (0, 1)]
                         for opening in range(seed, seed + pairs)])
        by_opening[name] = legs.mean(axis=1)
        games = 2 * pairs
        wins = int(legs[:, :, 0].sum())
        draws = int((legs[:, :, 1] == 0.5).sum())
        report[name] = dict(games=games, wins=wins, draws=draws, losses=games - wins - draws,
                            **dict(zip(_PAIRED_METRICS, by_opening[name].mean(axis=0).tolist())))
    deltas = by_opening["trained"] - by_opening["rules"]
    openings = [dict(zip(_PAIRED_METRICS, row)) for row in deltas.tolist()]
    return dict(report, openings=openings, **paired_summary(openings))
