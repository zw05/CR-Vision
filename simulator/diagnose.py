"""Resource and defense accounting against held-out challengers."""
from collections import Counter

from data_pipeline.decks import HOG
from simulator.arena import Arena, _COSTS, _PLAYS
from simulator.challengers import CHALLENGERS
from simulator.evaluate import _defense


_TIMING_FIELDS = (
    "ticks", "waits", "waits_at_eight_or_more", "opportunities_at_eight_or_more",
    "near_full_waits", "near_full_opportunities", "full_elixir_waits", "full_elixir_opportunities",
    "threats", "defense_opportunities", "timely_defenses", "exposed_pressure",
    "blockable_pressure", "missed_blockable_pressure",
)
_WAITING_FIELDS = tuple(
    prefix + key for prefix in ("wait8_", "spend8_")
    for key in ("decisions", "next_turns", "threats", "affordable", "lost_block",
                "unaffordable", "damage_taken")
)


def _next_turn(arena, seat, legal, prefix, prior_block, counts):
    """Compare both hands against the same observed pressure after guard."""
    counts[prefix + "next_turns"] += 1
    exposed = max(p - g for p, g in zip(arena.incoming[seat], arena.guard[seat]))
    if exposed <= 0:
        return
    blocks = [min(exposed, _PLAYS[c][1]) for c in arena.hands[seat]]
    best = max(blocks)
    ready = max((b for i, b in enumerate(blocks) if legal[1 + 2 * i]), default=0)
    counts[prefix + "threats"] += 1
    counts[prefix + "affordable"] += ready > 0
    counts[prefix + "lost_block"] += best < min(exposed, prior_block)
    counts[prefix + "unaffordable"] += ready < best


def _diagnostic_leg(policy, opening, seat, opponent, counts, cards, timing, waiting):
    arena = Arena(opening)
    foe = 1 - seat
    start = arena.elixir[seat]
    own_hp, enemy_hp = arena.hp[seat], arena.hp[foe]
    spent = 0
    previous = None
    while not arena.done:
        legal = arena.legal(seat)
        if previous:
            _next_turn(arena, seat, legal, previous, prior_block, counts)
            hp = arena.hp[seat]
        current = None
        move = policy(arena.observe(seat), legal)
        reply = opponent(arena.observe(foe), arena.legal(foe))
        _defense(arena, seat, legal, move, counts)
        elixir = arena.elixir[seat]
        counts["low_reserve_ticks"] += elixir < 2
        if elixir >= 8 and any(legal[1:]):
            counts["waits_at_eight_or_more"] += int(not move)
            if timing:
                counts["opportunities_at_eight_or_more"] += 1
                if elixir == 10:
                    counts["full_elixir_opportunities"] += 1
                    counts["full_elixir_waits"] += int(not move)
                elif elixir >= 9:
                    counts["near_full_opportunities"] += 1
                    counts["near_full_waits"] += int(not move)
                elif waiting:
                    current = "spend8_" if move else "wait8_"
                    counts[current + "decisions"] += 1
                    prior_block = max(_PLAYS[c][1] for c in arena.hands[seat])
        if move:
            card = arena.hands[seat][(move - 1) // 2]
            spent += _COSTS[card]
            cards[card] += 1
        else:
            counts["waits"] += 1
        actions = (reply, move) if seat else (move, reply)
        arena.step(*actions)
        if previous:
            counts[previous + "damage_taken"] += hp - arena.hp[seat]
        previous = current

    counts["wins"] += arena.winner == seat
    counts["draws"] += arena.winner == -1
    counts["ticks"] += arena.tick
    counts["damage_dealt"] += enemy_hp - arena.hp[foe]
    counts["damage_taken"] += own_hp - arena.hp[seat]
    counts["elixir_spent"] += spent
    counts["unused_elixir"] += arena.elixir[seat]
    # The arena credits regeneration even on the terminal tick.
    refill = min(arena.tick, 48) * 0.5 + max(0, arena.tick - 48)
    counts["overflow_elixir"] += start + refill - spent - arena.elixir[seat]


def diagnose(policy, seed, pairs, *, opponent="economist", timing=False, waiting=False):
    """With timing and waiting, track the turn after playable waits and spends at 8–8.5."""
    if type(seed) is not int or seed < 0 or type(pairs) is not int or pairs < 1:
        raise ValueError("Expected a nonnegative seed and positive integer pairs")
    factory = opponent if callable(opponent) else CHALLENGERS.get(opponent)
    if factory is None:
        raise ValueError("Unknown diagnostic opponent")
    totals = Counter(waits=0, waits_at_eight_or_more=0, threats=0, no_defense_available=0,
                     timely_defenses=0, exposed_pressure=0, blockable_pressure=0, blocked_pressure=0)
    cards = [0] * len(HOG)
    openings = []
    fields = _TIMING_FIELDS + _WAITING_FIELDS if waiting else _TIMING_FIELDS
    for opening in range(seed, seed + pairs):
        counts = Counter(dict.fromkeys(fields, 0)) if timing else Counter()
        for seat in (0, 1):
            _diagnostic_leg(policy, opening, seat, factory(), counts, cards, timing, waiting)
        if timing:
            counts["defense_opportunities"] = counts["threats"] - counts["no_defense_available"]
            counts["missed_blockable_pressure"] = counts["blockable_pressure"] - counts["blocked_pressure"]
        totals.update(counts)
        openings.append(dict(seed=opening, score=(counts["wins"] + counts["draws"] / 2) / 2,
                             win_rate=counts["wins"] / 2,
                             mean_hp_diff=(counts["damage_dealt"] - counts["damage_taken"]) / 2,
                             elixir_spent=counts["elixir_spent"], damage_dealt=counts["damage_dealt"],
                             damage_taken=counts["damage_taken"], blocked_pressure=counts["blocked_pressure"],
                             no_defense_available=counts["no_defense_available"]))
        if timing:
            openings[-1].update({key: counts[key] for key in fields})

    games = 2 * pairs
    spent = totals["elixir_spent"]
    return dict(totals, seed=seed, pairs=pairs, games=games,
                losses=games - totals["wins"] - totals["draws"],
                score=(totals["wins"] + totals["draws"] / 2) / games, win_rate=totals["wins"] / games,
                mean_hp_diff=(totals["damage_dealt"] - totals["damage_taken"]) / games,
                damage_per_elixir=totals["damage_dealt"] / spent if spent else None,
                blocked_per_elixir=totals["blocked_pressure"] / spent if spent else None,
                cards=dict(zip(HOG, cards)), openings=openings)
