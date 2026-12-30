"""Deterministic evaluation opponents. Each match gets a new decision function."""
from simulator.arena import MAX_TICKS, _COSTS, _PLAYS


def _trade(obs, legal, history=None):
    hand = obs[:32].reshape(4, 8).argmax(axis=1)
    elixir = round(float(obs[40]) * 20) / 2
    tick = round(float(obs[41]) * MAX_TICKS)
    enemy_hp = round(float(obs[43]) * 100)
    refill = 0.5 if tick < 48 else 1.0
    incoming, outgoing, guard, enemy_guard = (obs[44:] * 24).reshape(4, 2).tolist()

    # The economist demands a good return per elixir. The adaptive opponent
    # cycles more freely but builds a larger reserve after seeing heavy attacks.
    price, reserve = 3.25, 2
    if history is not None:
        for lane in (0, 1):
            history[lane] = 0.85 * history[lane] + incoming[lane]
        price, reserve = 1.5, 3 + min(2, sum(history) / 12)

    remaining = MAX_TICKS - 1 - tick
    reserve = min(reserve, remaining)
    price = min(price, remaining)
    best, move = (0 if elixir < 10 else -float("inf")), 0
    for slot, card in enumerate(hand):
        pressure, block, direct = _PLAYS[card]
        cost = _COSTS[card]
        for lane in (0, 1):
            action = 1 + 2 * slot + lane
            if not legal[action]:
                continue
            stopped = min(block, max(0, incoming[lane] - guard[lane]))
            # Today's outgoing attack and guard decay resolve before the new hit.
            shield = max(0, enemy_guard[lane] - outgoing[lane] - 5)
            hit = max(0, pressure - shield) if remaining else 0
            score = hit + 1.3 * (direct + stopped) - price * cost
            if not stopped:
                score -= 7 * max(0, reserve - (elixir + refill - cost))
            if history is not None:
                # Unused guard can cover a follow-up in a repeatedly attacked lane.
                spare = max(0, block - stopped - 5)
                score += spare * min(0.5, history[lane] / 48)
            score += 7 * max(0, elixir + refill - 8)
            if direct >= enemy_hp:
                score += 100
            if score > best:
                best, move = score, action
    return move


def _adaptive_challenger():
    history = [0.0, 0.0]
    return lambda obs, legal: _trade(obs, legal, history)


CHALLENGERS = {"economist": lambda: _trade, "adaptive": _adaptive_challenger}
