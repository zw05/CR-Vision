"""Pilot 7 inference. Keep PPO unless a tactical alternative clears a specific test."""
from simulator.arena import MAX_TICKS, _COSTS, _PLAYS


def selective_action(obs, legal, move, rule, *, defense=True, tempo=True):
    """Return the chosen action and the reason for replacing a greedy PPO move."""
    if move == rule or not rule or not legal[rule]:
        return move, None

    slot, lane = divmod(rule - 1, 2)
    card = obs[slot * 8:slot * 8 + 8].argmax()
    pressure, block, direct = _PLAYS[card]
    cost = _COSTS[card]
    tick = round(float(obs[41]) * MAX_TICKS)
    last = tick == MAX_TICKS - 1
    elixir = round(float(obs[40]) * 20) / 2

    def due(i):
        return max(0, round(float(obs[44 + i] - obs[48 + i]) * 24))

    saved = min(block, due(lane))
    if saved:
        if not defense:
            return move, None
        # Compare uncovered damage this tick, including a hit in the other lane.
        loss = due(0) + due(1)
        hp = round(float(obs[42]) * 100)
        if move:
            slot, side = divmod(move - 1, 2)
            played = obs[slot * 8:slot * 8 + 8].argmax()
            _, guard, hit = _PLAYS[played]
            if hit >= round(float(obs[43]) * 100):
                return move, None
            stopped = min(guard, due(side))
            efficient = cost <= _COSTS[played] and saved - stopped > max(0, hit - direct)
        else:
            stopped = 0
            refill = 0.5 if tick < 48 else 1
            efficient = last or elixir - cost + refill >= 2
        if efficient or loss - saved < hp <= loss - stopped:
            return rule, "defense"
    elif tempo and not move and elixir >= 8:
        # At eight even a four-cost play leaves a response. Existing pressure
        # and guard decay resolve before the new attack reaches the lane.
        shield = max(0, round(float(obs[50 + lane] - obs[46 + lane]) * 24) - 5)
        if direct or (not last and (pressure > shield or cost == 1)):
            return rule, "tempo"
    return move, None
