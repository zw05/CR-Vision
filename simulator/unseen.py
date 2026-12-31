"""Held-out decision policies for Pilot 6. Each factory starts a new match."""
from simulator.arena import MAX_TICKS, _COSTS, _PLAYS


def _unseen_policy(track_budget):
    budget, previous_hp, expected_loss = 5, 100, 0
    previous_lane, expected_foe_hp = None, 100

    def choose(obs, legal):
        nonlocal budget, previous_hp, expected_loss, previous_lane, expected_foe_hp
        tick = round(float(obs[41]) * MAX_TICKS)
        left = MAX_TICKS - tick - 1
        elixir = round(float(obs[40]) * 20) / 2
        hp, foe_hp = (round(float(x) * 100) for x in obs[42:44])
        incoming, outgoing, guard, shield = (obs[44:] * 24).reshape(4, 2).tolist()
        due = [max(0, incoming[lane] - guard[lane]) for lane in (0, 1)]
        hand = obs[:40].reshape(5, 8).argmax(axis=1).tolist()
        refill = 0.5 if tick < 48 else 1
        if track_budget and tick:
            # Infer spending from a visible attack, spell or block. Unused
            # defensive cards can go undetected, so this is an estimate.
            direct_loss = previous_hp - hp - expected_loss
            spent = {24: 4, 11: 4, 3: 2, 4: 1}.get(sum(incoming), 0)
            spent += {8: 4, 3: 2}.get(direct_loss, 0)
            if not spent and foe_hp > expected_foe_hp:
                spent = 3 if foe_hp - expected_foe_hp > 6 else 1
            budget = min(10, max(0, budget - spent) + (0.5 if tick <= 48 else 1))

        best, move = (0 if elixir < 10 else -float("inf")), 0
        previous_hp, expected_loss = hp, sum(due)
        unblocked_hp = foe_hp - sum(max(0, p - g) for p, g in zip(outgoing, shield))
        expected_foe_hp = unblocked_hp
        next_lane = None
        for slot, card in enumerate(hand[:4]):
            cost = _COSTS[card]
            pressure, block, direct = _PLAYS[card]
            after = elixir - cost + refill
            bait = not track_budget and cost <= 2 and left > 1 and any(
                _PLAYS[c][0] >= 11 and _COSTS[c] <= after for i, c in enumerate(hand) if i != slot)
            for lane in (0, 1):
                action = 1 + slot * 2 + lane
                if not legal[action]:
                    continue
                save = min(block, due[lane])
                hit = max(0, pressure - max(0, shield[lane] - outgoing[lane] - 5)) if left else 0
                # Large delayed attacks can be countered. Prefer guaranteed
                # damage and efficient rotation over their nominal strength.
                value = 1.5 * save + 2 * direct + (hit if hit < 5 else 0.65 * hit) + 1.5 * (cost == 1)
                if track_budget:
                    reserve = 3 if budget >= 4 else 1
                    if budget < 3:
                        value += hit * 0.5
                    price = 4
                else:
                    # Bait a response with a small hit before a second attack.
                    reserve = 4 if previous_lane is None else 2
                    if bait and hit:
                        value += 3
                    if previous_lane is not None and previous_lane != lane:
                        value += hit * 0.15
                    price = 3.5
                value -= min(price, left) * cost
                if not save:
                    value -= 8 * max(0, min(reserve, left) - after)
                value += 6 * max(0, elixir + refill - 8)
                if sum(due) >= hp and sum(due) - save < hp:
                    value += 50
                if direct >= foe_hp:
                    value += 100
                if value > best:
                    best, move = value, action
                    expected_loss = sum(due) - save
                    expected_foe_hp = unblocked_hp - direct
                    next_lane = lane if hit else None
        previous_lane = next_lane
        return move

    return choose


UNSEEN = {"punish": lambda: _unseen_policy(True), "cascade": lambda: _unseen_policy(False)}
