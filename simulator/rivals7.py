"""Pilot 7 evaluation opponents. Each factory owns one match's state."""
from simulator.arena import MAX_TICKS, _COSTS, _PLAYS


def _rival7(blitz):
    follow_up = False

    def choose(obs, legal):
        nonlocal follow_up
        hand = obs[:40].reshape(5, 8).argmax(axis=1).tolist()
        elixir = round(float(obs[40]) * 20) / 2
        tick = round(float(obs[41]) * MAX_TICKS)
        left = MAX_TICKS - tick - 1
        hp, foe_hp = (round(float(x) * 100) for x in obs[42:44])
        incoming, outgoing, guard, shield = (obs[44:] * 24).reshape(4, 2).tolist()
        due = [max(0, hit - cover) for hit, cover in zip(incoming, guard)]
        exposed = sum(due)
        # Both heavy attackers cost four. The fifth card enters after the first play.
        refill = 0.5 if tick < 48 else 1
        loaded = blitz and left >= 2 and sum(_PLAYS[c][0] >= 11 for c in hand) == 2
        pair = loaded and elixir + refill >= 8
        reserve = min(left, 5 if hp > foe_hp and left <= 12 else 3)
        best, move, start = (0, 0), 0, False
        for slot, card in enumerate(hand[:4]):
            pressure, block, direct = _PLAYS[card]
            cost = _COSTS[card]
            for lane in (0, 1):
                action = 1 + 2 * slot + lane
                if not legal[action]:
                    continue
                saved = min(block, due[lane])
                survives = exposed - saved < hp
                hit = max(0, pressure - max(0, shield[lane] - outgoing[lane] - 5)) if left else 0
                if direct >= foe_hp:
                    rank = (9 if survives else 7, saved)
                elif not survives:
                    continue
                elif left == 0:
                    rank = (0, direct + saved)
                elif exposed >= hp or (saved and exposed >= 8):
                    rank = (8, saved + direct + 0.2 * hit - cost)
                elif saved and saved + direct >= 2 * cost:
                    rank = (6, saved + direct + 0.2 * hit - 2 * cost)
                elif blitz and hit and (follow_up or (pair and pressure >= 11)):
                    rank = (5, hit)
                elif not blitz and direct and elixir - cost + refill >= reserve:
                    # Siege banks a larger defense when protecting a late lead.
                    rank = (4, direct)
                elif blitz and not loaded and direct and elixir >= 6 and elixir - cost + refill >= 3:
                    # Rotate with spells when a two-hit sequence is unavailable.
                    rank = (3, direct)
                elif left <= 3 or elixir >= 8:
                    rank = (3, hit + direct - cost)
                elif elixir >= 5 and cost == 1:
                    rank = (2, hit)
                else:
                    continue
                if rank > best:
                    best, move = rank, action
                    start = pair and pressure >= 11 and not follow_up
        follow_up = start
        return move

    return choose


RIVALS7 = {"siege": lambda: _rival7(False), "blitz": lambda: _rival7(True)}
