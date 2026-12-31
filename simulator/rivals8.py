"""Pilot 8 opponents using only the visible hand, preview and public arena."""
from simulator.arena import MAX_TICKS, _COSTS, _PLAYS


def _rival8(sentry):
    last_hog = -10

    def choose(obs, legal):
        nonlocal last_hog
        hand = obs[:40].reshape(5, 8).argmax(axis=1).tolist()
        elixir = round(float(obs[40]) * 20) / 2
        tick = round(float(obs[41]) * MAX_TICKS)
        left = MAX_TICKS - tick - 1
        hp, foe_hp = (round(float(x) * 100) for x in obs[42:44])
        incoming, outgoing, guard, shield = (obs[44:] * 24).reshape(4, 2).tolist()
        due = [max(0, hit - cover) for hit, cover in zip(incoming, guard)]
        exposed = sum(due)
        if 24 in incoming:
            last_hog = tick
        # Four other plays must rotate through the queue before Hog can return.
        counter = not sentry and tick - last_hog < 4
        available = elixir + (0.5 if tick < 48 else 1)

        def response(skip, budget):
            return max((_PLAYS[c][1] for i, c in enumerate(hand)
                        if i != skip and _COSTS[c] <= budget), default=0)

        # Waiting keeps the preview out of hand. Playing replaces one slot.
        holding = response(4, available) if sentry and left else 0
        best, move = (0, 0) if elixir < 10 else (-1, 0), 0
        for slot, card in enumerate(hand[:4]):
            pressure, block, direct = _PLAYS[card]
            cost = _COSTS[card]
            after = available - cost
            cover = response(slot, after) if sentry and left and after >= 1 else 0
            for lane in (0, 1):
                action = 1 + 2 * slot + lane
                if not legal[action]:
                    continue
                saved = min(block, due[lane])
                survives = exposed - saved < hp
                if direct >= foe_hp:
                    rank = (4 if survives else 2, saved)
                elif not survives:
                    continue
                elif not left:
                    rank = (0, saved + direct)
                else:
                    hit = max(0, pressure - max(0, shield[lane] - outgoing[lane] - 5))
                    if sentry:
                        value = saved + direct + 0.55 * hit + 0.45 * (cover - holding)
                    else:
                        # Rotate cheaply between counterattacks, keeping a response.
                        value = 1.5 * (saved + direct) + 2 * (cost == 1) + hit * (0.85 if counter else 0.5)
                        if not saved:
                            value -= 6 * max(0, min(2 if counter else 3, left) - after)
                    value -= min(left, 1.5 if counter else 3) * cost
                    value += 4 * max(0, available - 8)
                    rank = (3 if exposed >= hp else 0, value)
                if rank > best:
                    best, move = rank, action
        return move

    return choose


RIVALS8 = {"sentry": lambda: _rival8(True), "riposte": lambda: _rival8(False)}
