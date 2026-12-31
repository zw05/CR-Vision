"""Pilot 8. Reconsider selected waits after Pilot 7 defense."""
from simulator.arena import MAX_TICKS, _COSTS, _PLAYS


def waiting_action(obs, legal, move, rule):
    """Spend for a better defensive hand or direct damage with cover."""
    if move or not rule or not legal[rule]:
        return move
    elixir = round(float(obs[40]) * 20) / 2
    if elixir not in (8, 8.5):
        return move

    slot = (rule - 1) // 2
    hand = obs[:40].reshape(5, 8).argmax(axis=1).tolist()
    card = hand[slot]
    direct = _PLAYS[card][2]
    tick = round(float(obs[41]) * MAX_TICKS)
    if tick == MAX_TICKS - 1 or direct >= round(float(obs[43]) * 100):
        return rule if direct else move

    # Even an early four-cost play leaves 4.5, enough for every Hog card.
    # Compare the strongest block available in either lane after cycling.
    before = max(_PLAYS[c][1] for c in hand[:4])
    hand[slot] = hand.pop()
    after = max(_PLAYS[c][1] for c in hand)
    if (direct and after >= before) or (_COSTS[card] == 1 and after > before):
        return rule
    return move
