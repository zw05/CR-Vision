"""Paired matches on held-out opening seeds in the offline research arena."""
import random

from data_pipeline.decks import HOG
from simulator.arena import Arena
from simulator.learning import pick


def _scripted(obs, mask):
    cards = tuple(HOG)
    hand = [cards[i] for i in obs[:32].reshape(4, 8).argmax(axis=1)]
    pressure = obs[44:46] - obs[48:50]
    lane = int(pressure.argmax())
    if pressure[lane] > 0:
        defense = ("Cannon", "Musketeer", "Ice Golem", "The Log",
                   "Ice Spirit", "Fireball", "Skeletons")
        for card in defense:
            if card in hand:
                action = 1 + 2 * hand.index(card) + lane
                if mask[action]:
                    return action
    # Save up for a Hog in hand, otherwise cycle the cheapest card.
    slot = hand.index("Hog Rider") if "Hog Rider" in hand else hand.index(min(hand, key=HOG.get))
    action = 1 + 2 * slot + int(obs[50:52].argmin())
    return action if mask[action] else 0


def _play_match(initial, trained, seed, side, baseline, stalls=None):
    arena = Arena(seed)
    rng = random.Random(f"random-policy-{seed}")
    actions = []
    streak = 0
    while not arena.done:
        # Both players decide from the same instant, before either action resolves.
        available = arena.legal(side)
        move = int(pick(trained, arena.observe(side), available))
        if stalls is not None:
            # Measure the evaluated seat before spending or regeneration.
            playable = any(available[1:])
            streak = streak + 1 if playable and move == 0 else 0
            stalls["max_playable_wait_streak"] = max(stalls["max_playable_wait_streak"], streak)
            if playable and arena.elixir[side] == 10:
                stalls["full_elixir_opportunities"] += 1
                stalls["full_elixir_waits"] += move == 0
            elif playable and arena.elixir[side] >= 9:
                stalls["near_full_opportunities"] += 1
                stalls["near_full_waits"] += move == 0
        mask = arena.legal(1 - side)
        if baseline == "vs_random":
            reply = rng.choice([i for i, legal in enumerate(mask) if legal])
        elif baseline == "vs_scripted":
            reply = _scripted(arena.observe(1 - side), mask)
        else:
            reply = int(pick(initial, arena.observe(1 - side), mask))
        pair = [reply, move] if side else [move, reply]
        arena.step(*pair)
        actions.append(pair)
    return dict(seed=seed, actions=actions, winner=int(arena.winner),
                hp=list(map(float, arena.hp)), ticks=arena.tick)


def replay(initial, trained, seed):
    """The first leg against the frozen policy. Player zero is the trained policy."""
    return _play_match(initial, trained, seed, 0, "vs_initial")


def evaluate(initial, trained, seed, pairs):
    """Play both seats on every opening. Draws count in the win rate denominator."""
    if type(pairs) is not int or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    report = dict(seed=seed, pairs=pairs)
    games = 2 * pairs
    for key in ("vs_initial", "vs_random", "vs_scripted"):
        wins = draws = ticks = waits = other_waits = 0
        stalls = dict(full_elixir_waits=0, full_elixir_opportunities=0,
                      near_full_waits=0, near_full_opportunities=0, max_playable_wait_streak=0)
        margin = 0.0
        for opening in range(seed, seed + pairs):
            # Keep the shuffled decks fixed and exchange policies, swapping hands once.
            for side in (0, 1):
                match = _play_match(initial, trained, opening, side, key, stalls)
                wins += match["winner"] == side
                draws += match["winner"] == -1
                margin += match["hp"][side] - match["hp"][1 - side]
                ticks += match["ticks"]
                waits += sum(a[side] == 0 for a in match["actions"])
                other_waits += sum(a[1 - side] == 0 for a in match["actions"])
        report[key] = dict(games=games, wins=wins, draws=draws, losses=games-wins-draws,
                           win_rate=wins/games, mean_hp_diff=margin/games, ticks=ticks,
                           wait_rate=waits/ticks, opponent_wait_rate=other_waits/ticks, **stalls)
    return report
