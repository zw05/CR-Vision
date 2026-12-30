"""Abstract two-lane research environment. All combat values are synthetic."""
import random

import numpy as np

from data_pipeline.decks import HOG

MAX_TICKS = 72
OBS_SIZE = 52
_COSTS = tuple(HOG.values())
# Each play sends next-tick pressure, adds lane guard and/or deals instant damage.
_EFFECTS = {
    "Hog Rider": (24, 0, 0),
    "Fireball": (0, 6, 8),
    "Musketeer": (11, 11, 0),
    "Cannon": (0, 22, 0),
    "Ice Spirit": (0, 6, 0),
    "Skeletons": (4, 2, 0),
    "Ice Golem": (3, 10, 0),
    "The Log": (0, 9, 3),
}
_PLAYS = tuple(_EFFECTS[name] for name in HOG)


class Arena:
    """Choose both sides' actions before stepping. 0 waits, 1 + 2*slot + lane plays."""

    def __init__(self, seed, swap=False):
        rng = random.Random(int(seed))
        decks = [rng.sample(range(8), 8) for _ in range(2)]
        if swap:
            decks.reverse()
        self.hands = [d[:4] for d in decks]
        self.queue = [d[4:] for d in decks]
        self.elixir = [5.0, 5.0]
        self.hp = [100, 100]
        self.incoming = [[0, 0], [0, 0]]
        self.guard = [[0, 0], [0, 0]]
        self.tick = 0
        self.winner = None

    @property
    def done(self):
        return self.winner is not None

    def legal(self, side):
        if self.done:
            return np.zeros(9, dtype=bool)
        mask = [True]
        for card in self.hands[side]:
            ready = _COSTS[card] <= self.elixir[side]
            mask.extend((ready, ready))
        return np.asarray(mask, dtype=bool)

    def observe(self, side):
        """Own hand and next card, meter, time, health, then public lanes."""
        foe = 1 - side
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
        for slot, card in enumerate(self.hands[side]):
            obs[slot * 8 + card] = 1
        obs[32 + self.queue[side][0]] = 1
        obs[40:44] = self.elixir[side]/10, self.tick/MAX_TICKS, self.hp[side]/100, self.hp[foe]/100
        obs[44:] = self.incoming[side] + self.incoming[foe] + self.guard[side] + self.guard[foe]
        obs[44:] /= 24
        return obs

    def step(self, a0, a1):
        """Return side 0's reward. Side 1 receives its negative."""
        if self.done:
            raise ValueError("match already finished")
        # Validate both choices against the same state before spending anything.
        moves = []
        for side, action in enumerate((a0, a1)):
            if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not 0 <= action <= 8:
                raise ValueError("expected an integer action from 0 through 8")
            if action:
                slot, lane = divmod(int(action) - 1, 2)
                card = self.hands[side][slot]
                if _COSTS[card] > self.elixir[side]:
                    raise ValueError("unaffordable action")
                moves.append((side, slot, lane, card))

        damage = [0, 0]
        pending = [[0, 0], [0, 0]]
        for side, slot, lane, card in moves:
            self.elixir[side] -= _COSTS[card]
            self.hands[side][slot] = self.queue[side].pop(0)
            self.queue[side].append(card)
            pressure, block, direct = _PLAYS[card]
            pending[1-side][lane] = pressure
            self.guard[side][lane] = min(24, self.guard[side][lane] + block)
            damage[1-side] += direct

        for side in (0, 1):
            for lane in (0, 1):
                excess = self.incoming[side][lane] - self.guard[side][lane]
                damage[side] += max(0, excess)
                self.guard[side][lane] = max(0, -excess - 5)
            damage[side] = min(damage[side], self.hp[side])
            self.hp[side] -= damage[side]
            self.elixir[side] = min(10.0, self.elixir[side] + (0.5 if self.tick < 48 else 1.0))
        self.incoming = pending
        self.tick += 1
        reward = (damage[1] - damage[0]) / 100
        if self.tick == MAX_TICKS or 0 in self.hp:
            left, right = self.hp
            self.winner = -1 if left == right else int(left < right)
            reward += (left > right) - (left < right)
        return reward
