"""CPU self-play on the synthetic two-lane arena, using both seats in every rollout."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from simulator.arena import Arena, OBS_SIZE, MAX_TICKS, _COSTS, _PLAYS
from simulator.efficiency import efficiency_adjustment


def _full_with_play(obs, mask):
    return (obs[:, 40] >= 1.0) & mask[:, 1:].any(dim=1)


_CARD_VALUES = torch.tensor([(_COSTS[i], *play) for i, play in enumerate(_PLAYS)], dtype=torch.float32)


def _tactics(obs, hand, board):
    """Score visible tradeoffs in each lane, leaving PPO room to adjust the ranking."""
    cost, pressure, block, direct = (hand @ _CARD_VALUES).unsqueeze(2).unbind(-1)
    incoming, outgoing, guard, enemy_guard = (board[:, None] * 24).unbind(-1)
    stopped = torch.minimum(block, (incoming - guard).relu())
    # Outgoing pressure consumes existing guard before this play arrives.
    attack = (pressure - (enemy_guard - outgoing - 5).relu()).relu()
    attack = attack * (obs[:, 41, None, None] < (MAX_TICKS - 1) / MAX_TICKS)
    elixir = obs[:, 40, None, None] * 10
    refill = 0.5 + 0.5 * (obs[:, 41, None, None] >= 48 / MAX_TICKS)
    # Preserve a two-elixir response when unthreatened, release it for a timely block.
    shortage = (2 - (elixir + refill - cost)).relu() * (stopped == 0)
    urgency = (elixir + refill - 8).relu()
    finish = (direct >= obs[:, 43, None, None] * 100) & (direct > 0)
    score = (0.16 * attack + 0.30 * stopped + 0.22 * direct - 0.38 * cost
             - 1.4 * shortage + 1.7 * urgency + 8 * finish)
    return score.flatten(1)


class LanePolicy(nn.Module):
    def __init__(self, avoid_full_wait=True, strategic=False, efficient=False):
        super().__init__()
        if any(type(v) is not bool for v in (avoid_full_wait, strategic, efficient)):
            raise ValueError("Policy settings must be boolean")
        if efficient and not strategic:
            raise ValueError("Efficiency scoring requires a strategic policy")
        self.avoid_full_wait = avoid_full_wait
        self.strategic = strategic
        self.efficient = efficient
        self.actor = nn.Sequential(nn.Linear(36, 32), nn.Tanh(), nn.Linear(32, 1))
        self.critic = nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, obs, mask):
        # Share scores across slots and lanes. A shuffle or lane swap only
        # permutes the corresponding actions. Both heads see public state.
        hand = obs[:, :32].reshape(-1, 4, 8)
        board = obs[:, 44:].reshape(-1, 4, 2).transpose(1, 2)
        context = torch.cat((hand.sum(1), obs[:, 32:44], board.sum(1)), dim=1)
        features = torch.cat((context[:, None, None, :].expand(-1, 4, 2, -1),
                              hand[:, :, None, :].expand(-1, -1, 2, -1),
                              board[:, None, :, :].expand(-1, 4, -1, -1)), dim=-1)
        scores = self.actor(features).reshape(-1, 8)
        if self.strategic:
            scores = _tactics(obs, hand, board) + 2 * torch.tanh(scores / 2)
        if self.efficient:
            scores = scores + efficiency_adjustment(obs, hand, board)
        # Apply the same wait constraint to sampling, PPO ratios and greedy play.
        wait = scores.new_zeros(len(scores))
        if self.avoid_full_wait:
            wait.masked_fill_(_full_with_play(obs, mask), -torch.inf)
        scores = torch.cat((wait[:, None], scores), dim=1)
        return scores.masked_fill(~mask, -torch.inf), self.critic(context).squeeze(1)


@torch.no_grad()
def pick(model, obs, mask):
    x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, OBS_SIZE)
    legal = torch.as_tensor(mask, dtype=torch.bool).reshape(1, 9)
    if not legal[0, 0] or not torch.isfinite(x).all():
        raise ValueError("Expected finite input and legal wait")
    return int(model(x, legal)[0].argmax())


def _rival(obs, legal, style):
    """Two training opponents. Both see only their own perspective."""
    hand = obs[:32].reshape(4, 8).argmax(1)
    threat = (obs[44:46] - obs[48:50]) * 24
    best, move = 0, 0
    for action in range(1, 9):
        if not legal[action]:
            continue
        slot, lane = divmod(action - 1, 2)
        card = hand[slot]
        pressure, block, direct = _PLAYS[card]
        attack = max(0, pressure - obs[50 + lane] * 24) + direct
        if style == "rush":
            score = 1 + attack / _COSTS[card]
        else:
            saved = min(block, max(0, threat[lane]))
            score = 3 * saved + attack - _COSTS[card]
            if not saved and obs[40] * 10 - _COSTS[card] < 3:
                continue
        if score > best:
            best, move = score, action
    return move


_HP_WEIGHT = 0.2


def _public_progress(arena):
    """Seat zero's public potential while live, actual payoff once finished."""
    left, right = arena.hp
    if arena.done:
        # Pending attacks expire at timeout or lethal. Never pay for unused pressure.
        return (left > right) - (left < right) + _HP_WEIGHT * (left - right) / 100

    def projected_hp(side):
        lanes = zip(arena.incoming[side], arena.guard[side])
        return max(0, arena.hp[side] - sum(max(0, hit - block) for hit, block in lanes))

    return (projected_hp(0) - projected_hp(1)) / 100


@torch.no_grad()
def _selfplay(model, seeds, stats, frozen=None):
    arenas = [Arena(i) for i in seeds]
    progress = [_public_progress(env) for env in arenas] if stats.get("revised_reward") else None
    learners = np.ones((len(arenas), 2), dtype=bool)
    rivals = {}
    pool = sorted(frozen) if frozen else []
    for i in range(len(arenas)):
        # Every fourth game uses a checkpoint. The rest keep the original 2:1:1 mix.
        if pool and i % 4 == 3:
            cycle, index = divmod(stats["opponents"]["frozen"], len(pool))
            key = pool[index]
            seat = (cycle + index) % 2
            learners[i, seat] = False
            rivals[i] = seat, frozen[key]
            stats["opponents"]["frozen"] += 1
            stats["frozen_seats"][str(key)][seat] += 1
            continue
        slot = i - i // 4 if pool else i
        style = "self"
        if model.strategic and slot % 4 >= 2:
            style = "rush" if slot % 4 == 2 else "counter"
            seat = (stats["opponents"][style] if pool else slot // 4) % 2
            learners[i, seat] = False
            rivals[i] = (seat, style)
        stats["opponents"][style] += 1
    shape = (MAX_TICKS, len(arenas), 2)
    states = np.zeros((*shape, OBS_SIZE), np.float32)
    masks = np.zeros((*shape, 9), bool)
    actions = np.zeros(shape, np.int64)
    rewards = np.zeros(shape, np.float32)
    for t in range(MAX_TICKS):
        live = [i for i, env in enumerate(arenas) if not env.done]
        if not live:
            break
        for i in live:
            for seat in range(2):
                states[t, i, seat] = arenas[i].observe(seat)
                masks[t, i, seat] = arenas[i].legal(seat)
        ids, seats = np.nonzero(learners & masks[t, :, :, 0])
        x = torch.from_numpy(states[t, ids, seats])
        legal = torch.from_numpy(masks[t, ids, seats])
        logits, _ = model(x, legal)
        actions[t, ids, seats] = torch.multinomial(logits.softmax(1), 1).flatten().numpy()
        for i in live:
            if i in rivals:
                seat, opponent = rivals[i]
                obs, mask = states[t, i, seat], masks[t, i, seat]
                actions[t, i, seat] = (_rival(obs, mask, opponent) if isinstance(opponent, str)
                                       else pick(opponent, obs, mask))
            reward = arenas[i].step(*actions[t, i].tolist())
            if progress is not None:
                # With gamma=1 these differences telescope. The live potential only
                # shifts the Monte Carlo baseline. Discount and terminal payoff set the objective.
                current = _public_progress(arenas[i])
                reward = current - progress[i]
                progress[i] = current
            rewards[t, i] = (reward, -reward)
    for env in arenas:
        if not env.done:
            raise RuntimeError("Arena exceeded tick limit")
        stats["draws" if env.winner == -1 else f"wins_{env.winner}"] += 1

    # Padded steps after an early finish have zero reward and no legal actions.
    for t in reversed(range(MAX_TICKS - 1)):
        rewards[t] += stats["gamma"] * rewards[t+1]
    # PPO ratios are valid only for actions sampled by this policy.
    valid = masks[..., 0] & learners
    return tuple(torch.from_numpy(arr[valid]) for arr in (states, masks, actions, rewards))


def train(seed, games, avoid_full_wait=True, strategic=False, *, frozen=None, efficient=False,
          revised_reward=False):
    """Clipped PPO on learner actions only. Optional frozen maps training seeds to rival models."""
    if type(games) is not int or games < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected positive game count and nonnegative seed")
    if type(revised_reward) is not bool:
        raise ValueError("revised_reward must be boolean")
    if frozen is not None and (not strategic or not isinstance(frozen, dict) or not frozen or any(
            type(k) is not int or k < 0 or not isinstance(v, LanePolicy) for k, v in frozen.items())):
        raise ValueError("Frozen training requires strategic=True and a nonempty seed-to-policy mapping")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = LanePolicy(avoid_full_wait, strategic, efficient)
    initial = deepcopy(model).eval().requires_grad_(False)
    # Keep the frozen opponent identical between paired training runs.
    initial.avoid_full_wait = False
    initial.strategic = False
    initial.efficient = False
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    stats = dict(games=games, gamma=0.92, wins_0=0, wins_1=0, draws=0, losses=[],
                 avoid_full_wait=avoid_full_wait, full_elixir_opportunities=0, full_elixir_waits=0,
                 strategic=strategic, opponents=dict(self=0, rush=0, counter=0))
    if revised_reward:
        stats.update(gamma=1.0, revised_reward=True, reward_config=dict(
            terminal="win_sign + hp_weight * hp_difference / 100", hp_weight=_HP_WEIGHT,
            potential="projected_hp_difference_after_uncovered_pressure / 100"))
    if efficient:
        stats["efficient"] = True
    if frozen:
        stats["opponents"]["frozen"] = 0
        stats["frozen_seats"] = {str(k): [0, 0] for k in frozen}
    counts = np.zeros(9, np.int64)
    for start in range(seed, seed + games, 16):
        seeds = range(start, min(start + 16, seed + games))
        x, masks, actions, returns = _selfplay(model, seeds, stats, frozen)
        full = _full_with_play(x, masks)
        stats["full_elixir_opportunities"] += int(full.sum())
        stats["full_elixir_waits"] += int((full & (actions == 0)).sum())
        counts += np.bincount(actions.numpy(), minlength=9)
        with torch.no_grad():
            old, baseline = model(x, masks)
            log_old = old.log_softmax(1).gather(1, actions[:, None]).squeeze(1)
            adv = returns - baseline
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        for _ in range(3):
            logits, values = model(x, masks)
            dist = torch.distributions.Categorical(logits=logits)
            ratio = (dist.log_prob(actions) - log_old).exp()
            policy_loss = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            value_loss = (values - returns).square().mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + 0.5 * value_loss - 0.005 * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            stats["losses"].append(dict(policy=policy_loss.item(), value=value_loss.item(),
                                        entropy=entropy.item(), total=loss.item()))
    stats.update(decisions=int(counts.sum()), waits=int(counts[0]),
                 action_counts=counts.tolist(), updates=len(stats["losses"]))
    return initial, model.eval().requires_grad_(False), stats


def save_policy(model, path):
    flags = dict(schema="hog-selfplay.v3", avoid_full_wait=model.avoid_full_wait, strategic=model.strategic)
    if model.efficient:
        flags.update(schema="hog-selfplay.v4", efficient=True)
    np.savez_compressed(path, **flags,
                        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load_policy(path):
    with np.load(path, allow_pickle=False) as data:
        schema = data["schema"].item()
        if schema == "hog-selfplay.v1":
            model = LanePolicy(avoid_full_wait=False)
        elif schema in ("hog-selfplay.v2", "hog-selfplay.v3", "hog-selfplay.v4"):
            def flag(name):
                value = data.get(name)
                if value is None or value.shape != () or value.dtype != np.bool_:
                    raise ValueError(f"Invalid {name} setting")
                return value.item()
            model = LanePolicy(flag("avoid_full_wait"), schema != "hog-selfplay.v2" and flag("strategic"),
                               schema == "hog-selfplay.v4" and flag("efficient"))
        else:
            raise ValueError("Unknown self-play checkpoint")
        state = {}
        for key, parameter in model.state_dict().items():
            arr = data[key]
            if arr.shape != tuple(parameter.shape) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f"Invalid weights for {key}")
            state[key] = torch.from_numpy(arr)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)
