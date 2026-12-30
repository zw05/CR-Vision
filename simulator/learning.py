"""CPU self-play on the synthetic two-lane arena, using both seats in every rollout."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from simulator.arena import Arena, OBS_SIZE, MAX_TICKS


class LanePolicy(nn.Module):
    def __init__(self):
        super().__init__()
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
        # The reference logit of zero is wait, always legal.
        scores = torch.cat((scores.new_zeros(len(scores), 1), scores), dim=1)
        return scores.masked_fill(~mask, -torch.inf), self.critic(context).squeeze(1)


@torch.no_grad()
def pick(model, obs, mask):
    x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, OBS_SIZE)
    legal = torch.as_tensor(mask, dtype=torch.bool).reshape(1, 9)
    if not legal[0, 0] or not torch.isfinite(x).all():
        raise ValueError("Expected finite input and legal wait")
    return int(model(x, legal)[0].argmax())


@torch.no_grad()
def _selfplay(model, seeds, stats):
    arenas = [Arena(i) for i in seeds]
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
        x = torch.from_numpy(states[t, live].reshape(-1, OBS_SIZE))
        legal = torch.from_numpy(masks[t, live].reshape(-1, 9))
        logits, _ = model(x, legal)
        actions[t, live] = torch.multinomial(logits.softmax(1), 1).reshape(-1, 2).numpy()
        for i in live:
            reward = arenas[i].step(*actions[t, i].tolist())
            rewards[t, i] = (reward, -reward)
    for env in arenas:
        if not env.done:
            raise RuntimeError("Arena exceeded tick limit")
        stats["draws" if env.winner == -1 else f"wins_{env.winner}"] += 1

    # Padded steps after an early finish have zero reward and no legal actions.
    for t in reversed(range(MAX_TICKS - 1)):
        rewards[t] += stats["gamma"] * rewards[t+1]
    valid = masks[..., 0]
    return tuple(torch.from_numpy(arr[valid]) for arr in (states, masks, actions, rewards))


def train(seed, games):
    """Clipped PPO, one synchronous policy for both seats; seeds [seed, seed+games)."""
    if type(games) is not int or games < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected positive game count and nonnegative seed")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = LanePolicy()
    initial = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    stats = dict(games=games, gamma=0.92, wins_0=0, wins_1=0, draws=0, losses=[])
    counts = np.zeros(9, np.int64)
    for start in range(seed, seed + games, 16):
        seeds = range(start, min(start + 16, seed + games))
        x, masks, actions, returns = _selfplay(model, seeds, stats)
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
    np.savez_compressed(path, schema="hog-selfplay.v1",
                        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load_policy(path):
    model = LanePolicy()
    with np.load(path, allow_pickle=False) as data:
        if data["schema"].item() != "hog-selfplay.v1":
            raise ValueError("Unknown self-play checkpoint")
        state = {}
        for key, parameter in model.state_dict().items():
            arr = data[key]
            if arr.shape != tuple(parameter.shape) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f"Invalid weights for {key}")
            state[key] = torch.from_numpy(arr)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)
