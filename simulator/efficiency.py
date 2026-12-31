"""Optional elixir-efficiency bias for the strategic policy."""
import torch

from simulator.arena import MAX_TICKS, _COSTS, _PLAYS


_COST_BLOCK = torch.tensor([(cost, play[1]) for cost, play in zip(_COSTS, _PLAYS)], dtype=torch.float32)


def efficiency_adjustment(obs, hand, board):
    """Return a soft adjustment for each slot and lane before legal masking."""
    cost, block = (hand @ _COST_BLOCK).unsqueeze(2).unbind(-1)
    need = (board[:, None, :, 0] - board[:, None, :, 2]).relu() * 24
    saved = torch.minimum(need, block)
    refill = 0.5 + 0.5 * (obs[:, 41, None, None] >= 48 / MAX_TICKS)
    available = obs[:, 40, None, None] * 10 + refill
    # Charge for spending, credit only the defense that actually absorbs a hit.
    trade = 0.08 * saved / cost - 0.24 * cost
    # Cheap rotation is useful with a reserve. Don't empty it on a minor block.
    spare = available - cost - 2
    cycle = 0.4 * (cost == 1) * spare.clamp(0, 1)
    minor = (saved > 0) & (need < obs[:, 42, None, None] * 100)
    exposure = (-spare).relu() * minor * (1 - saved / 8).relu()
    # Let the existing urgency and finishing logic prevail at timeout.
    future = obs[:, 41, None, None] < (MAX_TICKS - 1) / MAX_TICKS
    return ((trade + cycle - exposure) * future).flatten(1)
