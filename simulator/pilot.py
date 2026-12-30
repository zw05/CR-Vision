"""Train on generated matches and evaluate the reloaded CPU policy."""
import json
from pathlib import Path

import numpy as np
import torch

from data_pipeline.decks import HOG
from simulator.arena import MAX_TICKS
from simulator.evaluate import evaluate, replay
from simulator.learning import load_policy, save_policy, train


def run_pilot(folder, seed=26, games=512, pairs=50):
    if type(pairs) is not int or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    initial, trained, stats = train(seed, games)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "policy.npz"
    save_policy(trained, checkpoint)
    restored = load_policy(checkpoint)
    if any(not torch.equal(a, b) for a, b in zip(trained.parameters(), restored.parameters())):
        raise RuntimeError("Checkpoint changed policy weights")
    if all(torch.equal(a, b) for a, b in zip(initial.actor.parameters(), restored.actor.parameters())):
        raise RuntimeError("Training did not update the actor")

    # Pair both evaluations on identical openings outside the training range.
    held_out = seed + games
    report = dict(schema="hog-selfplay-run.v1", source="synthetic", seed=seed, deck=HOG,
                  max_ticks=MAX_TICKS, torch=torch.__version__, numpy=np.__version__,
                  training=stats, before=evaluate(initial, initial, held_out, pairs),
                  after=evaluate(initial, restored, held_out, pairs))
    example = replay(initial, restored, held_out)
    for name, obj in (("replay", example), ("metrics", report)):
        (folder / f"{name}.json").write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    result = run_pilot("local_data/selfplay")
    print(json.dumps(result["after"], indent=2))
