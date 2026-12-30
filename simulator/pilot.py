"""Train on generated matches and evaluate the reloaded CPU policy."""
import json
from pathlib import Path

import numpy as np
import torch

from data_pipeline.decks import HOG
from simulator.arena import Arena, MAX_TICKS
from simulator.evaluate import evaluate, replay
from simulator.learning import load_policy, save_policy, train


def run_pilot(folder, seed=26, games=512, pairs=50, *, avoid_full_wait=True, eval_seed=None,
              replay_seed=None, strategic=True):
    if type(pairs) is not int or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    held_out = seed + games if eval_seed is None else eval_seed
    if held_out < seed + games and seed < held_out + pairs:
        raise ValueError("Evaluation openings overlap training")
    initial, trained, stats = train(seed, games, avoid_full_wait, strategic)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "policy.npz"
    save_policy(trained, checkpoint)
    restored = load_policy(checkpoint)
    if restored.avoid_full_wait != avoid_full_wait or restored.strategic != strategic:
        raise RuntimeError("Checkpoint changed policy settings")
    if any(not torch.equal(a, b) for a, b in zip(trained.parameters(), restored.parameters())):
        raise RuntimeError("Checkpoint changed policy weights")
    if all(torch.equal(a, b) for a, b in zip(initial.actor.parameters(), restored.actor.parameters())):
        raise RuntimeError("Training did not update the actor")

    report = dict(schema="hog-selfplay-run.v3", source="synthetic", seed=seed, deck=HOG,
                  max_ticks=MAX_TICKS, torch=torch.__version__, numpy=np.__version__,
                  training=stats, after=evaluate(initial, restored, held_out, pairs))
    if eval_seed is None:
        report["before"] = evaluate(initial, initial, held_out, pairs)
    example = replay(initial, restored, held_out if replay_seed is None else replay_seed)
    arena = Arena(example["seed"])
    full_waits = 0
    for move, reply in example["actions"]:
        full_waits += int(move == 0 and arena.elixir[0] == 10)
        arena.step(move, reply)
    if not arena.done or arena.hp != example["hp"] or arena.winner != example["winner"]:
        raise RuntimeError("Replay mismatch")
    report["example"] = dict(seed=example["seed"], hp=arena.hp, full_elixir_waits=full_waits)
    if avoid_full_wait and (full_waits or stats["full_elixir_waits"] or any(
            row["full_elixir_waits"] for key, row in report["after"].items() if key.startswith("vs_"))):
        raise RuntimeError("Policy waited at full elixir")
    for name, obj in (("replay", example), ("metrics", report)):
        (folder / f"{name}.json").write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf8")
    return report


def compare_seeds(folder, seeds, games, pairs, eval_seed):
    """Compare two training rules with matched initialization, deals and opponents."""
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct nonnegative integer training seeds")
    if type(games) is not int or games < 1 or type(eval_seed) is not int or eval_seed < max(seeds) + games:
        raise ValueError("Use positive games and evaluation seeds after all training ranges")
    root = Path(folder)
    summary = dict(seeds=list(seeds), games=games, pairs=pairs, eval_seed=eval_seed, runs=[])
    for seed in seeds:
        for arm in ("v2", "strategic"):
            print("Training", seed, arm, flush=True)
            # Repeat the original failure separately from the fresh scorecard.
            report = run_pilot(root / str(seed) / arm, seed, games, pairs, strategic=arm == "strategic",
                               eval_seed=eval_seed, replay_seed=538)
            training = report["training"]
            summary["runs"].append(dict(seed=seed, arm=arm, example=report["example"],
                                        training={k: v for k, v in training.items() if k != "losses"},
                                        evaluation=report["after"]))
    (root / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    return summary


if __name__ == "__main__":
    result = run_pilot("local_data/selfplay")
    print(json.dumps(result["after"], indent=2))
