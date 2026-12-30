# Hog 2.6 self-play simulator

[Milestone 4](https://github.com/zw05/CR-Vision/milestone/4) adds an offline match engine, a trainer that learns by playing both sides, repeatable opponent benchmarks and a [portable Kaggle notebook generator](../simulator/selfplay_notebook.py). The existing [real-replay pilot](pretraining-sources.md#il_replay_1115--pilot-on-hold) remains on hold.

The policy learned from generated matches in a two-lane Python simulator. Both players use the [Hog 2.6 deck and costs](../data_pipeline/decks.py). No videos, imported replays, imitation weights, live game connection or API keys are involved. The dashboard still uses its own [scripted opponent](../simulator/README.md).

## Kaggle version 1

The private CPU run completed with internet, GPU and TPU disabled and no attached inputs. It used NumPy 2.1.3 and PyTorch 2.11.0+cpu. Training covered **512 matches**, 64,836 decisions across both seats and 96 optimizer updates. Of those decisions, 45,647 were waits. Side 0 won 232 matches, side 1 won 248 and 32 ended in draws.

Training used seeds 26–537. For each opponent, both the initial and saved policies played seeds 538–587 twice, switching seats on the same shuffled decks. That gives 100 matches per row per policy, 600 evaluation matches in total. Draws count in the denominator. HP margin is mean remaining health minus the opponent's.

| Opponent | Initial win rate | Trained wins / draws / losses | Trained win rate | Mean HP margin before → after | Trained wait rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen starting policy | 47% | 55 / 0 / 45 | 55% | 0.00 → +15.21 | 88.0% |
| Uniform random legal action | 20% | 73 / 0 / 27 | 73% | −12.56 → +28.76 | 85.5% |
| Scripted defense and Hog cycle | 0% | 73 / 4 / 23 | 73% | −58.65 → +7.01 | 77.6% |

The initial policy playing itself recorded 47 wins, 47 losses and six draws. The paired openings cancel any seat advantage. The scripted opponent defends the lane with the most uncovered pressure, then looks to play Hog Rider into the weaker lane or cycle a cheap card.

**Failure case.** The saved replay is the first held-out match against the starting policy. The trained player used Hog Rider, Skeletons, The Log and Fireball, then stopped playing after tick 13. It waited on 68 of 72 ticks, including 40 at full elixir. Replaying the saved actions in the local simulator reproduced the 35–62 loss. This is one example. The aggregate wait rates include forced waits when no card is affordable.

These numbers describe one training seed and 50 pairs of openings per opponent. The 73% result cannot establish the 70–80% goal against a person. Before scaling up, measure waits at full elixir and longest inactive streaks across several training seeds and fresh evaluation openings.

## Reproduce the pilot

From the repository root, build the code-only notebook with Python 3.10+.

```powershell
python -B -m simulator.selfplay_notebook
```

Upload `local_data/CR-Vision-Hog-Self-Play.ipynb` to a private Kaggle notebook. Leave inputs empty, turn Internet off, use CPU and run all cells. The settings cell controls the training seed, match count, evaluation pairs and output folder. Each run starts from scratch. Preserve the previous version before changing settings. The generator embeds only the deck and project source code. The model and reports stay in Kaggle's `/kaggle/working/selfplay/`.

| File | Contents |
| --- | --- |
| `policy.npz` | Actor and critic weights in `hog-selfplay.v1` format. The loader disallows pickle and checks shapes, dtypes and finite weights. No optimizer state. |
| `metrics.json` | Training counts, losses, deck, versions, seeds, and all before/after evaluations. |
| `replay.json` | Opening seed, joint actions, final health, tick count and winner. Seat 0 uses the reloaded policy. |

For optional local testing, install NumPy and PyTorch in the existing virtual environment. The offline tests use temporary folders. Running `python -B -m simulator.pilot` separately will write a full run to `local_data/selfplay/`. Exact results can vary across PyTorch versions.

```powershell
.\.venv\Scripts\python.exe -m pip install numpy torch
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -v
```

## Verification

The 17 new tests run under `check.py` when NumPy and PyTorch are installed.

| Test suite | What it verifies |
| --- | --- |
| [Arena](../tests/evaluation/test_arena.py) | Hidden information, mirrored openings, legal moves, rotation, resource limits, damage and match endings |
| [Learning](../tests/evaluation/test_learning.py) | Reproducible updates, legal actions, lane symmetry, checkpoint reload and rejection of invalid weights |
| [Matches](../tests/evaluation/test_matches.py) | Paired scoring, draws, deterministic replays and scripted decisions |
| [Notebook](../tests/evaluation/test_selfplay_notebook.py) | Execution of the generated code with eight training games, separate evaluation seeds and replay of the saved result |

To inspect a saved match in the Kaggle notebook, run this cell after training. It uses only the recorded opening seed and joint actions.

```python
match = json.loads((Path(OUTPUT) / "replay.json").read_text())
arena = Arena(match["seed"])
idle_at_cap = 0
for a0, a1 in match["actions"]:
    idle_at_cap += int(a0 == 0 and arena.elixir[0] == 10)
    arena.step(a0, a1)
assert arena.done and arena.tick == match["ticks"]
assert arena.hp == match["hp"] and arena.winner == match["winner"]
print("Final HP", arena.hp, "Trained player waits at full elixir", idle_at_cap)
```

## Rules and learning

- [Arena](../simulator/arena.py) shuffles each side's deck independently. Each player sees four cards, their next draw, their own elixir, time, both health totals and public lane pressure and defense. Opponent cards and elixir stay hidden. Action 0 waits. Action `1 + 2 * slot + lane` plays a zero-based slot in lane 0 or 1. Both actions are checked before either takes effect.
- Each side starts with 100 shared HP and five elixir. Regeneration adds 0.5 per tick for 48 ticks, then one per tick up to ten. Played cards go to the back of the queue. Pressure arrives one tick later. Lane defense absorbs pressure, caps at 24 and loses five unused points each tick. Direct damage bypasses defense. The match ends at zero HP or after 72 ticks. Higher remaining health wins. Equal health draws. Pending pressure at timeout expires.
- The effects are synthetic. The arena omits tile placement, troop movement, targeting, individual towers and evolutions. One tick represents a decision opportunity with no fixed conversion to real seconds.
- [Training](../simulator/learning.py) uses clipped PPO with one shared policy, sampled legal actions and batches of 16 games. Rewards are the difference in damage dealt and taken divided by 100, plus a terminal win bonus of one or loss penalty of one. The opposite seat receives the negative reward. Each batch gets three updates with discount 0.92, learning rate 0.005 and clipping range 0.8–1.2.
- [The pilot](../simulator/pilot.py) checks that the actor changed and the saved weights reload exactly. [Evaluation](../simulator/evaluate.py) uses the highest-scoring legal action for each model. The random baseline can wait. Only evaluation uses the frozen and scripted opponents.
