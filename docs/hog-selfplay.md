# Hog 2.6 self-play simulator

[Milestone 4](https://github.com/zw05/CR-Vision/milestone/4) adds an offline match engine, a trainer that learns by playing both sides, repeatable opponent benchmarks and a [portable Kaggle notebook generator](../simulator/selfplay_notebook.py). The existing [real-replay pilot](pretraining-sources.md#il_replay_1115--pilot-on-hold) remains on hold.

The policy learned from generated matches in a two-lane Python simulator. Both players use the [Hog 2.6 deck and costs](../data_pipeline/decks.py). No videos, imported replays, imitation weights, live game connection or API keys are involved. The dashboard still uses its own [scripted opponent](../simulator/README.md).

## Kaggle version 2 · full-elixir comparison

The policy now removes wait from its choices at 10 elixir whenever a card is playable. The same rule applies when sampling training moves, calculating PPO probabilities and choosing the highest-scoring move during evaluation. The simulator still accepts a wait, so the control policy and opponents can play by their original rules. Below 10, waiting remains available. The rule guarantees zero waits at the cap. Timing below the cap still depends on the learned policy.

Each seed (26, 1026 and 2026) starts two policies from identical weights with the same 512 training deals. The control uses the original behavior. The fixed policy uses the rule in training and evaluation. Training ranges are 26–537, 1026–1537 and 2026–2537. All six policies face the same 50 new openings, 10000–10049, from both seats against three opponents. The frozen initial opponent varies by training seed and always uses the original behavior. This yields 3,072 training games and 1,800 scored games. Opening 538 is an additional diagnostic replay against the initial opponent, excluded from scores.

The evaluation counts full and near-full decisions before spending, only when at least one play is legal. Near full means 9 or 9.5 elixir. Each streak counts consecutive waits with a legal play, resetting after any play, forced wait or match end.

### Results

The private CPU notebook completed all six runs with internet disabled. Across 3,072 training games the policies made **389,554 decisions** and received **576 PPO updates** (96 each). The saved checkpoints were reloaded for scoring. Each table cell below gives **control wins → fixed wins** out of 100 games per seed per opponent. Draws stay in the denominator.

| Training seed | Frozen initial | Uniform random | Scripted |
| --- | ---: | ---: | ---: |
| 26 | 61 → 100 | 77 → 100 | 75 → 62 |
| 1026 | 50 → 100 | 1 → 100 | 0 → 61 |
| 2026 | 92 → 100 | 53 → 100 | 25 → 54 |
| Pooled rate | 67.7% → 100% | 43.7% → 100% | 33.3% → 59.0% |

The fixed policy recorded 177 wins, 19 draws and 104 losses against the scripted opponent. Its win rates ranged from 54% to 62%. Seed 26 lost 13 percentage points even though the other two seeds improved. The simpler opponents no longer separate these policies. None of these scores measures performance against a person.

| Behavior across all opponents | Control | Fixed |
| --- | ---: | ---: |
| Full-elixir waits / playable full decisions | 24,888 / 25,688 (96.9%) | 0 / 3,148 (0%) |
| Near-full waits / playable near-full decisions | 2,126 / 2,354 (90.3%) | 4,264 / 5,235 (81.5%) |
| Near-full waits as a share of all evaluation ticks | 3.6% | 7.9% |
| Longest consecutive waits with a play available | 72 ticks | 18 ticks |
| All waits, including forced waits | 88.6% | 76.3% |

During stochastic training, the control waited 38 times in 74 full-elixir decisions across both seats. The fixed policy waited zero times in 21. Greedy evaluation exposed much more stalling than sampled training. On opening 538 with training seed 26, the control reproduced the original 35–62 loss with 40 full-elixir waits. The fixed policy won 65–0 with zero full-elixir waits. Both replays were checked against the simulator.

**Remaining limitation.** The fix eliminates waits at 10. Near-full waits became more common per match even though the chance of waiting when near full fell. Review the longest streaks and seed 26's scripted losses before changing when to spend below 10.

### Changes for existing users

- [Training and inference](../simulator/learning.py) default to `avoid_full_wait=True`. Set it to `False` in `train` or `LanePolicy` for the original behavior. The frozen starting opponent always uses the original behavior. Loading a version 1 checkpoint preserves that behavior too.
- [The comparison runner](../simulator/pilot.py) rejects duplicate training seeds and evaluation ranges that start before all training ranges end. It verifies checkpoint weights and the wait rule, replays the diagnostic match and stops if a fixed policy waits at full elixir. The single-run command still reports both `before` and `after`. Comparisons use each seed's separately trained control and fixed `after` results.
- [Evaluation](../simulator/evaluate.py) counts only the evaluated player's decisions. To pool rates across seeds, divide summed waits by summed opportunities. For the overall wait rate, weight each rate by its tick count. For the longest playable wait, use the maximum streak across matches.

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

These numbers describe one training seed and 50 pairs of openings per opponent. The 73% result cannot establish the 70–80% goal against a person. Version 2 uses fresh openings, so compare its fixed policies with their matched controls.

## Reproduce the pilot

From the repository root, build the code-only notebook with Python 3.10+.

```powershell
python -B -m simulator.selfplay_notebook
```

Upload `local_data/CR-Vision-Hog-Self-Play.ipynb` to a private Kaggle notebook. Leave inputs empty, turn Internet off, use CPU and run all cells. The settings cell controls training seeds, match count, evaluation pairs, first evaluation seed and output folder. Use distinct seeds and start evaluation after all training ranges. Each run starts from scratch. The generator embeds only the deck and project source code.

Kaggle writes `comparison.json` under `/kaggle/working/selfplay/`. Each entry in `runs` identifies its training seed and variant (`arm`) and includes training counts, opponent results and the opening 538 replay summary. Each seed has separate `control/` and `fixed/` folders with these files.

| File | Contents |
| --- | --- |
| `policy.npz` | Actor and critic weights plus the wait rule in `hog-selfplay.v2`. Version 1 checkpoints load with original behavior. The loader disallows pickle and checks shapes, dtypes and finite weights. No optimizer state. |
| `metrics.json` | The `hog-selfplay-run.v2` report includes training counts, losses, deck, versions, seeds, diagnostic replay summary and opponent results. |
| `replay.json` | Opening seed, joint actions, final health, tick count and winner. Seat 0 uses the reloaded policy. |

For optional local testing, install NumPy and PyTorch in the existing virtual environment. The offline tests use temporary folders. Running `python -B -m simulator.pilot` separately will write a single fixed-policy run with before and after scores to `local_data/selfplay/`. Exact results can vary across PyTorch versions.

```powershell
.\.venv\Scripts\python.exe -m pip install numpy torch
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -v
```

## Verification

The self-play tests run under `check.py` when NumPy and PyTorch are installed.

| Test suite | What it verifies |
| --- | --- |
| [Arena](../tests/evaluation/test_arena.py) | Hidden information, mirrored openings, legal moves, rotation, resource limits, damage and match endings |
| [Learning](../tests/evaluation/test_learning.py) | Reproducible updates, legal actions, lane symmetry, wait probabilities at 9.5 and 10, forced waits, legacy checkpoints and invalid flags or weights |
| [Matches](../tests/evaluation/test_matches.py) | Paired scoring, draws, deterministic replays, scripted decisions, full and near-full counters and playable wait streaks |
| [Notebook](../tests/evaluation/test_selfplay_notebook.py) | Two paired training seeds with eight games per run, separate evaluation seeds, checkpoint flags and replay of the saved result |

To inspect a saved match in the Kaggle notebook, run this cell after training. It uses only the recorded opening seed and joint actions.

```python
match = json.loads((Path(OUTPUT) / "26" / "fixed" / "replay.json").read_text())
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
