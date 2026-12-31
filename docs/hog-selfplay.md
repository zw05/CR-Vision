# Hog 2.6 self-play simulator

[Pilot 4](hog-pilot4.md) tests what the learned correction adds to the tactical rules. [Pilot 5](hog-pilot5.md) reuses the same three Pilot 3 strategic checkpoints as frozen training opponents and investigates seed 2026's spending decisions.

[Pilot 6](hog-pilot6.md) replays disagreements between PPO and the efficient rules, then tests a revised reward against Punish and Cascade. The gain against the new opponents was inconclusive and performance against familiar opponents fell. The original reward remains the default.

[Pilot 7](hog-pilot7.md) tests when the rules should override a learned decision using three frozen Pilot 5 checkpoints. Selective defense improved the score against all six simulated opponents. Adding a second intervention that eliminated waits at eight or more elixir reduced the gain.

[Milestone 4](https://github.com/zw05/CR-Vision/milestone/4) adds an offline match engine, a trainer that learns by playing both sides, repeatable opponent benchmarks and a [portable Kaggle notebook generator](../simulator/selfplay_notebook.py). The existing [real-replay pilot](pretraining-sources.md#il_replay_1115--pilot-on-hold) remains on hold.

The policy learned from generated matches in a two-lane Python simulator. Both players use the [Hog 2.6 deck and costs](../data_pipeline/decks.py). No videos, imported replays, imitation weights, live game connection or API keys are involved. The dashboard still uses its own [scripted opponent](../simulator/README.md).

## Kaggle Pilot 3 · elixir management and defense

The new policy combines a hand-written tactical score with a correction learned by proximal policy optimization (PPO). The correction can move each play's score by up to two points. Both versions keep the same arena, rewards and full-elixir rule. **Waiting remains legal at 9 and 9.5 elixir.**

- The score for spending rises as the next refill brings the meter above eight. A play that leaves less than two elixir after regeneration costs extra score unless it blocks an incoming hit.
- Lane scores count only the pressure a card can stop this tick beyond existing guard. Attack scores account for enemy guard, pressure already in flight and whether a delayed hit can arrive before timeout. Direct damage that can finish the match gets extra weight.
- The new training schedule uses 256 self-play games, 128 against a rush player that prioritizes damage per elixir, and 128 against a counter player that reserves three elixir and favors blocks. The rivals alternate seats. PPO uses both seats in self-play and only the learner's moves in rival games. Metrics count only those learner decisions.

Version 3 compares `v2` (the previous full-elixir fix) with `strategic` (tactical scores plus mixed opponents). Both start with the same neural weights per seed. Each gets **512 games and 96 updates**, with seeds 26, 1026 and 2026. Each plays both seats on openings 20000–20049 against three opponents excluded from training. Compare the variants within this pilot. Version 2's original results used other openings. The comparison measures the combined change and cannot separate the effects of scoring and opponent variety.

The pilot records waits at or above eight to catch a shift toward earlier waiting. A threat is incoming lane pressure beyond existing guard. A timely defense plays a card on that lane which blocks some of the threat before damage resolves. Blockable pressure is the most a legal card in hand could stop on that tick. These counters exclude direct damage and do not indicate whether a counterattack would have won instead.

Use `run_pilot` for the new default policy. Call `train(seed, games, strategic=True)` to train it directly. The low-level `train` and `LanePolicy` defaults retain version 2 behavior for comparisons.

### Pilot 3 results

The private Kaggle CPU run completed all six policies with internet disabled. The budget stayed at 3,072 training games, 576 PPO updates and 1,800 scored games. Each column below covers 900 evaluation matches, including 300 against the scripted benchmark. Draws count toward the total. Opening 538 is a separate replay check excluded from scoring.

| Evaluation measure | Matched v2 baseline | Strategic |
| --- | ---: | ---: |
| Waits at 9 or 9.5 / playable decisions in that range | 4,544 / 5,524 | 0 / 7 |
| Waits at 8 or higher / all ticks | 8,893 / 53,925 (16.5%) | 890 / 54,630 (1.6%) |
| Waits at 10 / playable decisions at 10 | 0 / 3,343 | Never reached 10 |
| Longest playable wait | 18 ticks | 15 ticks |
| All waits including forced waits | 76.2% | 77.0% |
| Timely blocks / threats with an available block | 3,536 / 6,461 (54.7%) | 4,738 / 6,848 (69.2%) |
| Pressure blocked / blockable pressure | 15,625 / 42,654 (36.6%) | 34,000 / 41,808 (81.3%) |
| Threats with no affordable block | 250 / 6,711 (3.7%) | 333 / 7,181 (4.6%) |
| Scripted wins by seed (26, 1026, 2026) | 64, 65, 46 | 100, 99, 100 |
| Scripted wins / draws / losses | 175 / 13 / 112 | 299 / 0 / 1 |
| Scripted win rate | 58.3% | 99.7% |

Both variants won all 300 random and all 300 frozen-opponent matches. The new policy spent earlier and reached the near-full range just seven times. That sample cannot establish how reliably it chooses to spend when near full. Waiting overall increased slightly, and more threats arrived without an affordable defense. The counters do not distinguish every useful saving decision from a stall.

**Limits of the benchmark.** A separate local check disabled the learned correction and played both seats on the same 50 openings. The tactical rules alone won all 100 scripted games, with a mean health advantage of 37.42. The high win rate does not establish that PPO improved the rules or predict results against humans. Before increasing the training budget, compare against the tactics-only policy and stronger unseen opponents. Investigate the 15-tick streaks and missed reserve opportunities.

### Reading the Pilot 3 reports

For each entry in `comparison.json`, check `training.opponents` for the mix of games. The v2 baseline trained entirely through self-play. Because the trainer excludes rival actions, the strategic models used 159,136 learner decisions across the three seeds, compared with 194,304 for v2. Both received the same number of optimizer updates.

Pool counts over the three seeds before dividing. For the scripted win rate, use only `evaluation.vs_scripted`. For the timing and resource measures, sum across all three opponents. Use the maximum across matches for the longest wait streak.

| Measure | Calculation from each opponent's report |
| --- | --- |
| Waits at 8 or higher as a share of all ticks | `waits_at_eight_or_more / ticks` |
| Near-full wait rate | `near_full_waits / near_full_opportunities` |
| Timely defense rate | `timely_defenses / (threats - no_defense_available)` |
| Share of blockable pressure stopped | `blocked_pressure / blockable_pressure` |
| Threats without an affordable defense | `no_defense_available / threats` |

When the denominator is zero, report that there were no opportunities.

To repeat the tactics-only check from the project root in Python, use the same installed dependencies as the tests. No training or saved checkpoint is needed.

```python
from simulator.evaluate import _play_match
from simulator.learning import LanePolicy

policy = LanePolicy(strategic=True).eval().requires_grad_(False)
for parameter in policy.actor.parameters():
    parameter.zero_()
wins = margin = 0
for seed in range(20000, 20050):
    for seat in (0, 1):
        match = _play_match(None, policy, seed, seat, "vs_scripted")
        wins += int(match["winner"] == seat)
        margin += match["hp"][seat] - match["hp"][1 - seat]
print(wins, margin / 100)
```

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

**Version 2 limitation.** The fix eliminated waits at 10. Near-full waits became more common per match even though the chance of waiting when near full fell. This prompted the version 3 comparison.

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

Kaggle writes `comparison.json` under `/kaggle/working/selfplay/`. Each entry in `runs` identifies its training seed and variant (`arm`) and includes training counts, opponent results and the opening 538 replay summary. Each seed has separate `v2/` and `strategic/` folders with these files.

| File | Contents |
| --- | --- |
| `policy.npz` | Actor and critic weights plus wait and strategy flags in `hog-selfplay.v3`. Version 1 and 2 checkpoints preserve their behavior. The loader disallows pickle and checks shapes, dtypes and finite weights. No optimizer state. |
| `metrics.json` | The `hog-selfplay-run.v3` report includes training counts by opponent, losses, deck, versions, seeds, diagnostic replay summary and opponent results. |
| `replay.json` | Opening seed, joint actions, final health, tick count and winner. Seat 0 uses the reloaded policy. |

For optional local testing, install NumPy and PyTorch in the existing virtual environment. The offline tests use temporary folders. Running `python -B -m simulator.pilot` separately will write a single strategic run with before and after scores to `local_data/selfplay/`. Exact results can vary across PyTorch versions.

```powershell
.\.venv\Scripts\python.exe -m pip install numpy torch
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/evaluation -v
```

## Verification

The self-play tests run under `check.py` when NumPy and PyTorch are installed.

| Test suite | What it verifies |
| --- | --- |
| [Arena](../tests/evaluation/test_arena.py) | Hidden information, mirrored openings, legal moves, rotation, resource limits, damage and match endings |
| [Learning](../tests/evaluation/test_learning.py) | Reproducible updates, action legality, reserve and defense decisions, wait probabilities, rival action exclusion, lane symmetry, legacy checkpoints and invalid flags or weights |
| [Matches](../tests/evaluation/test_matches.py) | Paired scoring, draws, deterministic replays, scripted decisions, timely blocks, unavailable defenses, full and near-full counters and playable wait streaks |
| [Notebook](../tests/evaluation/test_selfplay_notebook.py) | Two paired training seeds with eight games per run, separate evaluation seeds, checkpoint flags and replay of the saved result |

To inspect a saved match in the Kaggle notebook, run this cell after training. It uses only the recorded opening seed and joint actions.

```python
match = json.loads((Path(OUTPUT) / "26" / "strategic" / "replay.json").read_text())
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
- [The pilot](../simulator/pilot.py) checks that the actor changed and that saved weights and policy flags reload exactly. [Evaluation](../simulator/evaluate.py) uses the highest-scoring legal action for each model. The random baseline can wait. The scripted benchmark is separate from the two training rivals.
