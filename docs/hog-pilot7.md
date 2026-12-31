# Pilot 7 · Selective PPO decisions

[Pilot 6](hog-pilot6.md) showed that restoring a stronger tactical block helped against Adaptive but sometimes cost points against Economist. Its revised reward also increased waiting at high elixir. Pilot 7 tests two changes to how the simulator chooses actions, keeping the original reward and all three Pilot 5 efficiency checkpoints fixed. This isolates the effect of the decisions without spending another training budget.

## Kaggle results

**Keep selective defense as the candidate for the next evaluation.** It improved the score over unchanged PPO against all six opponents and reduced high-elixir waits by 11.04% across the full schedule. Adding the tempo change eliminated those waits but gave back some of the scoring gain. Keep the high-elixir intervention experimental.

Version 1 completed 15,600 simulated games. The primary comparison, both changes together against unchanged PPO, gained **3.42 percentage points** on the two new opponents (paired 95% interval +0.54 to +6.25). The combined policy gained 8.08 points against Siege and lost 1.25 against Blitz. It finished 0.29 points below the rules on the new pair (−4.21 to +3.63).

| Policy | New opponents | New wins / draws / losses | Familiar opponents | Familiar wins / draws / losses |
| --- | ---: | ---: | ---: | ---: |
| Tactical rules | 76.75% | 302 / 10 / 88 | 60.69% | 477 / 17 / 306 |
| Pilot 5 PPO | 73.04% | 860 / 33 / 307 | 54.60% | 1,272 / 77 / 1,051 |
| Defense only | **80.13%** | 952 / 19 / 229 | **61.10%** | 1,434 / 65 / 901 |
| Tempo only | 71.08% | 838 / 30 / 332 | 50.19% | 1,170 / 69 / 1,161 |
| Combined | 76.46% | 903 / 29 / 268 | 57.33% | 1,346 / 60 / 994 |

The new pair proved easier than the familiar group, especially Blitz. The defense-only policy won 79.33% of the new games outright, including 572 of 600 against Blitz. The corresponding outright win rate against familiar opponents was 59.75%. This comparison says nothing about a win rate against a particular human.

| Opponent | Rules | Pilot 5 PPO | Defense only | Tempo only | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Siege (new) | 61.25% | 54.33% | 64.58% | 55.08% | 62.42% |
| Blitz (new) | 92.25% | 91.75% | 95.67% | 87.08% | 90.50% |
| Economist | 83.00% | 76.17% | 81.67% | 72.50% | 80.50% |
| Adaptive | 92.50% | 87.67% | 92.58% | 85.83% | 92.83% |
| Punish | 32.25% | 23.75% | 31.17% | 19.17% | 23.75% |
| Cascade | 35.00% | 30.83% | 39.00% | 23.25% | 32.25% |

### What each change contributed

| Score difference in percentage points | New opponents (95% interval) | Familiar opponents (95% interval) |
| --- | ---: | ---: |
| Combined minus Pilot 5 | +3.42 (+0.54 to +6.25) | +2.73 (+1.04 to +4.42) |
| Defense minus Pilot 5 | +7.08 (+5.13 to +9.04) | +6.50 (+5.19 to +7.88) |
| Tempo minus Pilot 5 | −1.96 (−4.71 to +0.71) | −4.42 (−6.29 to −2.60) |
| Defense minus combined | +3.67 (+1.17 to +6.33) | +3.77 (+2.17 to +5.46) |
| Defense minus rules | +3.38 (−1.21 to +8.13) | +0.42 (−2.67 to +3.46) |

The last two comparisons are follow-up calculations from the per-opening reports. Both defense-versus-rules intervals include zero. The apparent lead over the tactical rules still needs confirmation on fresh opponents and deals.

| Seed | New, Pilot 5 → defense | Familiar, Pilot 5 → defense |
| --- | ---: | ---: |
| 26 | 76.00% → 87.00% | 64.13% → 69.31% |
| 1026 | 82.25% → 82.13% | 53.25% → 57.88% |
| 2026 | 60.88% → 71.25% | 46.44% → 56.13% |

Seed 2026 improved in both groups yet remained below the rules in each. Seed 1026 was nearly unchanged on the new opponents. The average gain does not apply uniformly to every checkpoint.

### Timing and damage

| Group and policy | Timely defense | Missed blockable damage / game | Damage taken / game | Waits at 8+ / game |
| --- | ---: | ---: | ---: | ---: |
| New, Pilot 5 | 85.56% | 6.82 | 45.32 | 2.91 |
| New, defense | 94.78% | 4.11 | 42.54 | 2.70 |
| New, tempo | 84.72% | 6.90 | 46.92 | 0.00 |
| New, combined | 94.35% | 3.97 | 43.91 | 0.00 |
| Familiar, Pilot 5 | 85.88% | 7.57 | 50.09 | 2.10 |
| Familiar, defense | 93.49% | 4.76 | 47.48 | 1.81 |
| Familiar, tempo | 84.47% | 7.90 | 51.37 | <0.01 |
| Familiar, combined | 92.55% | 4.88 | 48.35 | 0.00 |

Across all six opponents, defense alone replaced 3,151 moves. Timely defenses rose from 29,699 of 34,622 affordable opportunities (85.78%) to 32,348 of 34,456 (93.88%). On the new pair, defense alone prevented an average 2.78 HP of damage per game while giving up 0.37 HP of offense compared with Pilot 5.

Pilot 5 waited on **8,521 of 34,835** playable decisions at eight or more elixir. Every wait was at 8 or 8.5. It waited on **0 of 1,330** decisions at 9–9.5. Defense alone reduced the 8+ count to 7,580 of 31,371. Most of the reduction came from reaching high elixir less often. The conditional wait rate moved only from 24.46% to 24.16%. The combined policy waited 0 times in 23,520 opportunities. No policy reached ten elixir on a decision tick in this run.

The next test should keep the defense-only policy fixed and examine the cost of spending early against Punish and Cascade. Separate a wait that preserves a useful defensive hand from one that wastes a future refill. Reserve new opponents and openings for confirmation.

## Which decisions can change?

The [selector](../simulator/selective.py) compares the greedy choice from the trained policy with the efficient tactical rules on the same public observation. It keeps PPO's choice unless the rules suggest a different legal play that passes one of two tests.

1. **Defense.** The tactical play must block incoming damage beyond the guard already in the lane. Keep any PPO play that deals lethal direct damage. Otherwise take a block that prevents a visible lethal hit. For other disagreements between plays, require a cost no higher than PPO's and more additional HP saved than immediate damage sacrificed. If PPO wanted to wait, keep at least two elixir after the play and refill, unless it is the last tick or the block prevents lethal damage.
2. **High-elixir waits.** If PPO would wait with at least eight elixir and the tactical play blocks no immediate damage, take it only for direct damage, an attack that can penetrate projected guard, or a one-cost rotation. On the final tick only direct damage qualifies here. Decisions that block immediate damage belong to the first test, even in the experiment with only the wait change enabled.

These decisions use visible threats. They cannot predict simultaneous direct damage or the opponent's next defense. The existing constraint on waiting at ten elixir stays active. The changes apply only during Pilot 7 evaluation. Existing checkpoint files, training behavior and the scripted browser opponent stay unchanged.

To reproduce the defense-only candidate for one decision, call `selective_action(obs, legal, move, rule, defense=True, tempo=False)`. Compute `move` with the Pilot 5 efficiency checkpoint and `rule` with its rules-only copy. The returned pair contains the selected action and the reason for switching (`"defense"`, `"tempo"` or `None` for no change). Omitting both flags enables the combined experiment.

## Matched evaluation

The [runner](../simulator/pilot7.py) compares the following policies on openings 71000–71099 in both seats. It uses the same shuffled deals and opponents for each comparison. A win scores one point, a draw half a point and a loss zero.

| Policy | Learned weights | Changes | Games |
| --- | --- | --- | ---: |
| Tactical rules | Learned adjustment disabled | None | 1,200 |
| Pilot 5 PPO | Efficiency seeds 26, 1026, 2026 | None | 3,600 |
| Defense only | Same | Immediate defense | 3,600 |
| Tempo only | Same | High-elixir waits | 3,600 |
| Combined | Same | Both | 3,600 |

The primary comparison is combined minus Pilot 5 PPO on the two [new opponents](../simulator/rivals7.py). **Siege** cycles direct spells while reserving more elixir to protect a late lead. **Blitz** saves for consecutive heavy attacks when the hand and next card allow it. It can spend on spells between bursts. Both can abandon the plan to defend. They use only public information, start each match with fresh memory, and were developed on separate openings 34000–34039 against the tactical baseline.

Economist, Adaptive, Punish and Cascade form the familiar group. All six opponents were excluded from Pilot 5 training. The rules-only policy runs once per opening, seat and opponent. Its results are shared across seed comparisons. The runner caches greedy choices only for stateless policies using identical observations and legal actions. All games start from scratch, so changing a play can change later hands, threats and responses. The two isolated effects need not add up to the combined effect.

For paired differences, average both seats, all three checkpoints and the chosen opponents within each opening. Draw 5,000 bootstrap samples of the 100 openings with replacement using RNG seed 4. Report the 2.5th and 97.5th percentiles. These intervals describe variation over deals with these particular checkpoints and opponents. Individual matchups and isolated changes are exploratory. These are simulated games and do not measure performance against a person.

## Reading the timing data

The [diagnostic runner](../simulator/diagnose.py) accepts `timing=True` to include additional counts for each opening and the entire matchup. Older reports keep their original fields by default.

- High-elixir waits require an affordable play. The 8+ count includes 9–9.5 and 10. Divide by games to measure idle ticks per game. Divide by opportunities in a band to measure the conditional wait rate. A policy can reduce opportunities by spending earlier.
- A defense opportunity is a threat due now that an affordable card could block beyond existing guard. A timely defense stops any of that exposed damage. A partial block counts as timely. Missed blockable pressure is the maximum affordable block minus the amount actually blocked. It can include intentional trades.
- Pool counts before calculating percentages. Compare those metrics with actual damage taken and match score, since a higher block rate can come with lower offensive output.

## Reproduce privately

Run `python -B -m simulator.pilot7_notebook` from the repository root. Upload `local_data/CR-Vision-Hog-Pilot-7.ipynb` to a private Kaggle CPU notebook with Internet disabled. Attach only version 1 of the Pilot 5 notebook output and run all cells at their defaults. The [generator](../simulator/pilot7_notebook.py) embeds the same Python source exercised by the offline tests. No new weights, gameplay footage or personal datasets are needed.

The notebook writes `/kaggle/working/pilot7/summary.json` with schema `hog-pilot7.v1`, input checkpoint hashes, results, substitution counts and score comparisons. Each of the six opponent JSON files contains per-opening records for both seats combined. Keep the raw files and original checkpoints private on Kaggle.

Version 1 used the same three checkpoint hashes recorded in Pilot 6. Independent checks on the six reports reproduced the scores, opening ranges, timing totals and all saved paired intervals. To reproduce the additional defense comparisons, take the difference in `score` between `<seed>.defense` and either `<seed>.combined` or `rules` at each opening. Average across seeds and opponents before applying the bootstrap above.

Run `python -B check.py` with the [project dependencies](../README.md#run-the-offline-checks-and-demo), NumPy and PyTorch. The 12 new tests cover the [selection logic](../tests/evaluation/test_selective.py), [opponents](../tests/evaluation/test_rivals7.py), [timing counts](../tests/evaluation/test_timing7.py) and [portable evaluation](../tests/evaluation/test_pilot7.py). All 146 offline tests passed, and both imports validated 44 rows in total.
