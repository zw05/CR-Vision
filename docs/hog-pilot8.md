# Pilot 8 · When to wait at eight elixir

## Kaggle results

**Keep Pilot 7 defense-only as the learned candidate.** The narrower spending rule gained **1.54 percentage points** on Sentry and Riposte, with a paired 95% interval of **−0.83 to +3.92**. Riposte accounted for the entire gain. Across the six familiar opponents the rule lost 1.24 points (−2.44 to −0.01). The results give little reason to replace the candidate.

The larger finding is how well the tactical rules held up. On the new pair they scored **50.50%**, ahead of defense at **36.33%** and the new waiting policy at **37.88%**. Defense beat unchanged PPO by 5.25 points (+3.50 to +7.13) but trailed rules by 14.17 points (−18.71 to −9.58). On familiar opponents defense gained 6.93 points over PPO (+5.86 to +8.03) and 1.01 points over rules (−1.83 to +3.90).

Private Kaggle version 1 completed **20,800 simulated games**. Scores include half credit for draws. Defense won 407, drew 58 and lost 735 on the new pair. The waiting policy won 427, drew 55 and lost 718. The dashboard opponent is still scripted, and performance against a person remains unmeasured.

| Opponent | Rules | PPO | Defense | Waiting | Combined | Waiting − defense, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sentry | 63.75% | 37.58% | 41.00% | 41.00% | 38.00% | 0.00 |
| Riposte | 37.25% | 24.58% | 31.67% | 34.75% | 28.50% | +3.08 |
| Economist | 80.75% | 75.50% | 81.33% | 77.67% | 77.08% | −3.67 |
| Adaptive | 91.00% | 87.17% | 94.08% | 93.50% | 93.08% | −0.58 |
| Punish | 33.75% | 22.67% | 29.58% | 32.33% | 22.33% | +2.75 |
| Cascade | 41.00% | 32.08% | 40.75% | 39.92% | 33.92% | −0.83 |
| Siege | 65.50% | 59.75% | 69.33% | 65.92% | 61.08% | −3.42 |
| Blitz | 92.00% | 91.33% | 95.00% | 93.33% | 90.83% | −1.67 |
| **New pair** | **50.50%** | **31.08%** | **36.33%** | **37.88%** | **33.25%** | **+1.54** |
| **Familiar six** | **67.33%** | **61.42%** | **68.35%** | **67.11%** | **63.06%** | **−1.24** |

### How much did the checkpoint matter?

Each cell shows defense → waiting. Seed 26 was the only defense checkpoint to outscore rules on the new pair. Seed 2026 scored just 20.25% on Sentry and 15.25% on Riposte with defense. On familiar opponents, seed 1026 lost the most from changing the waiting rule, including seven points against Economist.

| Seed | New pair | Familiar six | Punish | Cascade |
| --- | ---: | ---: | ---: | ---: |
| 26 | 52.00% → 52.13% | 74.67% → 74.50% | 39.00% → 40.75% | 53.50% → 56.25% |
| 1026 | 39.25% → 42.00% | 67.17% → 64.38% | 35.75% → 38.75% | 32.50% → 30.25% |
| 2026 | 17.75% → 19.50% | 63.21% → 62.46% | 14.00% → 17.50% | 36.25% → 33.25% |

### When did spending help?

Against Punish, the narrower rule gained 2.75 points (−1.17 to +6.42). All three checkpoints improved. Against Cascade it lost 0.83 points (−4.17 to +2.75), with losses on two checkpoints. Across the pair the change was +0.96 points (−1.83 to +3.67). Broad spending with the old combined policy lost 7.04 points (−9.92 to −4.38) compared with defense.

| Punish + Cascade, 1,200 games each | Score | Waits at 8+ / game | Waits / playable 8+ decisions | Damage dealt / game | Damage taken / game |
| --- | ---: | ---: | ---: | ---: | ---: |
| Defense | 35.17% | 2.62 | 3,145 / 12,657 (24.85%) | 49.63 | 53.70 |
| Waiting | 36.13% | 1.01 | 1,212 / 10,232 (11.85%) | 51.84 | 56.16 |
| Combined | 28.13% | 0.00 | 0 / 9,108 (0%) | 49.60 | 56.15 |

The narrower rule replaced 1,731 waits on its own trajectories. It increased both damage dealt and damage taken. Against Punish it dealt 2.10 more HP per game and took 1.96 more. Against Cascade it dealt 2.33 more and took 2.95 more. Changing a decision changes later hands and opportunities, so the reduction in total waits differs from the substitution count.

**Immediate loss of a blocker did not explain these two matchups.** After spending at 8 or 8.5, defense faced 1,905 exposed next-turn threats, waiting faced 1,694 and combined faced 1,659. Every threat had an affordable block. In zero cases would the previous hand have blocked more of that threat. This measure can detect losses elsewhere, including 37 for defense against Blitz. A four-cost play at eight leaves at least 4.5 after refill, enough to afford any card in this deck.

On the two problem opponents, defense took 1,756 damage over 3,144 ticks following waits and 9,948 over 8,933 ticks following spends. The respective figures for the waiting policy were 589 over 1,212 and 8,326 over 8,771. The bot chooses when to spend, so these averages cannot tell us what a forced wait in the same state would have done.

For the next investigation, replay the first disagreement with rules against Sentry, especially for seed 2026. Compare damage and defensive hand quality over several ticks after each alternative. Keep new openings separate for confirmation.

## What changed

[Pilot 7](hog-pilot7.md) found that spending at nearly every high-elixir opportunity reduced the score. Its unchanged PPO policy waited at 8 and 8.5, but never at 9 or 9.5. Pilot 8 isolates a narrower decision. When the defense-only policy would wait at 8 or 8.5, is it worth spending to deal direct damage or improve the next defensive hand?

The [runner](../simulator/pilot8.py) compares five policies. The rules run once per deal, opponent and seat. The other four policies share Pilot 5 efficiency checkpoints 26, 1026 and 2026, with the original reward and no training.

| Policy | Decision |
| --- | --- |
| Rules | Disable the actor’s learned adjustment to tactical scores. |
| PPO | Use the checkpoint’s greedy choice. |
| Defense | Apply [Pilot 7 selective defense](../simulator/selective.py) with `defense=True, tempo=False`. This is the fixed candidate. |
| Combined | Reuse Pilot 7 defense and broad spending at 8+ as a comparison. |
| Waiting | Start from defense. Only reconsider a wait at 8 or 8.5. |

The [waiting rule](../simulator/waiting.py) considers the tactical alternative using the visible hand and next card. It takes direct damage if cycling preserves the strongest block, and a one-elixir rotation if the best block strictly improves. Direct lethal always qualifies. On the final tick only direct damage qualifies. Otherwise the bot waits. It never changes a play selected by defense.

## Evaluation design

The primary comparison chosen before evaluation was **waiting minus defense score on the two fresh opponents**. Both use public observations. [Sentry](../simulator/rivals8.py) values the change in its strongest affordable block after a play. Riposte responds to visible Hog pressure by attacking during the four ticks before another Hog can arrive. Development used openings 35000–35039, including a simplified tactical baseline for tuning. The familiar group includes Economist, Adaptive, Punish, Cascade, Siege and Blitz. Punish estimates the opponent’s resources. Cascade tries to draw a response before following with another attack.

Each policy plays both seats on openings 81000–81099. A win earns one point and a draw earns half. For paired differences, average the two seats, three fixed checkpoints and relevant opponents within each opening. [Resample](../simulator/paired.py) the 100 opening differences with replacement 5,000 times using RNG seed 4 and take the 2.5th and 97.5th percentiles. The intervals reflect variation across openings for these fixed strategies. Individual opponents, seeds and other comparisons are exploratory.

The [diagnostics](../simulator/diagnose.py) count playable decisions at 8 or 8.5 and separate waits from spends. A terminal decision has no follow-up. On the next tick, count threats that exceed surviving guard, whether a legal block exists, whether cost limits the strongest block and whether the new hand blocks less of that threat than the prior hand could. Damage includes direct spells on all observed follow-up ticks. These are observations from different game states. The paired policy comparisons measure the effect of changing the rule.

## Reproduce privately

Run `python -B -m simulator.pilot8_notebook` from the repository root. Use the generated `local_data/CR-Vision-Hog-Pilot-8.ipynb` in a private Kaggle CPU notebook with Internet disabled. Attach only the output of Pilot 5 version 1. Run all cells with the default settings. The [generator](../simulator/pilot8_notebook.py) embeds the local Python source. The notebook writes `pilot8/summary.json` and eight per-opponent JSON files under `/kaggle/working`. Keep checkpoints and raw opening records private.

The three checkpoint hashes matched Pilot 7. Independent checks of all eight reports reproduced the opening ranges, 104 matchup summaries and 44 paired score differences and intervals. Run `python -B check.py` for the offline checks. All 159 tests passed, including 13 for Pilot 8, and 44 import rows validated.
