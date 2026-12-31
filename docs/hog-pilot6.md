# Pilot 6 · What does PPO change?

[Pilot 7](hog-pilot7.md) follows up with separate tests of selective defense and high-elixir spending against Siege, Blitz and the four familiar opponents.

[Pilot 5](hog-pilot5.md) found that efficient tactical rules outscored those same rules with a learned PPO adjustment by 5.54 percentage points against Economist and Adaptive. Pilot 6 replays the decisions behind that gap, changes the training reward and tests transfer to two new opponents in the synthetic two-lane simulator.

## Kaggle results

**Keep the efficient tactical rules as the benchmark and leave the revised reward off by default.** The new reward gained 1.50 points on the unfamiliar opponents combined, with a paired 95% interval from −1.83 to +4.75. It lost 12.46 points on the familiar opponents. The tactical rules had the highest observed score in both groups, though the unfamiliar results do not resolve which policy is best.

Version 1 of the private Kaggle notebook completed **10,136 simulated matches** across 1,536 training matches, 3,000 historical diagnostic games and 5,600 fresh evaluation games. A draw counts as half a win throughout the score tables. The two groups use the same fresh openings. Human win rates remain unmeasured.

| Policy | Punish | Cascade | Unfamiliar score | Wins / draws / losses |
| --- | ---: | ---: | ---: | ---: |
| Efficient rules | 30.00% | 31.25% | 30.63% | 117 / 11 / 272 |
| Pilot 5 PPO | 22.92% | 32.58% | 27.75% | 310 / 46 / 844 |
| Revised PPO | 30.42% | 28.08% | 29.25% | 328 / 46 / 826 |

| Policy | Economist | Adaptive | Familiar score | Wins / draws / losses |
| --- | ---: | ---: | ---: | ---: |
| Efficient rules | 81.25% | 93.00% | 87.13% | 345 / 7 / 48 |
| Pilot 5 PPO | 78.83% | 88.25% | 83.54% | 991 / 23 / 186 |
| Revised PPO | 64.75% | 77.42% | 71.08% | 828 / 50 / 322 |

| Score difference in points | Unfamiliar (95% interval) | Familiar (95% interval) |
| --- | ---: | ---: |
| Revised minus Pilot 5 | +1.50 (−1.83 to +4.75) | −12.46 (−15.71 to −9.46) |
| Revised minus rules | −1.38 (−6.83 to +4.08) | −16.04 (−19.96 to −12.33) |
| Pilot 5 minus rules | −2.88 (−7.71 to +1.88) | −3.58 (−7.08 to +0.04) |

Against Punish, the revised reward gained 7.50 points over Pilot 5 (+3.17 to +11.83). Against Cascade it lost 4.50 points (−9.17 to +0.17). Seed 2026 accounts for the pooled gain on unfamiliar opponents. The other two seeds fell. All three declined against familiar opponents.

| Training seed | Unfamiliar, Pilot 5 → revised | Familiar, Pilot 5 → revised |
| --- | ---: | ---: |
| 26 | 36.00% → 35.00% | 89.50% → 72.88% |
| 1026 | 30.63% → 22.50% | 79.38% → 62.38% |
| 2026 | 16.63% → 30.25% | 81.75% → 78.00% |

### What went wrong

On the familiar opponents, Pilot 5 PPO dealt 9.19 more damage per game than the rules but took 10.09 more. The new reward reduced time below two elixir while increasing waits at eight or more. Despite having more reserves available, the revised model took slightly more damage and dealt less than Pilot 5. On the unfamiliar opponents it also waited more at high elixir, but gained more damage than it conceded.

| Group and policy | Damage dealt / game | Damage taken / game | Ticks below 2 elixir | Waits at 8+ / game |
| --- | ---: | ---: | ---: | ---: |
| Familiar, rules | 49.31 | 35.42 | 6.72% | 0.00 |
| Familiar, Pilot 5 | 58.50 | 45.51 | 7.52% | 1.20 |
| Familiar, revised | 54.28 | 46.34 | 3.22% | 2.59 |
| Unfamiliar, rules | 46.53 | 52.79 | 4.48% | 0.00 |
| Unfamiliar, Pilot 5 | 49.49 | 56.05 | 5.11% | 2.87 |
| Unfamiliar, revised | 51.95 | 57.37 | 2.67% | 4.64 |

These are associations. The replays below test changing specific Pilot 5 decisions directly. For the next experiment, keep the original reward and test restricting PPO when a cheaper tactical play blocks more immediate damage. Track the cost in lost attacks by opponent. Treat Punish and Cascade as familiar from now on and reserve new strategies and openings for the next transfer test.

## Decision replays

The [replay runner](../simulator/overrides.py) compares each original Pilot 5 efficiency checkpoint with a copy whose learned action scores are zero. Both see the same observation and legal moves. The diagnostic covers the first 50 Pilot 5 openings (50000–50049), both seats, three training seeds and both familiar opponents. This gives 600 baseline games.

At each disagreement, the first matching category wins. Each intervention restarts the same game and switches to the tactical choice whenever that category occurs. A category absent from a baseline needs no replay. Later hands, elixir and enemy responses may all change. The four effects cannot be added or attributed to a single card.

PPO disagreed on 12,296 of 43,168 original decisions. All four classes occurred in every seed and opponent combination, yielding 2,400 intervention games. Positive changes mean restoring the rules helped. Counts refer to the original trajectories.

| PPO decision replaced with rules | Count | Score change in points | Paired 95% interval |
| --- | ---: | ---: | ---: |
| Blocks less immediate damage | 1,707 | +1.42 | −2.17 to +5.25 |
| Spends when rules wait | 975 | −2.92 | −5.75 to −0.08 |
| Waits when rules play, without losing an immediate block | 7,565 | −2.00 | −6.08 to +2.25 |
| Other card or lane change | 2,049 | 0.00 | −3.83 to +3.92 |

Restoring the stronger immediate block helped against Adaptive in all three seeds, averaging **+5.83 points** (+1.50 to +10.17). Against Economist it averaged **−3.00** (−8.00 to +2.50). Forcing a wait when PPO wanted to spend cost 6.17 points against Adaptive. These exploratory comparisons use the same opening bootstrap within each opponent, without adjustment for multiple comparisons.

Seed 2026 accounted for 5,844 of 7,565 delays. Reversing those delays cost 6.50 points against Economist and 0.50 against Adaptive for that seed. Frequent waits alone do not explain the performance gap. The results support investigating defense in context before introducing a universal rule that overrides PPO.

## Reward experiment

Pilot 5 paid for net HP damage divided by 100 each tick and added the match result at the end. Its 0.92 discount leaves only `0.92^71 ≈ 0.0027` of the final win signal at the first decision of a 72-tick match. An immediate eight HP hit contributes 0.08. That imbalance motivates testing whether giving the result more weight helps.

Use `train(seed, 512, strategic=True, efficient=True, revised_reward=True)` to select the [new training reward](../simulator/learning.py). The original defaults and checkpoint format remain compatible.

- A win pays +1, a draw 0 and a loss −1. Add 0.20 times the final HP difference divided by 100. The opponent gets the opposite reward.
- During play, subtract incoming pressure left after existing guard in each lane from each side's HP, flooring projected HP at zero. The live potential is the difference between the two projections divided by 100. At match end use the actual payoff, dropping any pending pressure.
- Each tick pays the change in potential. At discount 1.0, intermediate terms cancel. The remaining return is the final payoff minus the current potential. This shifts the value baseline and gives no extra cumulative credit for repeatedly creating pressure, spending or waiting.

This experiment changes the discount, terminal margin weight and baseline together. It estimates their combined effect. It cannot identify the contribution of each part.

## Matched training and evaluation

The [runner](../simulator/pilot6.py) uses the existing Pilot 5 efficiency models without frozen rivals as the original reward comparison. This keeps the opponent schedule identical. It checks the input manifest, policy flags and distinct checkpoint hashes. Each new model starts from scratch. All three finish training and reload with identical saved weights before evaluation begins.

| Setting | Value |
| --- | --- |
| Training seeds | 26, 1026, 2026 |
| Per seed | 256 self-play, 128 Rush, 128 Counter, 96 PPO updates |
| Total new training | 1,536 matches, 288 updates |
| Fixed across runs | Initial seeds, deals, architecture, tactical scores, legal actions, optimizer and budget |
| New evaluation deals | 60000–60099, both seats, all four opponents |
| Fresh evaluation games | 800 rules-only, 2,400 Pilot 5, 2,400 revised |

The [two new opponents](../simulator/unseen.py) use only public observations and legal actions. Punish estimates remaining enemy elixir from visible plays and presses when it expects low reserves. It can miss a defense that blocks nothing. Cascade uses small attacks to draw a response and favors a follow-up in the other lane. Each opponent starts with fresh memory every game. Development used separate openings 33000–33039 against the tactical baseline. Both opponents were designed to challenge these rules, so this pair is a stress test. All four evaluation opponents stay out of training.

The [diagnostic runner](../simulator/diagnose.py) still accepts the names `"economist"` and `"adaptive"`. To evaluate another strategy, pass a function that creates an opponent for each match, as in `diagnose(policy, 60000, 100, opponent=UNSEEN["punish"])`. The runner calls that function separately for each seat and opening so the opponent cannot carry information across games.

The primary comparison is revised PPO minus Pilot 5 PPO on Punish and Cascade together. Economist and Adaptive measure performance on familiar strategies with fresh deals. Report the deterministic tactical baseline once. Score is wins plus half the draws divided by games. For each contrast, average differences across seats, seeds and selected opponents within each opening. Resample the opening averages 5,000 times with replacement using RNG seed 4. The middle 95% describes variation across openings for these fixed checkpoints and opponents. It does not measure uncertainty across future training seeds, human players or other decks.

## Reproduce privately

From the repository root run `python -B -m simulator.pilot6_notebook`. Upload the generated `local_data/CR-Vision-Hog-Pilot-6.ipynb` to a private Kaggle CPU notebook. Turn Internet off and attach only version 1 of the Pilot 5 notebook output. Run all cells at the default settings. The [generator](../simulator/pilot6_notebook.py) embeds project code. No personal gameplay or external training set is required.

| Output under `/kaggle/working/pilot6/` | Contents |
| --- | --- |
| `summary.json` | Schema `hog-pilot6.v1`, Pilot 5 input hashes, schedules, scores, paired differences and intervals |
| `overrides.json` | Baselines, disagreements, replay substitutions and score changes for each historical opening |
| `openings.json` | Two-seat results per opening for the rules and each checkpoint |
| `<seed>/` | Revised `policy.npz` and `training.json` including update losses |

Keep the checkpoints and raw outputs on Kaggle. To verify a run, compare each historical baseline to the corresponding first 50 openings in Pilot 5. Recompute fresh scores and intervals from the 100 matched opening rows. Check all three training logs for 512 games, 96 updates and zero waits at full elixir.

Version 1 passed those checks. Only one training decision across all three seeds offered a playable card at full elixir. The zero wait count there reflects the existing action constraint. The 8+ metric gives more information about voluntary waiting.

Run `python -B check.py` with the [project dependencies](../README.md#run-the-offline-checks-and-demo), NumPy and PyTorch. Pilot 6 adds 11 tests covering [reward accounting](../tests/evaluation/test_rewards.py), [decision replays](../tests/evaluation/test_overrides.py), [opponent behavior](../tests/evaluation/test_unseen.py) and a [portable notebook smoke test](../tests/evaluation/test_pilot6.py). The offline run passed all 134 tests and validated 44 import rows.
