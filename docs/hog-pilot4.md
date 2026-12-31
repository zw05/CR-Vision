# Pilot 4 · Measuring the contribution of PPO

[Pilot 5](hog-pilot5.md) follows up on the Economist regression with controlled replays, efficiency scoring and frozen-opponent training.

The [Pilot 3 policy](hog-selfplay.md#pilot-3-results) uses proximal policy optimization (PPO) to learn an adjustment to hand-written tactical scores. [Milestone 4](https://github.com/zw05/CR-Vision/milestone/4) now includes a test of how much that adjustment changes match outcomes in the synthetic two-lane arena. Pilot 4 reused the saved models without training, tuning, gameplay imports or changes to the arena.

## Kaggle results

**The learned correction added 13.1 percentage points of match score against the two new opponents.** The 95% paired interval was +8.1 to +17.9 points. A win earns one point and a draw earns half. Each variant played 1,200 primary games. The rules-only version recorded 363 wins, 45 draws and 792 losses. Enabling PPO produced 526 wins, 34 draws and 640 losses.

| Opponent | Rules score | Rules + PPO score | Change in points | 95% interval in points |
| --- | ---: | ---: | ---: | ---: |
| Economist | 28.75% | 32.08% | +3.33 | −3.58 to +10.25 |
| Adaptive | 35.50% | 58.42% | +22.92 | +15.58 to +29.75 |
| Both, equally weighted | 32.13% | 45.25% | +13.13 | +8.13 to +17.92 |

The **win rate** rose from 30.25% to 43.83%, a gain of 13.58 percentage points. Mean HP margin improved from −6.91 to −1.34. The trained policy still averaged below 50% match score against the combined field. Its improvement was clear against Adaptive. Against Economist, the interval includes zero.

### Variation across trained models

Each row gives the difference in score in percentage points when the learned correction is enabled. The same 100 openings and both seats were used for every comparison.

| Pilot 3 training seed | Economist | Adaptive | Combined |
| --- | ---: | ---: | ---: |
| 26 | +4.50 | +34.00 | +19.25 |
| 1026 | +14.00 | +25.00 | +19.50 |
| 2026 | −8.50 | +9.75 | +0.63 |

Seed 2026 gained little overall. Its weaker play against Economist offset most of its gain against Adaptive. Before increasing training volume, review the spending and defensive choices that differ between seeds 1026 and 2026 on matched Economist openings. Use new openings for the next evaluation after tuning.

### Diagnostic results

The remaining 2,400 games tested direct matchups and checkpoint rotation. In 600 head-to-head matches against tactical rules alone, PPO recorded **378 wins, 18 draws and 204 losses** (63.0% wins, 64.5% score). Against the rotated frozen checkpoints, PPO scored 45.58% compared with 35.50% for rules alone. These results stay separate from the primary estimate.

### Match counts

Each cell lists wins / draws / losses from the candidate's perspective. Each variant played 600 games per opponent. The first two rows give the primary comparison.

| Opponent | Rules only | Rules + PPO |
| --- | ---: | ---: |
| Economist | 162 / 21 / 417 | 183 / 19 / 398 |
| Adaptive | 201 / 24 / 375 | 343 / 15 / 242 |
| Tactics | 282 / 36 / 282 | 378 / 18 / 204 |
| Frozen | 204 / 18 / 378 | 264 / 19 / 317 |

## Comparison

For each strategic checkpoint (training seeds 26, 1026 and 2026), compare the following two policies.

- **Rules only** uses a copy of the checkpoint with the actor weights and biases zeroed. Each play's learned correction becomes exactly zero. The tactical scores, full-elixir rule, legal moves, greedy selection and tie-breaking stay the same.
- **Rules plus PPO** uses the original checkpoint unchanged. The critic contributes no action scores during evaluation.

The comparison isolates the effect of enabling the trained actor at decision time. It cannot separate training choices such as the opponent mix or estimate the effects of a larger training budget. It measures no human win rates.

### Primary opponents

Both [challengers](../simulator/challengers.py) see only their own observation and legal actions. Neither appeared in Pilot 3 training. Both account for pressure already in flight, existing lane defense, finishing damage and the time left in the match.

| Opponent | Behavior |
| --- | --- |
| Economist | Assigns a high cost to each elixir spent and aims to keep two in reserve. |
| Adaptive | Tracks recent pressure separately for each lane, values spare defense against repeated attacks and raises its reserve from three to five elixir as pressure builds. Its memory resets every match. |

On 24 separate development openings (31100–31123) the Economist beat rules alone in 38 of 48 games, the Adaptive opponent won 34 and the original scripted opponent won none. These development games are excluded from the reported evaluation.

### Diagnostic opponents

- **Tactics** pits both variants against the same rules-only policy. Its self-match must score 50% across paired seats. The trained side's results show its direct record against the rules.
- **Frozen** pits both variants against another saved strategic checkpoint. Checkpoint 26 faces 1026, 1026 faces 2026 and 2026 faces 26. No candidate plays its own trained checkpoint.

## How to read the numbers

The [evaluator](../simulator/paired.py) uses openings 40000–40099. Each policy plays both seats on each opening. Opponents reset between games and both players choose before either action resolves. With three checkpoints, two policy variants and four opponents, this gives **4,800 games**. The two new opponents account for 2,400 of them. The two diagnostic opponents are reported separately.

The primary measure is the difference in mean match score, PPO enabled minus rules only. A win scores one, a draw half and a loss zero. A positive difference favors PPO. Win rate counts wins divided by all games, including draws. HP margin is the candidate's remaining health minus its opponent's.

The [report builder](../simulator/pilot4.py) averages paired differences across seats, checkpoints and the two primary opponents **within each opening**. A percentile bootstrap draws 100 openings with replacement 5,000 times (random seed 4). The middle 95% of the resulting mean differences forms the reported interval. Repeated rules-only games across checkpoints do not count as independent evidence. These intervals describe variation across deals for the fixed models and opponents. They do not cover uncertainty across future training runs.

## Reproduce on Kaggle

From the repository root, build the evaluation notebook.

```powershell
python -B -m simulator.pilot4_notebook
```

1. Upload `local_data/CR-Vision-Hog-Pilot-4.ipynb` as a separate private CPU notebook with Internet off.
2. Attach the output of version 3 of the private self-play notebook. Check for exactly one `selfplay/comparison.json` under the input mount and a `selfplay/<seed>/strategic/policy.npz` for each training seed. If a newer run exists, select the Pilot 3 output explicitly.
3. Run all cells with the original settings. The notebook writes `pilot4/summary.json` and `pilot4/openings.json` in the working directory. The summary includes the checkpoint hashes, per-opponent and per-checkpoint comparisons, and primary estimates. The detailed report includes paired differences in opening order. Neither file includes model weights.

The [Pilot 4 generator](../simulator/pilot4_notebook.py) shares the [notebook builder](../simulator/selfplay_notebook.py) with Pilot 3. The training notebook's generated content is unchanged. Pilot 4 reads the attached output on Kaggle and writes only evaluation reports. Keep the input checkpoints and raw reports private.

## Verify the evaluation

Check that `summary.json` reports the `hog-ppo-evaluation.v1` schema, 4,800 games, 100 pairs and three distinct checkpoint hashes. Each of the 12 checkpoint and opponent combinations should have 200 games per variant. The score is `(wins + 0.5 * draws) / games`. Compare the primary result with the mean of the Economist and Adaptive scores. For a paired interval, retain the original opening order in `openings.json` and average within each opening before resampling.

Run `python -B check.py` with the [project dependencies](../README.md#run-the-offline-checks-and-demo), NumPy and PyTorch installed. Pilot 4 adds ten tests.

| Suite | Checks |
| --- | --- |
| [Challengers](../tests/evaluation/test_challengers.py) | Legal moves, hidden-information boundaries, finishing damage, defense and match-local memory |
| [Paired matches](../tests/evaluation/test_paired.py) | Seat swaps, opponent resets, zero differences for identical policies, draw scoring, signed HP margins and intervals |
| [Pilot 4 notebook](../tests/evaluation/test_pilot4.py) | Actor isolation, paired aggregation, input validation, checkpoint rotation and a portable run with temporary synthetic weights |
