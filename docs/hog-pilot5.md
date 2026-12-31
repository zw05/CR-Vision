# Pilot 5 · Elixir efficiency and frozen opponents

[Pilot 6](hog-pilot6.md) follows up on the gap between the efficient rules and PPO with decision replays, a revised reward and two unfamiliar evaluation opponents.

Pilot 5 investigates the [Pilot 4 regression](hog-pilot4.md#variation-across-trained-models) and tests a new spending policy at the existing budget. All games use the synthetic Hog 2.6 simulator. The dashboard, arena rules, legal moves and combat rewards are unchanged.

## Kaggle results

The new efficiency rules improved match outcomes. Adding frozen rivals to the training mix produced no clear further improvement. **Efficient rules alone scored highest** on the two familiar opponents. The scores below count a draw as half a win. Each trained variant combines three checkpoints on the same openings. The rules-only policy is deterministic and was evaluated once.

| Policy | Economist | Adaptive | Combined score | Wins / draws / losses |
| --- | ---: | ---: | ---: | ---: |
| Pilot 3 on fresh deals | 33.17% | 60.17% | 46.67% | 542 / 36 / 622 |
| Efficiency + PPO | 76.17% | 86.50% | 81.33% | 966 / 20 / 214 |
| Efficiency + PPO with frozen rivals | 76.75% | 83.50% | 80.13% | 946 / 31 / 223 |
| Efficient rules alone | 81.75% | 92.00% | 86.88% | 346 / 3 / 51 |

| Combined score difference | Percentage points | Paired 95% interval |
| --- | ---: | ---: |
| Efficiency + PPO minus Pilot 3 | +34.67 | +30.67 to +38.75 |
| Frozen training minus Efficiency + PPO | −1.21 | −3.83 to +1.50 |
| Frozen training minus Pilot 3 | +33.46 | +29.83 to +37.29 |
| Efficiency + PPO minus efficient rules | −5.54 | −9.38 to −1.67 |
| Frozen training minus efficient rules | −6.75 | −10.54 to −2.92 |

Most of the benefit was defensive. The efficiency update with PPO cut average damage taken from 59.21 to 45.53 per game while damage dealt stayed near 58. The frozen variant protected more HP per elixir than Pilot 3, but its offensive damage per elixir was nearly unchanged. The efficient rules alone won with lower damage output and stronger defense.

| Pooled efficiency measure | Pilot 3 | Efficiency + PPO | With frozen rivals | Rules alone |
| --- | ---: | ---: | ---: | ---: |
| Elixir spent per match | 49.40 | 48.79 | 49.18 | 49.93 |
| Damage dealt per elixir | 1.177 | 1.188 | 1.175 | 0.958 |
| Pressure blocked per elixir | 1.849 | 2.206 | 2.123 | 2.278 |
| Ticks below two elixir | 18.18% | 7.92% | 11.44% | 6.79% |
| Threats without an affordable defense | 3.91% | 1.72% | 3.29% | 1.51% |

### Seed 2026

On the **original** 200 Economist games, the old seed 2026 model reproduced its 20.25% score. The old rules scored 28.75% and seed 1026 scored 42.75%. Seed 2026 dealt more damage per elixir than 1026 (1.217 versus 1.163) but took 72.23 damage per game versus 59.74. It spent 24.36% of ticks below two elixir versus 18.76% and faced 6.63% of threats without an affordable block versus 3.88%.

| Replay intervention for seed 2026 | Score | Elixir spent per game | Damage taken per game |
| --- | ---: | ---: | ---: |
| Unchanged | 20.25% | 49.95 | 72.23 |
| Substitute the rules' choice only when cheaper | 60.00% | 49.87 | 61.02 |
| Substitute only when costlier | 13.00% | 50.28 | 72.62 |
| Substitute only at equal cost | 14.25% | 50.22 | 68.41 |

Choosing the cheaper option at disagreements improved the score by 39.75 points while changing total spending by just 0.08 elixir per game. This points to spending timing and which cards stayed available for defense. Cannon plays rose from 288 to 423 in the cheaper-choice replay. The test cannot attribute the improvement to Cannon alone.

On **fresh** Economist deals, seed 2026 rose from 19.25% to 74.25% with efficiency scoring and to 83.50% with frozen training. The frozen effect varied across seeds. Seed 26 fell from 85.50% to 70.00% and seed 1026 rose from 68.75% to 76.75%. Keep the efficient rules as a baseline and investigate PPO decisions that override a cheaper defense on new opponents before increasing training volume.

## Historical investigation

The [diagnostic runner](../simulator/diagnose.py) plays both seats against Economist on the original 100 deals (40000–40099). Before training, the full notebook checks that the three Pilot 3 checkpoints and rules-only policy reproduce their Pilot 4 scores.

Three additional replays of each seat test seed 2026. At every decision, compare its choice with the original tactical rules on the same observation. Replace a differing choice only when the rules would spend **less**, **more**, or **the same** elixir, depending on the test. A wait costs zero. Each test starts a new match, so a replacement can change later hands and responses. The effects are not additive and cannot isolate individual cards or explain why the optimizer produced these weights.

## Training design

The [Kaggle runner](../simulator/pilot5.py) loads the three original Pilot 3 models as fixed opponents. It starts two new policies from the same initialization for each seed (26, 1026 and 2026). Both get the same 512 training deals and 96 PPO updates per seed. Training starts from scratch. The old weights serve as opponents and comparison baselines.

| Variant | Self-play | Rush | Counter | Frozen | Games per seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot 3, already trained | 256 | 128 | 128 | 0 | 512 |
| Efficiency | 256 | 128 | 128 | 0 | 512 |
| Efficiency + frozen | 192 | 96 | 96 | 128 | 512 |

The [efficiency adjustment](../simulator/efficiency.py) charges 0.24 score per elixir and credits 0.08 per unit of pressure blocked per elixir. It gives up to 0.4 extra score to a one-cost play with reserve to spare. A minor block that leaves less than two elixir after regeneration receives an extra penalty unless the incoming pressure is lethal. The adjustment expires on the last tick. Waiting below ten remains legal.

The [trainer](../simulator/learning.py) rotates greedy frozen opponents across both seats and excludes rival actions from PPO. Each run with frozen opponents played 43 matches against checkpoint 26, 43 against 1026 and 42 against 2026. Each checkpoint played each seat either 21 or 22 times. The six new runs completed 576 optimizer updates in total.

### Implementation and compatibility

- `train(seed, games, strategic=True, efficient=True)` enables efficiency scoring. Pass `frozen` as a nonempty mapping from integer seeds to loaded policies to enable rotation. Earlier training calls keep their original defaults.
- The [shared loader](../simulator/pilot4.py) checks the Pilot 3 manifest, strategic flags and distinct checkpoints. The Pilot 5 runner reloads each new model and checks its flags, weights and actor update. It also verifies that the frozen parameters stayed unchanged.
- Checkpoints with efficiency scoring use `hog-selfplay.v4`. The loader preserves the behavior of versions 1–3. The Pilot 3 and Pilot 4 notebook generators include the scoring module so both remain self-contained.
- The [Pilot 5 notebook generator](../simulator/pilot5_notebook.py) embeds project source only. Keep the raw reports, checkpoints and generated notebook outside Git.

## Evaluation design

Both Economist and Adaptive remain outside the training mix. The fresh comparison covers openings 50000–50099 in both seats. Each of the three variants plays 400 games per training seed. The efficient tactical rules alone play another 400 games with the learned correction disabled. This gives 4,000 fresh games, separate from 1,400 historical diagnostic games and 3,072 new training games.

- Compare Efficiency with Pilot 3 to measure the change in scoring and its effect on learning under the same opponent schedule.
- Compare Efficiency + frozen with Efficiency to measure the effect of replacing a quarter of the training games with frozen opponents. This also changes the number of learner decisions, since only self-play supplies both seats.
- Compare the new learned policies with efficient rules alone to check what PPO adds. The same rules-only results are reused for all three seeds.

A win earns one point, a draw half and a loss zero. Paired score changes average seats, seeds and selected opponents within each opening before 5,000 bootstrap resamples of the 100 openings. Intervals describe opening variation for these fixed policies. The opponents are known from Pilot 4, so the comparison measures performance on fresh deals against familiar strategies.

Damage per elixir divides total opponent HP lost by total elixir spent. Blocked pressure per elixir counts only incoming damage stopped by a new play beyond pre-existing guard. Low reserve means starting a tick below two elixir. Unused elixir includes the terminal tick's refill. Overflow records regeneration lost to the cap. Spending less alone does not establish improved performance.

## Reproduce privately

Run `python -B -m simulator.pilot5_notebook` from the repository root. Upload the generated `local_data/CR-Vision-Hog-Pilot-5.ipynb` to a private Kaggle CPU notebook. Disable Internet and attach only version 3 of the Pilot 3 self-play notebook output. Keep the defaults to reproduce the run. The notebook reads the input in place.

| Output under `/kaggle/working/pilot5/` | Contents |
| --- | --- |
| `diagnosis.json` | Historical Economist results, card counts and resource totals |
| `summary.json` | Input checkpoint hashes, training schedules, fresh results and paired contrasts |
| `openings.json` | Opening-level results for verification |
| `<seed>/<variant>/` | Reloadable `policy.npz` and `training.json` with update losses |

## Verification

Check `summary.json` for the `hog-pilot5.v1` schema and compare its three checkpoint hashes with Pilot 4. Verify 512 games and 96 updates per run. Use `openings.json` to recompute each paired contrast in opening order. The 400 efficient rules-only games supply the same comparison for every seed. Count them once in the game total.

Run `python -B check.py` with the [project dependencies](../README.md#run-the-offline-checks-and-demo), NumPy and PyTorch. Pilot 5 adds 12 tests.

| Suite | Checks |
| --- | --- |
| [Efficiency](../tests/evaluation/test_efficiency.py) | Spending, reserve protection, lane symmetry, lethal pressure and timeout |
| [Diagnostics](../tests/evaluation/test_diagnose.py) | Match scoring, elixir accounting and defense metrics across both seats |
| [Frozen opponents](../tests/evaluation/test_frozen.py) | Rotation, unchanged rival weights, learner-only updates and checkpoint compatibility |
| [Pilot 5 notebook](../tests/evaluation/test_pilot5.py) | Decision substitutions, separate evaluation openings and a portable training run using temporary weights |
