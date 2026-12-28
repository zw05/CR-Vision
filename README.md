# LaneLab

**Can an agent learn when to defend?** An opponent rushes the left lane. You have four energy. Do you spend three on a guard, send a runner down the open right lane for two, or wait?

LaneLab is a reinforcement learning experiment in an original two-lane strategy simulator inspired by Clash Royale. The planned demo will replay the same opening with an untrained agent and a trained one. Pause at the first decision to compare their moves, energy use and damage taken over the next ten seconds.

**Status** — Planning. This repository currently contains the project design and roadmap. The simulator, training code and model checkpoints are still to come.

## Simulation rules

| Element | First version |
| --- | --- |
| Objective | Destroy the opposing base. After 90 seconds, the base with more health wins. Equal health or simultaneous destruction is a draw. |
| Energy | Start with 4, recover 1 every 2 seconds and hold up to 8. |
| Units | A runner costs 2, a guard costs 3 and a ranged unit costs 4. Units stay in their assigned lane. |
| Decisions | Every second, wait or deploy one of the three units in either lane. Both players choose simultaneously. |
| Visibility | Each player sees the clock, both bases, visible units and their own energy. Enemy energy stays hidden. |
| Reward | Win +1, draw 0, loss −1. The agent earns no extra points for attacking or defending. |

## Training and playback

1. **Establish a baseline.** Start with a random opponent and a scripted opponent that rushes one lane.
2. **Train from experience.** Use Proximal Policy Optimization (PPO) to update a small neural network after batches of decisions. Mask unaffordable moves and always allow waiting.
3. **Introduce self-play.** Save a checkpoint every 10,000 decisions. Mix scripted matches with games against frozen versions of earlier agents.
4. **Watch the changes.** Run training without graphics. A separate viewer will load a saved model between exhibition matches so playback can run at human speed while training continues.

## Data collection

The simulator will generate the training data. No game account or API key is needed for the first experiment. All automated play stays inside LaneLab.

- **Simulated matches** — Log the seed, rules version, model and opponent IDs, observations, legal moves, actions, rewards and end flags. Store selected decision logs as JSON Lines and match summaries in SQLite.
- **Recorded games** — Review 10–20 personal recordings. Label the first threat, lane, available energy, response and delay. Translate recurring openings into practice scenarios. Split by source match before creating mirrored variations so a single game cannot appear in both training and testing.
- **Optional battle summaries** — Use the [Clash Royale API](https://developer.clashroyale.com/) to study decks and results. The public battle log lacks the complete [timeline of card placements](https://discuss.royaleapi.com/t/question-regarding-the-better-replay-interfaces-api/48611).

## How to measure progress

Compare the untrained and final agents on the same 100 unseen starting situations per opponent, split evenly between sides. Test against the random bot, the rush bot and a defensive bot held out of training. Report wins, draws and losses separately for each opponent.

**First target** — Win at least 60 of 100 games against the rush bot and improve by at least 10 percentage points over the untrained agent. Repeat promising runs with three training seeds. These are experimental targets. No results have been recorded yet.

## Eight-week roadmap

| Week | Milestone | Completion check |
| --- | --- | --- |
| 1 | Build a one-lane Python simulation | The same seed and actions reproduce the same match. |
| 2 | Add two lanes, unit roles and energy | 100 scripted matches finish without rule violations. |
| 3 | Add a Gymnasium environment and scripted bots | A saved action log reproduces the final state. |
| 4 | Train with PyTorch and SB3-Contrib's MaskablePPO | Save and reload a model after a 50,000-decision pilot. |
| 5 | Add replay-inspired scenarios and TensorBoard metrics | Compare runs with and without these scenarios at equal training budgets. |
| 6 | Introduce self-play | Check performance against earlier models and the original bots. |
| 7 | Build the Pygame viewer | Pause, change speed and compare checkpoints on the same opening. |
| 8 | Evaluate the final model | Report held-out results and include a replay of a failed defense. |

## References

- [Gymnasium guide to custom environments](https://gymnasium.farama.org/introduction/create_custom_env/)
- [MaskablePPO training and evaluation](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html)
- [Playing Non-Embedded Card-Based Games with Reinforcement Learning](https://arxiv.org/abs/2504.04783)
