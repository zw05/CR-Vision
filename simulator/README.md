# CR-Vision practice engine regression checks

For the separate Python training environment, see [Hog 2.6 self-play and Kaggle results](../docs/hog-selfplay.md). The checks below cover the browser engine.

Run from the repository root with Node.js. No packages are required. Verified with Node 22.14.0.

```sh
node test.cjs
node simulator/trace.cjs
node tests/simulator/regression.test.cjs
```

The second command prints a new match to stdout. The third compares it with [reference.json](reference.json) from [3f5eba1](https://github.com/zw05/CR-Vision/commit/3f5eba11b4ffc9cb866b6a5963441d09f881285b). Keep this fixture fixed when debugging. Review any intentional rule changes before replacing it. The runner reads the trusted engine script in the local index.html directly so the regression checks exercise the dashboard's actual rules without a second implementation.

## Reference match

Azure wins after 900 ticks (90 seconds), with 706 HP against Ember's 596. There are 41 plays. The first is Azure's Anchor on North at 0.5 seconds. The last is Azure's Prism on South at 88.8 seconds. Each play records elapsed seconds, player, card, route, cost and rounded elixir before and after. The reference extends the dashboard's scripted-practice-v1 export with finalHP. It contains no human decisions. Use the unrounded engine state when validating resource legality.

## Checks and limitations

The eight test cases cover reset and final state, rejected plays, four-card rotation, the elixir cap and phase change, simultaneous lethal hits, timeout, hidden information in opening choices and replay consistency. For example, tick 600 still adds 1/28 elixir. Tick 601 adds 2/28.

Seeds 1–100 shuffle starting decks **in the test only**. Across 100 distinct pairs of ordered opening hands, the engine produced 87 unique play logs, 65 Azure wins, 21 Ember wins and 14 draws. Every replay matched. The bots use different priorities, so these counts cannot establish balance or trained model performance. Spectator mode has one fixed opening.

## Human matches

`start(true)` shuffles each eight-card order independently and records the two permutations as an opening ID. The dashboard starts paused at 1×. Azure chooses a card ID (0–7) and lane (0 North, 1 South). With no input Azure waits. `step(state, move)` checks readiness and selects Ember's move before resolving either play. The dashboard hides the spectator chart, team selector and full export. The simulator still holds both players' state locally.

The [dashboard tests](../tests/web/dashboard.cjs) cover the input loop and result accounting. See [local operations](../docs/operations.md) for the result format. The reference runner remains scripted. It reads the script marked `id="engine"` and records plays in resolution order, including ties in elapsed time. It omits waits and board snapshots.
