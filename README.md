# CR-Vision

CR-Vision studies how players choose **what to play, where to place it and when to wait**. The first research question is whether recent card history helps predict a 2.6 Hog Cycle player's next move better than a single snapshot of the arena.

**Current status** — The browser dashboard runs an original practice match and supports manual review of recordings or a shared window. Both practice opponents follow scripted rules. Model training, automated video analysis and recommendations are future work.

## Run the dashboard

Download [index.html](index.html) and open it in a modern browser. The page has no external dependencies. For local screen sharing, use a desktop browser that supports screen capture on localhost.

```sh
git clone https://github.com/zw05/CR-Vision.git
cd CR-Vision
python -m http.server 8000 --bind 127.0.0.1
```

Open [the local dashboard](http://127.0.0.1:8000/). To check the simulation with Node.js, run `node test.cjs`.

### Simulation

Watch Azure and Ember play the same 90-second scenario. Switch players to see the hand, next draw and available elixir. Pause, restart, change speed or export the play log as JSON. The chart shows both players' elixir for spectator analysis. Bots choose simultaneously using their own hand, resources and visible threats.

Each side starts with five elixir, caps at ten and draws from eight cards. Playing one of four available cards moves it to the back of the queue. The practice deck includes ranged units, a stationary defense and an area attack. The two routes, fictional units and compressed clock are independent practice rules. Performance here does not establish skill in Clash Royale.

### Gameplay review

1. Select **Gameplay review** and open a recording you have permission to analyze. **Watch live screen** also works with a gameplay window you select in the browser. Sharing requires your permission and starts without audio.
2. Pause a recording at a decision. Label the player, action, placement and visible elixir. Use **Unknown** for missing information. Card suggestions cover the classic 2.6 Hog Cycle deck. Other cards can be typed directly.
3. Select **Mark current time**. Select a recording marker to revisit it. Live markers use elapsed stream time and cannot rewind a stream.
4. **Export JSON** before leaving. The browser keeps markers in memory. The page sends no video or annotations to a server, records no screen footage and never controls a game client.

## Data flow

### What the dashboard exports today

Both paths run locally in the browser. Only **Export JSON** writes a file. The recording and shared screen stay on the device.

```mermaid
flowchart TD
    A[Local recording] --> C[Gameplay review]
    B[Shared window] --> C
    C --> D[Timestamped manual markers]
    D -->|Export JSON| E["Review file · annotations"]
    F[Two scripted bots] --> G[Practice simulation]
    G --> H[Elixir chart and play log]
    G -->|Export JSON| I["Practice file · plays"]
```

For example, a marker can say that the player placed Cannon in the center at 12.4 seconds with five elixir. It leaves out the other cards in hand. That missing context matters when asking what else the player could have done.

### Planned replay analysis and imitation learning

The importer will convert 12.4 seconds to `t_ms = 12400`. Before training, each marker needs a verified view of the game just before the action. The observed action is the prediction target. Only information visible before that action goes into the model.

```mermaid
flowchart TD
    A[Review JSON and match ID] --> B[Validate and normalize markers]
    B --> C{Training use approved?}
    C -->|No or unknown| D[Exclude from training]
    C -->|Yes| E[Split by match before making clips]
    E --> F[Pair markers with pre-play observations]
    F -->|Missing context| G[Flag for review]
    F -->|Training split| H[Fit snapshot model]
    F -->|Training split| I[Fit model with action history]
    H --> J[Compare on the same held-out matches]
    I --> J
    F -->|Test split| J
```

The comparison tests whether memory improves card choice, timing and placement. Report each measure only when the replay contains reliable labels.

### Planned self-play and model viewer

Practice matches have their own rules and card names. Keep their logs separate from human examples. An imitation model can initialize a practice agent only after its observations and actions have a tested mapping.

```mermaid
flowchart TD
    A[Practice simulator] -->|Visible state and legal moves| B[Learning agent]
    B -->|Chosen move| A
    C[Frozen opponent] -->|Opponent move| A
    A -->|Transitions and rewards| D[PPO training updates]
    D -->|Updated policy| B
    D -->|Save weights| E[Model checkpoints]
    E -->|Earlier version| C
    E -->|Selected models| F[Exhibition match]
    F -->|Ordered events| G[FastAPI stream]
    G --> H[React match viewer]
```

The viewer will replay the same opening with two saved models. Training can continue independently while the viewer shows each decision and its outcome.

## Dataset and attribution

CR-Vision references [wty-yy’s Clash Royale Replay Dataset](https://github.com/wty-yy/Clash-Royale-Replay-Dataset/tree/master/fast_hog_2.6) for the 2.6 Hog Cycle study. The [maintainer’s usage note](https://github.com/wty-yy/Clash-Royale-Replay-Dataset/issues/2#issuecomment-7938935497) credits gameplay creators including OYASSU and lan77 and describes these features as shared for personal or academic research reference only. The note does not explicitly grant permission to train on or redistribute the Hog files.

Related work · [KataCR](https://github.com/wty-yy/KataCR) · [Research paper](https://arxiv.org/abs/2504.04783)

## Research plan

Verify usage rights, format, game version, player perspective and label quality before importing data. Keep raw recordings, personal identifiers and credentials outside this public repository.

- **Audit the data.** Check a small sample by hand before automating label extraction. Preserve documented skill groups separately. Keep missing ranks unknown. Split by source match, and by player where possible, before generating clips.
- **Predict human decisions.** Start with a legal-card frequency baseline. Train a PyTorch imitation model on the visible hand, elixir, next draw, clock and board. Add recent actions and compare on the same held-out games. Score card choice, timing and placement separately. Include waits so the model can learn to hold elixir.
- **Track uncertainty.** Estimate enemy elixir, rotation and likely next actions from observed plays. Keep true opponent state and future frames out of model inputs. Report confidence and compare with a model that has no history.
- **Test autonomous play.** Define a mapping between the training observations and the practice environment before attempting transfer. Use Gymnasium and masked PPO for self-play against frozen checkpoints. Evaluate on unseen opponents, then compare saved agents in the dashboard.
- **Review decisions.** Build an offline replay report showing plausible alternatives and uncertainty. A prediction of a popular move alone says little about whether it would have won the match.

## Proposed schedule

| Weeks | Deliverable | Check |
| --- | --- | --- |
| 1–3 | Dataset audit and import | Trace every example to a source match and flag missing labels. |
| 4–6 | Decision dataset and baseline | Verify no shared matches across splits and measure legal-card accuracy. |
| 7–10 | Imitation and memory | Compare snapshot and history models by skill group. |
| 11–14 | Opponent estimates and replay analysis | Inspect errors in elixir, placement and timing. |
| 15–19 | Detailed practice combat and self-play | Compare early and late checkpoints on the same starts. |
| 20–24 | Model viewer and evaluation | Show the chosen action, alternatives, outcome and a failed defense. |

Use a local CPU for the dashboard and small tests. For short training runs try [Google Colab](https://research.google.com/colaboratory/faq.html). Save model weights, optimizer state, data split, random seeds and training step to persistent storage so an interrupted run can resume. A FastAPI service and React viewer can follow once there is a model to stream. Advanced mechanics, deck construction and matchup analysis come later.

Related reading · [Offline learning from recorded games](https://arxiv.org/abs/2504.04783) · [Elixir phases](https://support.supercell.com/clash-royale/en/articles/elixir.html) · [Four-card rotation](https://royaleapi.com/blog/four-card-cycle)
