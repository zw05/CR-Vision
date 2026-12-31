# CR-Vision

**Project goal** — I want to play against a bot that can beat me in roughly **70–80% of our matches**.

CR-Vision studies how players choose **what to play, where to place it and when to wait**. Review your own eight-card decks alongside Hog 2.6 and train one card-choice model across them. The synthetic Hog benchmark remains a fixed point of comparison.

- [Milestone 1 · Multi-deck gameplay review and Kaggle training](https://github.com/zw05/CR-Vision/milestone/1)
- [Milestone 2 · Computer vision for multi-deck gameplay](https://github.com/zw05/CR-Vision/milestone/2) · Synthetic video checks pass. [Real-match validation](vision/README.md#validate-on-real-matches) is pending.
- [Milestone 3 · Hog 2.6 pretraining on Kaggle](https://github.com/zw05/CR-Vision/milestone/3) · [Version 2 results and setup](docs/hog-pretraining.md) · [Source permission audit](docs/pretraining-sources.md)
- [Milestone 4 · Hog 2.6 self-play simulator](https://github.com/zw05/CR-Vision/milestone/4) · [Pilot 3 training](docs/hog-selfplay.md#pilot-3-results) · [Pilot 4 evaluation](docs/hog-pilot4.md#kaggle-results) · [Pilot 5 results](docs/hog-pilot5.md#kaggle-results) · [Pilot 6 reward experiment](docs/hog-pilot6.md#kaggle-results) · [Pilot 7 selective defense](docs/hog-pilot7.md#kaggle-results) · [Pilot 8 waiting decisions](docs/hog-pilot8.md#kaggle-results)

In Pilot 8, tactical rules scored 50.50% against two fresh opponents, Sentry and Riposte. Selective defense scored 36.33% and the new waiting rule scored 37.88%. The gain was uncertain and the waiting rule lost ground on familiar opponents. Pilot 7 defense remains the learned candidate. Draws count half.

The dashboard runs human and scripted matches and saves opt-in gameplay recordings locally. [Vision Studio](vision/README.md) scans saved videos for visible cards, elixir and likely plays after calibration. Review the proposed actions, then [prepare confirmed examples for Kaggle](data_pipeline/KAGGLE.md). A separate [Hog 2.6 self-play pilot](docs/hog-selfplay.md) trains a policy from scratch in a synthetic two-lane arena. The dashboard opponent remains scripted.

## Quick start

The dashboard and local server need Python 3.10+ and a modern browser. For video extraction, use Python 3.12 as tested below. Run the commands from PowerShell.

```powershell
git clone --branch integration/wave-1 https://github.com/zw05/CR-Vision.git
Set-Location CR-Vision
python -B local_server.py
```

Visit [the dashboard](http://127.0.0.1:8011/) and choose **Play vs bot** or **Gameplay review**. The server runs until you press Ctrl+C. If you already have the project, run just the last command from its root.

To start collecting footage, choose the deck, open one match and click **Save local copy**. Wait for **Saved** before switching matches. You can import before installing the vision tools. For your first scan, follow the [Windows setup and calibration steps](vision/README.md#calibrate-a-deck). Reuse the profile for the same deck and screen layout.

| Task | Guide |
| --- | --- |
| Understand the server, file formats and recovery steps | [Local operations](docs/operations.md) |
| Inspect an exported decision | [Import validation](data_pipeline/README.md) |
| Prepare a recording for training | [Calibrate, scan and review](vision/README.md) |
| Build a dataset and train the first classifier | [Kaggle guide](data_pipeline/KAGGLE.md) · [Starter notebook](kaggle/card_choice.ipynb) |
| Keep new videos and replay data off this PC | [Private Kaggle workflow](docs/hog-pretraining.md) |
| Train and evaluate without gameplay data | [Hog 2.6 self-play on Kaggle](docs/hog-selfplay.md) |
| Measure what PPO adds to tactical rules | [Pilot 4 paired evaluation](docs/hog-pilot4.md) |
| Investigate seed 2026 and train against frozen opponents | [Pilot 5 diagnosis and training](docs/hog-pilot5.md) |
| Replay PPO decisions and test a new reward against unfamiliar opponents | [Pilot 6 reward experiment](docs/hog-pilot6.md) |
| Compare selective defense and high-elixir spending on frozen checkpoints | [Pilot 7 evaluation](docs/hog-pilot7.md) |
| Measure when spending changes the next defensive hand | [Pilot 8 evaluation](docs/hog-pilot8.md) |
| Reproduce the demo or test browser behavior | [Practice engine](simulator/README.md) · [Browser checks](web/QA.md) |
| Check data provenance and usage restrictions | [Source audit](research/audit/audit.md) |

## How I'll measure progress

The main measure is the bot's win rate against me. Card prediction accuracy and wins against scripted opponents are separate research metrics.

For a first evaluation, I'll play 50 matches against one fixed bot version under consistent rules. I'll vary the openings, give both sides the same access to visible information, and record wins, losses and draws. The bot's win rate is its wins divided by all completed matches, including draws. The target is 35–40 bot wins in 50 matches. I'll repeat the evaluation with fresh matches to see whether the result holds.

## Run the offline checks and demo

For all tests, install Node.js 20+ and PowerShell 7.4+ (`pwsh`). In a second terminal at the project root, set up the Windows Python environment once. The installation downloads [PyAV, Pillow and NumPy](vision/requirements.txt) for video processing and scikit-learn for the notebook test. The checks and demo run offline.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r vision/requirements.txt scikit-learn
.\.venv\Scripts\python.exe -B check.py
.\.venv\Scripts\python.exe -B -m evaluation.benchmark
```

`check.py` runs the smoke test, all unit suites and both imports, validates 44 rows and compares ordered results with the extracted examples when present. The video and notebook tests skip when their respective dependencies are absent. Install PyTorch to include the [self-play training tests](docs/hog-selfplay.md). Browser checks are separate. The benchmark writes `local_data/metrics.json` using only [synthetic decisions](evaluation/synthetic.json).

Follow the [labeling guide](vision/README.md) to pair a player marker with a frame. The importer always leaves training eligibility false. The demo uses one labeled snapshot per fabricated match. The [fixed manifest](evaluation/splits.json) assigns whole matches before observations are built. Known player and duplicate IDs must stay together. Keep m10 and m11 locked for future testing.

For m6, Hog Rider leads the training counts with three plays but costs four elixir. Only three are available. Cannon and Ice Spirit each occurred once, so the leftmost affordable tied card, Cannon, wins. The next draw is never selectable. The report counts scored validation examples by synthetic skill label. Wait is excluded from card accuracy. Timing and coordinates lack labels. This demo checks the pipeline and cannot measure human prediction quality.

## Run the dashboard

Use the [quick start](#quick-start) for local collection. The loopback server serves only the dashboard and API. Avoid serving the entire project directory, which also contains private data. Opening [index.html](index.html) directly still supports playback and manual JSON downloads.

### Play against Ember

Choose **Play vs bot**, then **Play**. You control Azure. Select North or South and click an affordable card to deploy it. Wait to recharge elixir. Each play starts a two-second cooldown. **Restart** reshuffles both decks and pauses the new match. **Watch bots** returns to the scripted simulation.

Use the same browser profile and local URL (including port) throughout a series. Browser storage holds the bot version, both opening orders, bot side and outcome for each finished match. Clearing site data clears this record. Restarts and spectator games do not count. For the first 50 completed matches against scripted Ember v1, the 70–80% target means 35–40 bot wins, including draws in the denominator.

### Simulation

Watch Azure and Ember play the same 90-second scenario. Switch players to see the hand, next draw and available elixir. Pause, restart, change speed or export the play log as JSON. The chart shows both players' elixir for spectator analysis. Bots choose simultaneously using their own hand, resources and visible threats.

Each side starts with five elixir, caps at ten and draws from eight cards. Playing one of four available cards moves it to the back of the queue. The practice deck includes ranged units, a stationary defense and an area attack. The two routes, fictional units and compressed clock are independent practice rules. Performance here does not establish skill in Clash Royale.

### Gameplay review

**Choose your deck.** In **Gameplay review**, keep **Hog 2.6** or choose **Create deck**. Give the preset a local name, enter eight distinct card names and their elixir costs, then select **Use deck**. Pick **Variable** for a card whose cost changes in play. Card suggestions follow the selected deck. You can still enter opponent actions freely.

Presets are reusable in this browser. The selection carries over when you open another clip in the same tab. A fresh page starts on Hog 2.6. Changing the deck while reviewing a saved clip updates that session after confirmation. For a different match, open its video first, then check the deck before saving. The [Kaggle guide](data_pipeline/KAGGLE.md) covers mixed decks and migrating older annotations. The practice arena retains its own fictional cards.

1. Select **Gameplay review**. Use **Open video** for playback and **Save local copy** to archive the original file, including any audio. The server accepts MP4, WebM, MOV and Ogg video up to 2 GiB. Playback depends on browser codec support.
2. For a shared window, **Watch live screen** only previews it. **Record screen** captures the selected window without audio. Choose only content you have permission to save. Use **Stop sharing** and wait for **Saved**. The browser buffers the clip until recording stops or reaches about 256 MiB. Closing the page early can lose footage.
3. Save one match per clip. For automatic recognition, leave the four cards, next draw and elixir track visible. After **Saved**, launch [Vision.cmd](Vision.cmd) and follow the [calibration guide](vision/README.md). No manual timestamps are required. For manual review, mark each decision at its action time and check live markers against the replay.
4. For saved sessions, note the ID. Marker edits autosave under that ID. Wait for the save confirmation or use **Retry save**. Opening another file starts a fresh session. For view-only sessions, **Export JSON** preserves markers before you leave.

## Data flow

### What the dashboard exports today

The local server creates folders on first use under `local_data/`. Keep this directory private. Data persists until you remove it. The server does not list or serve stored files. Browser downloads still go to your download location.

| Folder | Contents |
| --- | --- |
| `recordings/` | Original file copies named with the session ID |
| `live_sessions/` | Saved screen captures |
| `annotations/` | One editable marker JSON per saved session, up to 2 MiB per request |
| `extracted_frames/` | Per-session PNGs, timing manifest, video digest and manual labels |
| `vision_profiles/` | Per-deck layout, meter colors and private card reference crops |
| `vision_runs/` | Separate scan results, review images and explicitly confirmed labels |
| `match_results/` | One JSON per newly completed human game while connected. Browser totals remain separate and previous results are not backfilled. |

```mermaid
flowchart TD
    A[Local recording] --> C[Gameplay review]
    B[Shared window] --> C
    C --> D[Timestamped manual markers]
    C --> O[Saved match with deck]
    O --> P[Calibrated HUD scan]
    P --> Q[Confirm individual plays]
    Q --> L[Local training and validation ZIP]
    D -->|Save locally| E[Video and annotations]
    E --> J[Extract pre-play frames]
    J --> K[Manual labels and review]
    K --> L
    M[Human vs Ember] --> N[Browser record and local result files]
    F[Two scripted bots] --> G[Practice simulation]
    G --> H[Elixir chart and play log]
    G -->|Export JSON| I["Practice file · plays"]
```

For example, a marker can say that the player placed Cannon in the center at 12.4 seconds with five elixir. It leaves out the other cards in hand. That missing context matters when asking what else the player could have done.

### Planned replay analysis and imitation learning

The importer converts 12.4 seconds to `t_ms = 12400`. Before training, each marker needs a verified view of the game just before the action. The observed action is the prediction target. Only information visible before that action goes into the model.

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

### Self-play and the planned model viewer

The [self-play pilot](docs/hog-selfplay.md) combines hand-written tactical scores with a learned adjustment. [Pilot 5](docs/hog-pilot5.md#training-design) replaces a quarter of the training schedule with matches against saved Pilot 3 policies and compares both schedules on fresh openings. The diagram below shows how checkpoints fit into the planned viewer. The browser practice engine has its own rules and card names. Keep its logs separate from human examples. An imitation model needs a tested mapping of observations and actions before it can initialize a practice agent.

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
- **Compare opponents.** Measure a saved bot against the scripted Ember baseline over fresh openings.

## Proposed schedule

| Weeks | Deliverable | Check |
| --- | --- | --- |
| 1–3 | Dataset audit and import | Trace every example to a source match and flag missing labels. |
| 4–6 | Decision dataset and baseline | Verify no shared matches across splits and measure legal-card accuracy. |
| 7–10 | Imitation and memory | Compare snapshot and history models by skill group. |
| 11–14 | Opponent estimates and replay analysis | Inspect errors in elixir, placement and timing. |
| 15–19 | Detailed practice combat and self-play | Compare early and late checkpoints on the same starts. |
| 20–24 | Model viewer and evaluation | Show the chosen action, alternatives, outcome and a failed defense. |

Use a local CPU for the dashboard and small tests. The next experiment uses the [Kaggle notebook](kaggle/card_choice.ipynb) with reviewed gameplay. Keep the exact dataset split and model parameters with the metrics for each run. A FastAPI service and React viewer can follow once there is a model to stream. Advanced mechanics, deck construction and matchup analysis come later.

Related reading · [Offline learning from recorded games](https://arxiv.org/abs/2504.04783) · [Elixir phases](https://support.supercell.com/clash-royale/en/articles/elixir.html) · [Four-card rotation](https://royaleapi.com/blog/four-card-cycle)
