# Milestone 3 · Hog 2.6 pretraining on Kaggle

**Start with a private demo.** No recorded gameplay, OpenRouter key or other inference service is needed. This workflow learns a player's next card, gap between plays and placement when available. It does not control the practice bot or estimate a human win rate.

## Run the portable notebook

1. From the project root run `python -B -m data_pipeline.hog_notebook`. This builds `local_data/CR-Vision-Hog-Kaggle.ipynb` from project code. Only the notebook is needed on the PC. The builder uses the Python standard library and never scans your media.
2. Open [Kaggle Code](https://www.kaggle.com/code) in your signed-in browser. Create a private notebook, import that file and keep its visibility private. Leave Internet off for the first run. CPU is sufficient for the demo. PyTorch uses CUDA automatically if available.
3. Keep `SOURCE = "demo"` and run all cells. Expect 40 generated matches before splitting, a validation report and a successful checkpoint reload. This checks the pipeline. The synthetic labels are deliberately simple and the scores do not measure gameplay.
4. Before changing sources, start a fresh session. Review the [source audit](pretraining-sources.md). For non-demo data, record the owner, revision or attachment version, usage basis, cloud permission and intended outputs privately. Set `PERMISSION_REF` to a non-sensitive reference to that decision. Set `CLOUD_APPROVED = True` only when that processing is permitted. Set `TRAINING_APPROVED = True` only for an approved training source. A flag cannot grant rights.
5. Review the summary, skipped matches, observed labels and validation metrics before saving a private version. Inspect the output folder for leftovers before sharing anything. The notebook never pushes to GitHub or the live game.

### Pick one source

| SOURCE | Input | Result |
| --- | --- | --- |
| `demo` | Generated, offline | Exercises all three learning targets |
| `catalog` | Internet, public release metadata | Compares the two candidate release IDs with the audited revisions. No files or training. |
| `videos` | Private video dataset under `ATTACHMENT` | Quality and duplicate inventory in memory |
| `alpha` | Internet, approved AlphaClash index | Exact Hog sides in `candidates`. No MP4 retrieval or training. |
| `replays` | Private, reviewed JSONL dataset under `ATTACHMENT` | Training on available labels |
| `il` | [IL_Replay_1115 pilot on hold](pretraining-sources.md#il_replay_1115--pilot-on-hold) | Keep disabled pending upstream permission and a 10–25 match limit. |

### Keep videos off the PC

Upload recordings directly from the device holding them to a **private** [Kaggle dataset](https://www.kaggle.com/datasets). Check audio, notifications and usernames before uploading. Attach the approved dataset to the notebook using its Input panel. Set `ATTACHMENT` to that dataset's directory under `/kaggle/input`. The local dashboard's **Save local copy** and **Record screen** write to this PC, so skip those controls for this route. Any existing local copies remain unchanged.

For `videos`, the notebook reads MP4, MOV, WebM and OGV files in place. It hashes each file, skips byte-identical copies and rejects empty files or failed decode checks. It probes the first frame and, where possible, the last frame. Check `video_report["summary"]`, then inspect `video_report["accepted"]` and `video_report["rejected"]` privately. A missing last-frame check or unknown duration needs review. A successful probe cannot detect every corrupt frame or alternate encode. Only summary counts are printed. A fresh run rebuilds the inventory without modifying the source dataset.

This is video triage. It does not convert footage into verified actions. The [Vision Studio workflow](../vision/README.md) still uses a local recording for calibration and human confirmation. The cloud-only trainer accepts structured plays. Keep personal videos out of the initial Hog training set.

### Replay ingestion and cleanup

The [input module](../data_pipeline/hog_cloud.py) pins the two online sources. For IL it checks the 64-file checksum listing, verifies each Parquet shard in temporary storage and reads batches of selected columns. It filters the replay table before retaining matching action rows. A full run can transfer the entire release to the Kaggle worker. Only selected matches remain in memory for the join. A checksum, schema or event count mismatch stops the run. Restart the session after a failed fetch. Review new revisions before changing the pins.

The [converter](../data_pipeline/hog.py) requires the full set of Hog Rider, Fireball, Musketeer, Cannon, Ice Spirit, Skeletons, Ice Golem and The Log. It tolerates capitalization, hyphens and underscores. Substitutions and variant suffixes such as `-ev1` or `-hero` fail the exact filter. Even a 2.6 average cost is insufficient. An empty result may reflect card variants. Inspect coverage before considering a separate variant cohort.

IL joins on `replay_tag`, orders actions by `source_index`, uses 50 ms per tick and excludes ability activations. Original hand, draw, elixir and player-relative coordinate calibration are unavailable or unverified. Those fields stay null. A history-only model can choose an unavailable card. No release has been cleared or trained here.

### Authorized JSONL format

Use one complete battle per line, with two eight-card lists and ordered card plays. Example of a single generated record (more matches are needed for training):

```json
{"schema":"hog-replay.v1","match_id":"game-01","duplicate_id":"group-a","decks":{"player0":["Hog Rider","Fireball","Musketeer","Cannon","Ice Spirit","Skeletons","Ice Golem","The Log"],"player1":["Hog Rider","Fireball","Musketeer","Cannon","Ice Spirit","Skeletons","Ice Golem","Arrows"]},"events":[{"player":"player0","t_ms":1400,"card":"Cannon","obs_ms":1320,"hand":["Skeletons","Cannon","Hog Rider","Ice Spirit"],"next_card":"The Log","elixir":5,"x":0.5,"y":0.4},{"player":"player0","t_ms":4400,"card":"Ice Spirit"}]}
```

- Give each record a unique `match_id`. Provide a shared `duplicate_id` for different edits of the same battle. Put the preferred version first. Leave out personal identifiers.
- Times are nonnegative integer milliseconds from the same origin. If providing a hand, draw or elixir, supply `obs_ms` strictly before that play and after the player's previous play. Costs must be affordable where known. Omit unreadable labels. Never infer the hand from a future draw.
- Include both placement coordinates or neither. Use [0, 1] on both axes with (0, 0) at the player's own lower left and y increasing toward the opposing towers. The learner predicts continuous coordinates without a tile legality check.

### Evaluation and outputs

The first unique example sequence and duplicate group are retained. Repeated match IDs fail validation. SHA-256 of the case-folded group ID (default match ID) selects a stable split using the first eight hex digits modulo ten. Bucket 0 stays locked, bucket 1 is validation and the rest train. Both perspectives stay together. Test examples stay out of the trainer. This is a match split. Anonymous data cannot support an unseen-player claim.

At least two distinct cards must occur as training targets and validation needs at least one play. A player's last four cards are the only history. Gap prediction uses history alone. Card and placement prediction can also use the pre-play hand, next draw and elixir. Known card constraints mask illegal choices. The notebook compares top-1 card accuracy against training frequency and mean absolute gap and coordinate errors against training medians. Missing tasks are unscored. Inspect label counts alongside accuracy.

Training rows are written to Kaggle temporary storage and discarded after tensor construction. Private outputs under `/kaggle/working/demo` or `/kaggle/working/hog` are `hog-model.npz`, `hog-metrics.json` and `run-summary.json`. Save the version to keep these on Kaggle. Use only the trained outputs listed in the numeric checkpoint. The run summary contains a hash of the permission reference, counts and source revision when pinned. Retain the matching evidence separately. Re-running in one session replaces outputs at those paths.

### Version 2 validation

Both private Kaggle runs used three CPU epochs with Internet disabled and identical generated splits. Training used 240 plays from 30 matches. Validation used 24 plays from three matches, including 21 inter-play intervals. Seven test matches stayed locked.

| Held-out synthetic metric | Version 1 | Version 2 | Frequency or median baseline |
| --- | ---: | ---: | ---: |
| Card accuracy | 100% | 100% | 62.5% |
| Mean absolute gap error (seconds) | 4.75690 | 0.00219 | 0.01533 |
| Mean absolute coordinate error (normalized) | 0.31684 | 0.02396 | 0.31667 |

The demo repeats one x coordinate within a match, advances y regularly and uses a constant interval per match. These patterns explain why previous observations are so predictive. The scores measure pipeline behavior only. No real gameplay entered either run.

The Kaggle validation recovered eight JSONL plays and one exact Hog match from two generated Parquet matches. It recovered two ordered card plays 1,100 ms apart and rejected a mismatched tag. The checkpoint reloaded successfully. All 76 local automated tests passed.

The [notebook builder](../data_pipeline/hog_notebook.py) combines the trainer, converter, cloud utilities and [video checks](../data_pipeline/hog_video.py). The generated notebook, account settings, training inputs and outputs stay outside Git. After confirming source permissions, validate a small real sample against manual observations before scaling up.

Demo mode exercises both import paths before training. It writes generated JSONL and two small Parquet tables to temporary storage, filters out a different deck, sorts shuffled action rows, ignores an ability and verifies that mismatched tags fail. Inspect `import_validation` in the run summary. The fixtures are independent of the 40 demo matches used for fitting and evaluation. Passing them checks the documented format. Real-source compatibility remains unmeasured.

The converter carries forward only the same player's previous gap and placement, resetting at every match. Timing and each placement axis start from training medians. Where previous values plus a typical change reduce training error, that estimate becomes the starting point. Neural corrections scale with the median absolute remaining error. A zero scale keeps the calibrated estimate. This benefits the demo's regular spacing and repeated movement. Compare against baselines again on varied, authorized examples before drawing gameplay conclusions. The v2 loader requires a `hog-policy.v2` checkpoint. Use the version 1 notebook for older weights.

### Developer verification

The [standalone trainer](../kaggle/hog_pretrain.ipynb) expects one prepared `hog-pretrain.v1` folder with `hog-manifest.json`, `train.jsonl` and `validation.jsonl`. Use the generated notebook above for cloud ingestion. The original [multi-deck notebook](../data_pipeline/KAGGLE.md) continues to read the earlier card-choice CSV formats.

For full offline testing install the [base dependencies](../README.md#run-the-offline-checks-and-demo) plus PyTorch and PyArrow in the test environment. Run `python -B check.py` there. The tests generate tiny temporary inputs, exercise Parquet joins, permission gates, splits, label masking, training and checkpoint reload. OpenCV is used by the Kaggle video path. The unit test mocks its decoder. Optional dependencies are unnecessary for generating the notebook.
