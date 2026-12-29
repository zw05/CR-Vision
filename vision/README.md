# Scan and review gameplay

This desktop workflow saves recordings on your computer. To keep footage off this PC, use the [Kaggle video inventory](../docs/hog-pretraining.md) from the device holding the recording. Cloud inventory checks file quality and duplicates. Desktop calibration and confirmation are separate.

**You can save videos before calibration.** Choose the deck under **Gameplay review**, then **Open video → Save local copy** or **Record screen → Stop sharing**. Wait for **Saved** and keep the session ID. Use one match per clip, a stable camera layout and the visible player's perspective. Make sure all four hand slots, the smaller next card and the full elixir track stay on screen. Recordings can have an empty marker list.

## Calibrate a deck

Use Python 3.12 with Tkinter on Windows. On a fresh installation, run `python -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r vision/requirements.txt` from the repository root. Double-click [Vision.cmd](../Vision.cmd) or run `.\.venv\Scripts\python.exe -B -m vision.studio`. The desktop tool reads local files directly. It works after the dashboard server stops.

1. Select the saved match. **Refresh** picks up new imports, newest first. Enter a time in seconds where the display is clear, several cards are visible and the elixir meter is partly full. Click **Go to seconds**. Use **Enlarge bottom 35%** for portrait footage.
2. Starting at **Slot 1**, drag around the inner artwork of each hand card from left to right. Use the same relative crop, excluding the elixir number, frame, text and overlays. The selector advances automatically. Draw around **Next** using the same proportions, then **Elixir** across the entire horizontal track including its unfilled side. Exclude the number and droplet. Card crops must be at least 8 × 8 source pixels and the meter at least 40 × 3.
3. For **Filled**, click inside a bright filled segment. For **Empty**, click inside the dark unfilled track. Avoid separators and highlights. Use colors from the same horizontal band.
4. Select a slot and the card actually shown in it. Press **Add reference**. Repeat at later times until all eight cards have clear examples. Multiple examples per card are supported, including the smaller next-draw artwork. **Undo last for card** removes the most recent example for the selected card. If a card never appears, use another recording with the same deck and layout.
5. Use **Read frame** at different times to check the readings. A question mark signals missing or ambiguous evidence. Adjust the regions or add better examples. **Scan match** processes the saved video at up to ten samples per second. Calibration saves automatically under `local_data/vision_profiles/<deck-id>.json`. This file contains artwork from your local footage. Keep it private.

The profile follows the deck, including its cost definitions. Regions scale with frame size. Recheck them after changing aspect ratio, letterboxing, device layout or game UI. Archive the profile before recalibrating for a different layout. For a held-out experiment, build profiles on training footage only and freeze them before scanning validation or test matches.

## Review detections

Each scan creates a new directory under `local_data/vision_runs/<session>/<run>/`. It preserves earlier scans and original dashboard markers.

- Select a run and a proposed play. Compare **Before** and **After**. Check that the proposed card left the stated slot, the old next draw replaced it, and spending is consistent with the visible meter. Verify all five card names and the pre-play elixir. The action time is an estimate.
- Choose **Confirm play** only for correct examples. A variable-cost card in hand prompts for all four costs in left-to-right order. **Next play** leaves an unconfirmed proposal out of training. To withdraw a confirmation, archive its numbered label (for example `1.json`) outside the run directory. The candidate and images remain available.
- **Copy review IDs** copies the match and run fields for the [Kaggle review list](../data_pipeline/KAGGLE.md#review-the-sessions). Export still requires match-level permission and review. Unconfirmed plays, later screenshots and raw readings stay local.

To scan several calibrated matches without opening the desktop tool, replace the two IDs below. Reopen the tool to review their results.

```powershell
.\.venv\Scripts\python.exe -B -m vision.scan "replace-with-first-id" "replace-with-second-id"
```

### What the detector measures

The card reader compares local reference crops using normalized luminance and color. It rejects low contrast, weak similarity and near ties. The meter reader estimates the left-to-right color boundary while masking ten-cell separators. The play detector requires two stable readings on each side, a single-slot rotation, an advancing next card and a compatible elixir change within a short window. It can miss fast successive plays, special rotations, effects or obscured cards. Scores express visual agreement, not a probability of correctness.

The tool does not infer placement, intent to wait, opponents' hands or separate ability uses.

### Scan files and timing

The [scanner](scan.py) uses video presentation timestamps in elapsed milliseconds. It samples one frame per available 100 ms interval. Missing frames can leave gaps. Each `vision.v1` run uses one-based proposal numbers.

| File | Contents and use |
| --- | --- |
| `samples.jsonl` | One reading per sampled frame. Inspect `hand`, `next_card` and `elixir` for missing values and reasons. |
| `manifest.json` | Video SHA-256, total samples, complete readings and proposed plays. Each play links `frame_ms` (before), `action_ms` (estimated transition) and `after_ms` (review evidence). |
| `annotations.json` | Generated player markers and the deck used for this run. Placement stays unknown. Later dashboard edits do not update this snapshot. |
| `1.png`, `1.after.png`, `1.candidate.json` | Evidence for the first proposal and the earlier reading. The after image is for review only. |
| `1.json` | Created by **Confirm play**. Holds the confirmed pre-play label, deck ID and any supplied hand costs. |

The [card reader](cards.py) requires a similarity of at least 0.86 and a lead of at least 0.06 over the next card identity. The [meter reader](elixir.py) checks the middle band of the track and requires at least 75% of usable columns to match a calibrated color. The [play detector](decisions.py) requires confidence of at least 0.70 across the readings, at most 300 ms between paired readings and a transition within 1,200 ms. A complete reading alone does not guarantee a play.

## Validate on real matches

The [integration test](../tests/vision/test_scan.py) generates a Hog 2.6 MP4 and a custom-deck WebM at different resolutions. It checks two scripted plays per clip, preserves manual markers, rescans without replacing earlier labels and verifies that the mixed-deck export includes only confirmed plays. Real gameplay accuracy is unmeasured.

1. Choose authorized matches separate from the clips used for calibration. Freeze the deck profiles and keep a local copy with the run IDs. Leave the final test split locked.
2. Before viewing proposals, record each visible player play's time, card and slot. At clear pre-play frames, record the four cards, next draw and elixir. Mark unreadable fields as unknown.
3. Pick a timing tolerance in advance and record it with the results. Match each proposal to at most one manual play in that window, using each manual play once. Inspect close successive plays manually. Count unmatched proposals as extras and unmatched plays as misses.
4. Report counts by deck and layout. For matched plays report wrong card names and timing error. Compare the same pre-play frames for hand and draw accuracy and mean absolute elixir error. Report missing readings separately so a low detection rate stays visible.
5. If you change a profile after checking results, evaluate it on fresh footage. Keep all recordings, crops and individual labels local.

## Manual alternative for saved dashboard matches

Use the 32-character session ID shown after the dashboard finishes saving. Finish all marker edits first.

```powershell
$session = "replace-with-saved-id"
.\.venv\Scripts\python.exe -B -m vision.extract $session
Get-Content "local_data/extracted_frames/$session/manifest.json"
```

The extractor selects the latest frame at least 150 ms before each marked player card using presentation timestamps. Use `--lead-ms` to adjust the gap. Waits, opponents and markers without a usable timestamp window have no PNG. Each filename uses the one-based row in the saved annotation file. Look at the PNG alongside the replay, especially for live captures with possible timing drift. Discard ambiguous frames or markers made after the hand rotated.

For example, if row 3 shows these values, use the following command. Replace the slot centers with the actual horizontal pixel positions in your PNG.

```powershell
.\.venv\Scripts\python.exe -B -m vision.label $session 3 --hand Cannon "Hog Rider" "Ice Spirit" Fireball --next-card Skeletons --elixir 5 --x 120 240 360 480
```

Repeat for each clearly readable example. The helper checks the frame size, row, time, card legality and affordability before writing `3.json`. It assumes confidence 1 unless you supply `--confidence`. To correct a label move the old JSON aside first. To re-extract, archive the entire session's frame folder first. Review all rows before [building the Kaggle ZIP](../data_pipeline/KAGGLE.md).

### Custom decks and changing costs

The labeler reads the selected deck from the session's annotation file. Missing deck information defaults to Hog 2.6. For a [custom recording](../data_pipeline/KAGGLE.md#set-the-deck-per-recording), use the same spelling as in its deck. If a variable-cost card is in hand, supply all four costs visible before the action in left-to-right order. For example, with the invented deck in the Kaggle guide and a Comet play on row 3, the command could be

```powershell
.\.venv\Scripts\python.exe -B -m vision.label $session 3 --hand Comet Shield Rain Frost --next-card Cloud --elixir 5 --x 120 240 360 480 --hand-costs 5 3 2 4
```

The fixed costs must match the deck. Skip unreadable costs. A variable card in the next-draw slot alone needs no cost. New label files include the deck ID so export can catch a changed deck.

## Synthetic example without video dependencies

Run from the project root with Python 3.10 or later. The second command prints one preplay.v1 JSON record. In PowerShell 7, append `> local_data/preplay.jsonl` to save it.

```powershell
New-Item -ItemType Directory -Force local_data
python -B data_pipeline/importer.py tests/web/recording.json local_data/web.jsonl --match-id synthetic-web
python -B -m vision.observations local_data/web.jsonl tests/vision/frame.json
```

The [frame](../tests/vision/frame.json) is a fabricated annotation for row 3. The recording fixture supplies only markers. No pixels were analyzed.

1. Confirm permission, the match ID, and the visible player's perspective. Use one canonical export per match. For a new perspective or another time origin, resolve the identity and clock before labeling. The software checks IDs and actor labels only.
2. Match the original one-based provenance row, even if the importer sorted events. Check the video time against the action. Choose the latest clear frame strictly before the play, on the same elapsed millisecond clock. Here 12300 precedes 12400. Skip the sample if ordering is uncertain.
3. Record width and height in pixels. Mark the horizontal center x of each of four hand slots, including covered slots. Confirm the order from left to right and label the next draw separately. Never use the card that rotates in after the action to fill a gap.
4. Read visible elixir from 0 to 10. Check each card and the meter manually. Give each readable field confidence above 0 through 1 and a null missing_reason. For an unreadable field set value to null, confidence to 0 and supply a reason such as cropped, obscured or rotating. Confidence is a reviewer judgment.
5. Check the output against the frame. Never copy hidden opponent cards, result or later actions. Keep personal recordings and annotations in local_data. Missing slots are valid for review. This step leaves decision.v1 untouched and grants no training eligibility.
