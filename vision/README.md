# Label a pre-play observation

## Saved dashboard matches

Use the 32-character session ID shown after the dashboard finishes saving. Finish all marker edits first. The following PowerShell commands use Python 3.12 on Windows. On a new checkout create the environment once with `python -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r vision/requirements.txt`.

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
