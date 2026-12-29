# Local collection and training data

Start with the [dashboard setup](../README.md#quick-start). All commands assume the repository root. The browser handles playback and gameplay. [local_server.py](../local_server.py) saves files on the same computer. Processing runs separately from the server, so you can stop the server after saving and still extract frames and build a dataset.

## Follow one session

1. In **Gameplay review**, select the player's deck. Open an authorized recording and choose **Save local copy**, or choose **Record screen** and then **Stop sharing**. Wait for **Saved**. Copy the 32-character session ID. Each new media upload gets a new ID, even for the same footage.
2. For automatic recognition, open [Vision.cmd](../Vision.cmd), select that ID and follow the [calibration and review guide](../vision/README.md). Compare the before and after frames, confirm correct plays and use **Copy review IDs**. Continue at step 4.
3. For manual labeling, mark the player's actions in the dashboard and correct any timing drift before leaving the tab. Follow [manual extraction](../vision/README.md#manual-alternative-for-saved-dashboard-matches). A marker at 12.400 seconds and the default 150 ms lead request a frame at or before 12.250 seconds. Check the actual timestamp and hand on the PNG. Omit the example when uncertain.
4. Assign whole matches to splits and confirm training permission in [the review manifest](../data_pipeline/KAGGLE.md). Include at least one usable match in each of train and validation. For a single player's matches, keep one player alias and use `--within-player`. Give alternate edits of a match the same duplicate group.
5. Inspect the new ZIP and its skipped counts. Only transfer the three approved dataset files when authorized. The [notebook](../kaggle/card_choice.ipynb) compares affordable-card predictions on validation rows. Its output does not drive Ember.

### File contracts

All paths below are relative to the ignored `local_data/` directory. The server creates folders as needed. Keep the original video and annotations together when backing up a session.

| Path | Producer and meaning |
| --- | --- |
| `recordings/<id>.<ext>` or `live_sessions/<id>.<ext>` | Unmodified media bytes from a file copy or a browser recording. Opening a video alone creates no copy. |
| `annotations/<id>.json` | The dashboard saves `source`, `skill`, a time-ordered `annotations` array and an optional player `deck` mapping card names to costs. Each marker carries seconds, player, action, lane and elixir. |
| `vision_profiles/<deck-id>.json` | Saved regions, colors and private card crops for a deck. Recheck after any change to the screen layout. |
| `vision_runs/<id>/<run>/` | One scan with timestamped readings, generated markers, before and after images, proposals and confirmed labels. A rescan creates a separate run. |
| `extracted_frames/<id>/manifest.json` | [Extractor](../vision/extract.py) output with the video SHA-256 digest, lead time, original one-based rows, presentation times, action times, actions and frame sizes. |
| `extracted_frames/<id>/<row>.png` and `<row>.json` | The decoder supplies the PNG. A reviewer supplies the visible cards, elixir, confidence and slot positions through [the labeling CLI](../vision/label.py). |
| `reviewed.json` | Local authorization, review flags, player aliases, duplicate groups and split choices. Keep the exact file with your experiment records. |
| `cr-vision.zip` | [Exporter](../data_pipeline/kaggle.py) output with `train.csv`, `validation.csv` and `manifest.json`. Custom exports include eight card names and costs per deck. Choose a new filename for subsequent exports. |
| `match_results/<result-id>.json` | A completed human practice match. Result IDs are independent of video sessions. |

The importer converts each marker to [decision.v1](../data_pipeline/README.md) with training eligibility false. The [observation join](../vision/observations.py) checks the match ID, source row, perspective and chronology. Export builds a separate [card-choice dataset](../data_pipeline/KAGGLE.md) using the reviewed observations. Changing a marker can renumber later rows. Archive the old frame folder, extract again and review the affected labels before exporting.

The browser stores preset names and configurations in `cr-vision.decks.v1` on the current origin. Clearing browser data removes presets. A saved custom session retains its own card list and costs on disk. The local server validates the deck when accepting annotations. The labeling and export tools check the visible cards and costs against that session's deck.

## Local HTTP interface

The default origin is `http://127.0.0.1:8011`. To use another port, run `python -B local_server.py --port 8012` and use the printed URL. The server checks the exact Host. Writes require a matching Origin, the header `X-CR-Vision: 1` and one positive Content-Length. The browser supplies these when using the dashboard.

| Request | Body or response |
| --- | --- |
| `GET /` or `GET /index.html` | Dashboard HTML |
| `GET /api/status` | `{"ok":true}` enables collection controls |
| `POST /api/recordings` | Raw video bytes. Returns `id` and `filename`. |
| `POST /api/live_sessions` | Raw captured video bytes. Returns `id` and `filename`. |
| `POST /api/annotations/<id>` | JSON matching an existing session's source, either `recording` or `live-screen`. Returns the session ID. |
| `POST /api/match_results` | JSON with bot version, opening, bot side and outcome. Returns a new result ID. |

Video requests accept `video/mp4`, `video/webm`, `video/quicktime` and `video/ogg` up to 2 GiB. The server checks the declared media type and size. The decoder later checks the actual video stream. JSON requests use `application/json` and a 2 MiB limit. The server writes a temporary file before replacing the destination. Media and annotations are separate writes. A video can exist even if the annotation save failed.

The server has no routes for browsing, downloading or deleting private files. The files are ordinary files on disk. Use a trusted local account, protect backups and keep the server bound to loopback. Git ignore rules do not encrypt files or prevent manual uploads.

## Practice records

Example of a draw from the bot's perspective

```json
{"botVersion":"ember-v1","opening":"01234567-27061354","botSide":"Ember","outcome":"draw"}
```

The opening encodes Azure's eight card IDs followed by Ember's. Each side starts with the first four cards. The browser calculates the displayed record from `cr-vision.matches.ember-v1` in local storage. Changing browsers, profiles or ports gives a separate record. New completed games also write a disk result when the server is available. There is no automatic synchronization or backfill. Counting both stores together would double-count some matches.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Save controls missing | Open the exact server URL, verify `/api/status` and reload the dashboard. Direct file playback has no server. Screen recording also requires browser capture and MediaRecorder support. |
| Save incomplete | Keep the tab open. Check disk space and server availability, then use **Retry save**. Export JSON separately to preserve markers. Closing the page before capture finishes can lose the clip. |
| HTTP error | Check invalid JSON or source (400), origin and host (403), route or recording ID (404), content length (411), size (413), media type (415) or disk access (500). |
| Vision Studio fails to open | Run the [Windows setup](../vision/README.md#calibrate-a-deck) from the repository root. Check that Python includes Tkinter and install the current vision requirements even if you used the manual extractor previously. |
| A saved match is missing | Wait for **Saved**, then click **Refresh** in Vision Studio. Check that the annotation file and video share the same ID. |
| Few complete readings or no plays | Use **Read frame** before and after a clear rotation. Check all five card crops and the meter colors. Add examples for the smaller next draw. Rescan and select the new run for review. |
| Confirmed plays missing from export | Check the match and run with **Copy review IDs**. Confirmations belong to one run. Omitting `vision_run` selects the manual labels. |
| No usable PNGs | Check for player card markers, the correct recording, timestamp range and lead time. Opponent and Wait rows are excluded. |
| Export rejected | Check for missing labels, stale markers, illegal actions, duplicate groups across splits or empty partitions. Keep the test split locked. |
| Notebook rejects input | Attach one extracted dataset folder containing the three expected files. Ensure the training examples include at least two distinct target cards. |

## Verification

Run the [offline checks](../README.md#run-the-offline-checks-and-demo). The [integration test](../tests/storage/test_server.py) generates short MP4 and WebM clips, sends them to a temporary loopback server and follows them through labeling and ZIP export. With scikit-learn installed, the [notebook test](../tests/importer/test_kaggle.py) executes the checked-in cells locally on synthetic legacy and mixed-deck archives. It never accesses a Kaggle account. See [browser QA](../web/QA.md) for real capture permissions, playback and layout checks.
