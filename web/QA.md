# CR-Vision dashboard verification

Run from the project root with Node.js 20 or later.

```sh
node test.cjs
node --test tests/web/dashboard.cjs
```

The reference match ends with an Azure win in 90 simulated seconds and 41 plays. Dashboard tests run the page’s event handlers against stand-ins for the DOM, canvas, files and capture devices. Storage tests send requests to real temporary loopback servers. With the video dependencies installed they also check synthetic MP4 and WebM files through extraction, labeling and ZIP export. Real screen permissions and playback need separate browser checks.

## What to reproduce

- **Change decks.** Open Gameplay review, create an eight-card preset, mark a decision and check the exported JSON for the card and cost mapping. Reload and select the saved preset again. Switch back to Hog 2.6 and verify the original suggestions and legacy export shape. Decline the change prompt once and confirm the previous selection remains.
- **Change modes mid-match.** At 4× speed, 500 ms advances the match two seconds. Switch players, pause and resume, then enter review. Returning to simulation should preserve the two-second mark. Restart should reset the timer to 1:30.
- **Switch recordings.** Enter a partial opponent annotation and open another recording. The player, placement and draft fields should reset. A playback error should disable marking.
- **Cancel a capture.** Reject the picker and check that another attempt is possible. Leave review while a selection is pending. The late stream should stop. Switch away from an active stream and check that its tracks stop.
- **Check the quick return case.** Leave review and immediately return before the pending picker resolves. The first mock run attached the stale stream and stopped zero tracks. The fix invalidates pending requests when leaving review, even when the reviewer returns before the picker resolves. The updated regression test passed with one stopped track.

## Short demo and browser checks

1. Run `python -B local_server.py` and visit [the local dashboard](http://127.0.0.1:8011/). At desktop and phone widths, inspect the chart, four cards, next draw and play log. Check for clipped controls.
2. Open a synthetic clip at least 16 seconds long. Add the three markers in [recording.json](../tests/web/recording.json) out of order. Add and delete a fourth marker. Select a marker to seek, then export JSON. The 8-second wait has zero elixir. The opponent’s elixir at 11 seconds is unknown. The Cannon at 12.4 seconds should import at 12400 ms. No hand can be inferred from this marker alone.
3. Choose **Save local copy**. Check the session ID against the filenames under `local_data/recordings` and `local_data/annotations`. Remove a marker and confirm the JSON changes. A failed save should offer a retry.
4. Share only a consenting test window. Cancel once, try again and end sharing from both the page and the browser. Verify that switching to simulation ends sharing. Check that exported data excludes filenames and that no footage or identifiers leave the device.
5. Compare **Watch live screen** with **Record screen** on a synthetic window. Only recording should create a clip under `local_data/live_sessions`. Verify that **Stop sharing** ends capture, starts the save and makes the recording available for review. Check marker times against the saved video.
