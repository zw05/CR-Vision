# CR-Vision decision.v1

Import one dashboard JSON export per match. Use Python 3.10+ from the repository root. No packages or network access are required.

```sh
python data_pipeline/importer.py tests/importer/fixtures/review.json review.jsonl --match-id demo-review
python data_pipeline/importer.py tests/importer/fixtures/practice.json practice.jsonl --match-id demo-practice
python -B -m unittest discover -s tests/importer -v
```

Use a stable pseudonymous match ID across clips, even across different capture sources. Supply it in the input or via the command line. Conflicting IDs fail. The two synthetic inputs above produce three and two rows respectively, with zero rejected and zero eligible for training. Expected JSON Lines files sit beside the inputs. An identical repeat leaves the output untouched. A different payload requires another path. Keep one canonical export per source match and split by match before extracting clips.

## Field guide

Each UTF-8 line follows [schema.json](schema.json). The CLI validates the complete batch before writing. Rejections report one-based source rows, one error per offending event. A bad batch writes no rows.

| Field | Meaning |
| --- | --- |
| schema, match_id, source | decision.v1, explicit match identity and recording, live-screen or scripted-practice-v1. Never pool scripted and human records. |
| skill, actor | Skill is a match-level label supplied by the annotator, never inferred for the opponent. Missing or scripted skill is Unknown. Actor is Player or Opponent for annotations, Azure or Ember for practice. |
| t_ms, provenance.row | Elapsed time on the video, live stream or simulation clock. Seconds become milliseconds rounded half up. Preserve input order for tied times and the original one-based row. A tie does not establish causal order. |
| obs.elixir | Pre-play amount for the labeled actor, from the annotation or practice before field. Zero is observed. Null means unavailable. Opponent labels must never become player-visible inputs. |
| obs.hand, obs.next_card, obs.board | Reserved for independently verified pre-action observations. Absent from both exports, so always null here. Hand slots should follow screen order. No post-play state, result or future event is copied. |
| target.action, target.delay_ms | Preserve the action text including unfamiliar cards and explicit Wait. Delay is null because a timestamp by itself gives no decision start. Do not infer waits from gaps. |
| target.lane, target.route | Left, Center and Right refer to the displayed recording, with no mirroring. Practice uses its own North and South routes. Unknown or inapplicable positions are null. Neither export supplies precise coordinates. |
| training_eligible | Always false in this import contract. A marker can support review without proving which cards were available. |

## From markers to training examples

Review exports may include a top-level [deck definition](KAGGLE.md#set-the-deck-per-recording). Normalization validates the definition and preserves the existing `decision.v1` row schema. Keep the original annotation file for labeling and training export. The JSONL alone does not contain the deck. Opponent cards are independent of the player's deck.

The [frame guide](../vision/README.md) explains how to join a player marker to a strictly earlier observation by match and source row. Distinct rows can represent simultaneous actions, so imports preserve them. The [Kaggle exporter](KAGGLE.md) reads the dashboard annotations for manual labels or the selected scan's annotation snapshot for confirmed detections. Both paths use the same normalization function and build a separate training view after review. You do not need an intermediate JSONL file for that workflow.

The [source audit](../research/audit/audit.md) flags third-party Hog features as reference-only and the serialized format as unsafe to load. This importer accepts dashboard JSON only. No external replay files were loaded.
