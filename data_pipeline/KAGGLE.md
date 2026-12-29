# Prepare a local Kaggle dataset

This export supports one task. Given the four visible cards, next draw and pre-play elixir, predict which affordable card the player chose. It uses the eight cards in the [2.6 Hog Cycle benchmark](../evaluation/benchmark.py). The data has no board images, waits, placement labels or match outcomes.

## Review the sessions

1. Finish marking the footage before extracting frames. For each session, check `local_data/annotations/<match_id>.json` and `local_data/extracted_frames/<match_id>/manifest.json`. Use one canonical recording per match. Keep alternate clips and re-encodings together.
2. Check the perspective and elapsed time of each extracted image. Use `python -B -m vision.label --help` and the [labeling guide](../vision/README.md) to save each usable frame as `<row>.json` next to its PNG. Use the original one-based annotation row. Never use a later image to infer hidden cards. Leave uncertain labels missing.
3. Create `local_data/reviewed.json` using the example below. Replace the identifiers with your own. Include only sessions you have reviewed and have permission to use for training. Keep this file local. The flags record your decision and cannot verify permission.

```json
[
  {"match_id":"match_a","authorized":true,"reviewed":true,"split":"train","player_id":"p1","duplicate_id":"game_a"},
  {"match_id":"match_b","authorized":true,"reviewed":true,"split":"validation","player_id":"p2","duplicate_id":"game_b"},
  {"match_id":"match_c","authorized":true,"reviewed":true,"split":"test","player_id":"p3","duplicate_id":"game_c"}
]
```

Use a stable alias for each player and one `duplicate_id` for all versions of the same game. A matching video digest catches identical files, but re-encoded footage requires accurate grouping. Fix the splits before training. Keep test entries in the list to check overlap. Only their manifest digests are needed. The exporter leaves their annotations and labels unopened.

## Build and inspect

Run from the project root with Python 3.10+. Choose a new ZIP filename for each export.

```sh
python -B -m data_pipeline.kaggle local_data/reviewed.json local_data/cr-vision.zip
python -B -m zipfile -l local_data/cr-vision.zip
```

By default players, duplicate groups and video digests must stay in one split each. If all recordings are yours, use your same alias for every entry and append `--within-player` to the export command. This measures generalization to your other matches. Source and digest checks still apply.

The ZIP contains three files.

| File | Contents |
| --- | --- |
| `train.csv` | Training rows in left-to-right slot order |
| `validation.csv` | Held-out rows with the same columns |
| `manifest.json` | Schema `card-choice.v1`, split row counts, evaluation mode and skipped counts |

Use `hand_1`, `hand_2`, `hand_3`, `hand_4`, `next_card` and `elixir` as inputs. The label is `action`. Fit preprocessing and model parameters on training rows only. Measure card accuracy on the supplied validation split. Arena win rate is a separate measurement.

Opponent actions, waits, unlabeled frames and incomplete readings are counted and skipped. Stale frame alignment, invalid labels, unaffordable plays and empty training or validation sets stop the export. Correct the source or labels and review again. Imported `decision.v1` eligibility flags remain unchanged.

The command runs offline and creates a new archive. It excludes videos, images, session IDs, player aliases, raw annotations, test examples and credentials. Review the contents and permission for hosting before any upload. Keep the full `local_data` folder private.

## Starter notebook

After approving transfer, use only the three extracted files as a private dataset and import [card_choice.ipynb](../kaggle/card_choice.ipynb). The notebook looks for one dataset under `/kaggle/input`. It needs scikit-learn and at least two different played cards in training. No GPU or external downloads are needed for the model.

Run the cells in order. They check the schema, train a logistic regression model and compare it with card frequencies on the same validation rows. Both choose among affordable cards in hand. The notebook writes `card-model.json` and `metrics.json` under `/kaggle/working`. Keep those private too. This model uses the 2.6 deck vocabulary. The practice arena uses a different deck and still runs its scripted opponent.
