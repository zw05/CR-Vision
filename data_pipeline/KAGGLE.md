# Prepare a local Kaggle dataset

For cloud-side video checks or Hog 2.6 replay training, follow the [private Kaggle workflow](../docs/hog-pretraining.md). The steps below use local recordings and require complete hand labels.

Predict which affordable card a player chose, given the selected deck, four visible cards, their costs, the next draw and pre-play elixir. A single dataset can combine multiple decks. The data has no board images, waits, placement labels or match outcomes.

## Set the deck per recording

Use **Gameplay review → Create deck** once for each custom preset. Card names must be consistent across the deck, markers and hand labels, including capitalization. The four cards and next draw must be distinct members of that deck. Use a consistent variant name for a card you want to distinguish across decks. The classifier models card plays only. It does not infer evolution state or separate ability activations.

The dashboard includes a `deck` object in custom annotation files. For a recording saved before this feature, back up the annotation JSON, then add a top-level `deck` field beside `source` and `annotations` before labeling. This example uses invented cards. Replace them with the cards and costs in the recording.

```json
{
  "deck": {
    "Comet": "variable", "Shield": 3, "Rain": 2, "Frost": 4,
    "Cloud": 1, "Rock": 5, "Sparkle": 1, "Tower": 6
  }
}
```

Leave `deck` absent for the built-in Hog 2.6 preset. Eight distinct names and integer costs 0–10 or `"variable"` are required for custom decks. The [labeling tool](../vision/README.md) takes the actual visible costs when a variable card is in hand. Changing a deck after labeling requires reviewing and replacing the affected labels.

## Review the sessions

1. Use one canonical recording per match. Keep alternate clips and re-encodings together. For [automatic scans](../vision/README.md#review-detections), verify and confirm individual plays, then use **Copy review IDs**. Add the resulting `match_id` and `vision_run` fields together to that match's entry below. The exporter reads the selected run's annotation snapshot and confirmed labels only. It counts untouched proposals as `unconfirmed`.
2. For manually labeled matches, omit `vision_run`. Use `python -B -m vision.label --help` and the [manual guide](../vision/README.md#manual-alternative-for-saved-dashboard-matches) to save each usable frame as `<row>.json` next to its PNG. Use the original one-based annotation row. Never infer hidden cards from a later image. A dataset may combine manual and automatic sources across different matches.
3. Create `local_data/reviewed.json` using the example below. Replace the identifiers with your own. Include only sessions you have reviewed and have permission to use for training. Keep this file local. The flags record your decision and cannot verify permission.

```json
[
  {"match_id":"match_a","vision_run":"0123456789abcdef0123456789abcdef","authorized":true,"reviewed":true,"split":"train","player_id":"p1","duplicate_id":"game_a"},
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

By default players, duplicate groups and video digests must stay in one split each, even when decks differ. If all recordings are yours, use your same alias for every entry and append `--within-player` to the export command. This measures generalization to your other matches. Source and digest checks still apply. To evaluate a deck on fresh games, include different matches from that deck in training and validation. Use a separate locked test group for final evaluation.

The ZIP contains three files.

| File | Contents |
| --- | --- |
| `train.csv` | Training rows in left-to-right slot order |
| `validation.csv` | Held-out rows with the same columns |
| `manifest.json` | Schema, split row counts, evaluation mode, skipped counts and, for v2, deck definitions |

Hog-only exports preserve `card-choice.v1`. Inputs are `hand_1` through `hand_4`, `next_card` and `elixir`. The label is `action`.

If any eligible row uses a custom deck, both CSVs use `card-choice.v2`, adding `deck_id` and `cost_1` through `cost_4` in hand order. The manifest lists all eight card names and costs for each represented deck. Use card names only, without private details. The ID is `hog-2.6` or a fingerprint of the sorted card and cost mapping. Reordering cards leaves it unchanged. Changing a cost creates a new deck ID. Local preset names stay in the browser.

Opponent actions, waits, unlabeled frames and incomplete readings are counted and skipped. Stale frame alignment, invalid labels, unaffordable plays and empty training or validation sets stop the export. Correct the source or labels and review again. Imported `decision.v1` eligibility flags remain unchanged.

The command runs offline and creates a new archive. It excludes videos, images, session IDs, player aliases, raw annotations, test examples and credentials. Review the contents and permission for hosting before any upload. Keep the full `local_data` folder private.

## Starter notebook

After approving transfer, use only the three extracted files as a private dataset and import [card_choice.ipynb](../kaggle/card_choice.ipynb). The notebook looks for one dataset under `/kaggle/input`. It needs scikit-learn and at least two different played cards in training. No GPU or external downloads are needed for the model.

Run the cells in order. The notebook expands legacy Hog rows with their known costs and validates v2 rows against their own deck. It fits one feature encoder and logistic regression model on the training split only. The model and frequency baseline both choose among affordable cards in hand. Ties go to the leftmost legal slot.

The notebook writes `card-model.json` (schema `card-logistic.v2`, including deck definitions) and `metrics.json` under `/kaggle/working`. Keep those files private. Compare `logistic` and `frequency` overall and in `by_deck`. Check each validation deck's training and validation counts. An `unseen_targets` count above zero means some played cards never appeared as training targets. They receive zero model score, so a hand with no learned legal option falls back to the leftmost legal slot. Card accuracy and arena win rate are separate metrics. Ember remains scripted.
