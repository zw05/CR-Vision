# Hog 2.6 pretraining source audit

**29 December 2026 · Milestone 3.** The IL_Replay_1115 pilot is on hold pending permission for the underlying replays. For a video study, **AlphaClash** has at least two catalog entries matching the eight Hog cards. **KataCR** is useful for its code and field definitions. Its maintainer limits the published Hog files to research reference.

This review used source documentation, repository metadata, file listings and public catalog previews. No replay files or videos were downloaded, converted, uploaded or used for training. All external sources still need review for the specific use on Kaggle. The decisions below describe this project's evidence and next steps. They do not determine legal rights.

## Permissions and technical fit

### KataCR · use the code as a reference, hold the Hog archive

The [MIT license](https://github.com/wty-yy/KataCR/blob/master/LICENSE) covers the software. Retain the license and copyright notice when reusing it. The [replay archive](https://github.com/wty-yy/Clash-Royale-Replay-Dataset) is a separate repository. On 22 December the [maintainer explained](https://github.com/wty-yy/Clash-Royale-Replay-Dataset/issues/2#issuecomment-7938935497) that the Hog features came from third-party creator footage for early experiments. The final policies used self-recorded Golem matches against the game AI. Training and Kaggle hosting rights for the Hog files remain unconfirmed.

Our [earlier inventory](../research/audit/audit.md) counted 221 Hog episode files. The [field mapping](../research/audit/fields.csv) infers hand, next draw, elixir and action slots from upstream code. Actual completeness is unknown. The [builder](https://github.com/wty-yy/KataCR/blob/master/katacr/policy/replay_data/offline_data_builder.py) shifts action timestamps and can overwrite a label. The [reader](https://github.com/wty-yy/KataCR/blob/master/katacr/policy/offline/dataset.py) enables pickle. [NumPy warns](https://numpy.org/doc/stable/reference/generated/numpy.load.html) that loading untrusted pickled arrays may execute code. Keep these files out of the Kaggle loader. Reconsider only with a trusted data-only export, permission covering the proposed use and verified alignment.

### IL_Replay_1115 · pilot on hold

**Decision on 30 December 2026 UTC.** No real matches were processed. The [dataset card at revision 90273c9](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/blob/90273c9116825a50c9f4bea0b643368cb77bff56/README.md) describes imitation-learning research and applies Apache 2.0 to original documentation and licensable compilation work. The [public preview](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115) identifies RoyaleAPI as the replay source. The [community discussion](https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/discussions/1) describes someone else's training experience without granting permission.

In a [22 May reply about personal ML research](https://discuss.royaleapi.com/t/question-about-using-battle-replay-data-for-a-personal-machine-learning-project/49696), RoyaleAPI explained that Supercell supplied the replays for RoyaleAPI's own use and that it could not authorize sharing them. Its [terms](https://royaleapi.com/tos?lang=en) also restrict copying and redistribution. The reply addresses another project. I found no separate grant covering this release. [Kaggle's terms, section 9](https://www.kaggle.com/terms), address processing private submissions. Private visibility does not establish upstream permission.

**What would clear the pilot.** Verify a grant from Supercell or an authorized licensor covering this release, private Kaggle processing, offline imitation training and retention of the private model and metrics. Confirm how much data may be screened. The [current importer](../data_pipeline/hog_cloud.py) can scan all 156,160 battles and has no pilot cap. Before running, limit selection to 10–25 distinct qualifying matches. If processing is limited to those matches, obtain an approved subset instead of scanning the full release.

Once authorized, read the replay Parquet files directly on Kaggle. Each `payload_json` contains decks and events. The separate actions table joins by `replay_tag`, with `source_index` restoring source order. Convert 20 Hz ticks to milliseconds by multiplying by 50, preserving tied events. Separate ability activations from card plays. Both sides of a battle must share a split. Player labels reset between matches, so results can measure unseen matches but cannot establish unseen-player performance.

Opening hands, deck cycles and continuous state are missing. A model can learn action sequences. The records alone cannot certify which cards were in hand, the next draw or current elixir. Never fill these fields from future plays.

### AlphaClash · video candidate

The [license details at revision cfcf165](https://huggingface.co/datasets/josefbednar/alphaclash-replays/blob/cfcf165fa6fb0499aa75b49fc5936efec556ca61/README.md) describe imitation-learning research under a custom `game-footage` notice and identify Supercell as the game-content owner. Verify coverage for footage processing, training and storage on Kaggle. The [catalog preview](https://huggingface.co/datasets/josefbednar/alphaclash-replays) lists all eight Hog cards for player 0 in `20260730-000116_0101010101010101` and `20260730-022753_0100010101010111`. These are metadata matches. Screen visibility and label quality remain unverified.

Once authorized, filter the manifest on Kaggle before fetching any MP4. Check the visible side, HUD, speed changes and original battle time against the sidecar. These are 4× spectator recordings. Validate timing and card transitions separately from normal-speed player footage. Exclude hidden opponent information. The [desktop reviewer](../vision/README.md) expects a saved local match, so the cloud-only workflow would need a separate review path.

### Simulator-aligned replays · possible general pretraining

The [pinned dataset description](https://huggingface.co/datasets/azygod/clash-royale-aligned-replays/blob/a87122814a8f4ff36e85e69da608f1cfdb6028f7/README.md) lists Apache 2.0 and derives its 1,920,703 transitions from IL_Replay_1115 using an approximate simulator. Review the upstream terms too. Avoid mixing the two sources across splits because they can share battles.

The Parquet schema has four hand IDs, an action slot, a legal mask, simulated state and placement tiles. Slot 4 is a no-op. The published transition schema omits the next draw, match ID and a join key to the separate eight-card deck catalog. A hand or shard alone cannot establish exact Hog membership or match isolation. Obtain a trustworthy mapping before using this for Hog. Keep outcome and true opponent elixir out of model inputs.

### TV Royale frames · defer

The [dataset card](https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays/blob/f3a750881e008e0daf237afd45736231b51a955a/README.md) lists MIT and describes automated game capture. Verify scope for underlying images and cloud use. The [documented frame schema](https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays/blob/main/dataset_info.json) provides deduplicated PNG frames, sequential frame IDs and hashes. The [file listing](https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays/tree/f3a750881e008e0daf237afd45736231b51a955a) also includes training tables whose alignment, deck coverage and fields remain unverified. Sequential IDs after deduplication cannot establish elapsed time.

## Before the first cloud run

1. Record the source URL, revision, applicable notices and evidence covering model fitting, processing by Kaggle, and the intended saved outputs. Review publication or redistribution separately. Keep the work offline with respect to the live game. [Supercell's terms](https://supercell.com/en/terms-of-service/) restrict automation on the service and unauthorized information collection.
2. Use a private [Kaggle notebook](https://www.kaggle.com/docs/notebooks) for ingestion, filtering and cleaning. For authorized Parquet sources, [stream selected columns](https://huggingface.co/docs/datasets/stream) in the Kaggle runtime. Keep raw data, videos and caches off the user's PC and out of saved notebook outputs. Check logs for accidental row dumps before saving a version.
3. Match the full [Hog card set](../data_pipeline/decks.py) on the acting side. Reject substitutions and ambiguous identities. Preserve variant metadata where available. Group both sides, duplicate recordings and alternate encodings before assigning train, validation and locked test matches. Report match counts, label counts and exclusions by split.
4. Keep the task explicit. The [card-choice notebook](../data_pipeline/KAGGLE.md) requires four distinct visible cards in slot order, a distinct next card, pre-play elixir and an affordable chosen card. Only verified observations fit that contract. Score history-only predictions separately. Neither score measures wins against a human.
