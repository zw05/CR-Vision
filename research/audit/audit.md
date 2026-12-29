# CR-Vision replay audit

**Decision • 27 December 2026** — Use the Hog collection for research reference and schema design. Keep model fitting, data redistribution and publication of derived examples on hold. A safe, authorized data source is the next milestone.

## Why this changes the experiment

The [maintainer’s response of 22 December](https://github.com/wty-yy/Clash-Royale-Replay-Dataset/issues/2#issuecomment-7938935497) identifies the Hog features as exploratory extractions from third-party gameplay footage. The maintainer limits them to personal or academic research reference and does not control the underlying footage. The final KataCR policies instead used the author's separate Golem matches against the game AI. The [study, version 1](https://arxiv.org/abs/2504.04783v1) provides methodological context. Its results cannot establish expected Hog accuracy or coverage across skill levels.

| Use | Project decision | Basis |
| --- | --- | --- |
| Read public documentation and file metadata | Go | [Dataset tree](https://api.github.com/repos/wty-yy/Clash-Royale-Replay-Dataset/git/trees/ce86e10bedcf97762c3d207633f035cd12be8936?recursive=1) and [author clarification](https://github.com/wty-yy/Clash-Royale-Replay-Dataset/issues/2#issuecomment-7938935497). |
| Inspect individual episodes | Limited to permitted reference use. No payloads opened here. | The [reader](https://github.com/wty-yy/KataCR/blob/36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8/katacr/policy/offline/dataset.py#L28-L46) enables pickle. [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.load.html) warns that untrusted objects may execute code. The owner plans no replacement export. |
| Train on Hog or redistribute features, frames or clips | Hold both pending distinct grants | No dataset license in the pinned tree. The owner limits the scope of use. Public visibility alone does not establish reuse terms. See [GitHub’s licensing guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository). |
| Use Golem in the Hog benchmark | Exclude | Different deck and opponent population. Verify separate data terms for any other use. |
| Study the code | Go under [KataCR’s MIT license](https://github.com/wty-yy/KataCR/blob/36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8/LICENSE) | Preserve the applicable notices if copying code. The code license does not establish rights to the separate dataset. |

## Inventory and missingness

Reviewed dataset revision [ce86e10bedcf97762c3d207633f035cd12be8936](https://api.github.com/repos/wty-yy/Clash-Royale-Replay-Dataset/git/trees/ce86e10bedcf97762c3d207633f035cd12be8936?recursive=1) and [KataCR 36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8](https://github.com/wty-yy/KataCR/blob/36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8/README_en.md#L105-L116). The [owner](https://github.com/wty-yy/Clash-Royale-Replay-Dataset/issues/2#issuecomment-7938935497) describes one episode per file. Counts below measure the complete, untruncated tree. No episode contents were deserialized, no third-party code ran and no data was copied into CR-Vision.

| Metadata check | fast_hog_2.6 | golem_ai |
| --- | ---: | ---: |
| Episode blobs / repository blobs | 221 / 347 | 126 / 347 |
| Missing .npy.xz suffix | 0 / 221 | 0 / 126 |
| Missing eight-digit date token | 0 / 221 | 0 / 126 |
| First filename date range | 20210528–20240406 | 20240419–20240512 |
| Stored bytes across all files | 1,332,687,984 | 683,692,680 |
| Verified game patch unavailable from metadata | 221 / 221 | 126 / 126 |
| Verified rank unavailable from metadata | 221 / 221 | 126 / 126 |
| Episodes with unverified frame-level missingness | 221 / 221 | 126 / 126 |

All 347 blobs have distinct Git object IDs. This does not rule out duplicate gameplay. The two filename prefixes in Hog cover 208/221 and 13/221 files. They are weak grouping signals, not proven identities. No rate of missing hand, time, position, outcome or elixir values can be estimated from filenames. Those rates are unknown.

### Reproduce the inventory

Run this in Python 3 with network access. The only request reads repository tree metadata.

```python
import collections, json, re, urllib.request
url = "https://api.github.com/repos/wty-yy/Clash-Royale-Replay-Dataset/git/trees/ce86e10bedcf97762c3d207633f035cd12be8936?recursive=1"
with urllib.request.urlopen(url, timeout=30) as response:
    data = json.load(response)
assert not data["truncated"]
files = [x for x in data["tree"] if x["type"] == "blob"]
print(len(files), len({x["sha"] for x in files}))
for folder in ["fast_hog_2.6", "golem_ai"]:
    group = [x for x in files if x["path"].startswith(folder + "/")]
    names = [x["path"].split("/")[-1] for x in group]
    dates = [m[1] for n in names if (m := re.search(r"_(\d{8})_", n))]
    print(folder, len(group), sum(x["size"] for x in group),
          sum(not n.endswith(".npy.xz") for n in names),
          len(names) - len(dates), min(dates), max(dates),
          sorted(collections.Counter(n.split("_")[0] for n in names).values()))
```

## What can be learned

[fields.csv](fields.csv) separates verified metadata from fields inferred from the source code. The [builder](https://github.com/wty-yy/KataCR/blob/36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8/katacr/policy/replay_data/offline_data_builder.py#L42-L56) shifts some actions back to earlier frames and can overwrite another action. The [training reader](https://github.com/wty-yy/KataCR/blob/36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8/katacr/policy/offline/dataset.py#L65-L77) looks ahead to label the next move. Any timing feature derived from that future move would leak the answer.

**Synthetic example for 02** — At 12,400 ms, the visible hand is Cannon, Skeletons, Fireball and Ice Spirit with five elixir. Musketeer is next. An action slot of 1 selects Cannon. Slot 0 would indicate no detected play, while index 0 of the card array means Musketeer. Keep these two zeroes separate. A missing detection alone cannot establish a deliberate wait.

- **02 • Import** — Use fabricated inputs or authorized local exports. Keep missing values null. Confirm hand order and avoid mixing Golem, Hog and scripted practice examples.
- **03 • Vision** — When suitable footage is available, inspect up to ten permitted episodes spanning sources. Compare the pre-play hand, clock, elixir and placement to manual labels. Verify tower health and final outcome independently. Resolve absent visual fields with manual labels or a validated detector.
- **04 • Benchmark** — Split whole episodes before windows. Check duplicates and assess source imbalance. Keep unknown skill as a separate group. Evaluate card choice first. Add waits, delay, location or history only after verifying coverage and alignment.

## Requirements to reconsider training

1. Record source provenance and the applicable terms for training, model release and redistribution separately. Seek permission from relevant rights holders where unresolved.
2. Obtain a trusted data-only export or collect independently authorized observations. Avoid loading downloaded pickle objects. Confirm schema version, game mode, patch, side and sampling.
3. Validate sample clips and compute per-field missingness using eligible frames as denominators. Report unverified coverage explicitly. Keep raw sources and personal identifiers outside the public repository.
