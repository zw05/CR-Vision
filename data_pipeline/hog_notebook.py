"""Build a portable, code-only Kaggle notebook. Never read local training data."""
from inspect import getsource
from pathlib import Path
from textwrap import indent
import json

from data_pipeline.decks import HOG
from data_pipeline.importer import number

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# CR-Vision · Hog 2.6 pretraining on Kaggle

Start in a **private** notebook. Run all with `demo` to check the model using generated examples. Demo scores have no gameplay meaning. No keys or Internet needed.

For real inputs, restart the session, select **one** source below and record permission for that source, its revision, Kaggle processing and the intended outputs. Keep private evidence outside the notebook. Use an opaque review reference here. Keep outputs private. No original files are changed.

- `catalog` checks public Hugging Face release metadata against the two pinned revisions. No gameplay files or model training. Requires Internet.
- `videos` checks a private attachment for duplicates, empty files and decoding issues. Review the in-memory **video_report**. No model training.
- `alpha` filters the pinned AlphaClash index in memory. Inspect **candidates** to review deck sides. No videos fetched. Requires Internet.
- `replays` reads private, already reviewed hog-replay.v1 JSONL attachments for training.
- `il` streams the pinned IL_Replay_1115 release, one checksummed Parquet shard at a time. Internet required. Card history and timing only. Verify upstream terms first.

For attachments use the folder shown in Kaggle's Input panel. These checks record your decision and cannot establish rights. Leave unauthorized sources disabled. KataCR binary files are unsupported.
"""
CONFIG = '''SOURCE = "demo"
ATTACHMENT = "/kaggle/input/your-private-dataset"
PERMISSION_REF = ""
CLOUD_APPROVED = False
TRAINING_APPROVED = False
EPOCHS = 3 if SOURCE == "demo" else 20
'''
PREP = '''run_training = False
if SOURCE not in ("demo", "catalog"):
    authorize(SOURCE, PERMISSION_REF, CLOUD_APPROVED, TRAINING_APPROVED)
if SOURCE == "catalog":
    print(json.dumps(list(catalog()), indent=2))
elif SOURCE == "videos":
    video_report = inventory(attached(ATTACHMENT))
    print(json.dumps(video_report["summary"], indent=2))
elif SOURCE == "alpha":
    with remote("alpha", "manifest.jsonl") as response:
        candidates = list(alpha_candidates(response))
    print("Exact deck candidates", len(candidates))
else:
    run_training = True
    OUTPUT = Path("/kaggle/working") / ("demo" if SOURCE == "demo" else "hog")
'''
LOAD = '''records = None
if SOURCE == "il":
    records = il_records()
elif SOURCE == "replays":
    records = replay_lines(attached(ATTACHMENT))
with TemporaryDirectory() as scratch:
    INPUT = Path(scratch)
    summary = prepare(records, INPUT, SOURCE, PERMISSION_REF, CLOUD_APPROVED, TRAINING_APPROVED)
    if SOURCE == "demo":
        summary["import_validation"] = validate_importers()
    print(json.dumps(summary, indent=2))
'''
FINISH = '''(out / "run-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
print("Source", SOURCE, "Outputs", out)
'''


def cell(key, text, kind="code"):
    result = dict(id=key, cell_type=kind, source=text.splitlines(keepends=True), metadata={})
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build():
    trainer = json.loads((ROOT / "kaggle/hog_pretrain.ipynb").read_bytes())
    # Inline only project modules so a private Kaggle notebook needs no GitHub access.
    lib = "import math\nHOG = " + repr(HOG) + "\n" + getsource(number)
    for module in ("hog", "hog_video", "hog_cloud"):
        code = (ROOT / f"data_pipeline/{module}.py").read_text(encoding="utf8")
        lib += "\n" + "".join(line for line in code.splitlines(True) if not line.startswith("from data_pipeline."))
    cells = [cell("cloud-intro", INTRO, "markdown"), cell("config", CONFIG), cell("helpers", lib),
             cell("source", PREP)]
    original = {c["id"]: "".join(c["source"]) for c in trainer["cells"]}
    loading = LOAD + indent(original["setup"] + "\n" + original["read"], "    ")
    for name in ("load", "network", "fit", "evaluate", "save"):
        body = loading if name == "load" else original[name]
        if name == "save":
            body += "\n" + FINISH
        cells.append(cell(name, "if run_training:\n" + indent(body, "    ")))
    cells.append(cell("notes", original["notes"], "markdown"))
    return dict(trainer, cells=cells)


if __name__ == "__main__":
    path = ROOT / "local_data/CR-Vision-Hog-Kaggle.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(build(), indent=1, ensure_ascii=False), encoding="utf8")
    print(path)
