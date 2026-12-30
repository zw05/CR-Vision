"""Build a self-contained notebook from the same modules exercised by offline tests."""
import json

from data_pipeline.decks import HOG
from data_pipeline.hog_notebook import ROOT, cell

INTRO = """# Hog 2.6 self-play pilot

Run all on CPU with Internet disabled and no inputs. Both players learn through a single shared policy in an abstract two-lane simulation. The rules and card effects are synthetic. No gameplay data or credentials are needed.

Training starts from scratch. Each benchmark plays both seats on every fresh opening. Scores describe only this simulator. The saved policy, one reproducible match and the full metrics are under `selfplay/`.
"""
RUN = """report = run_pilot(OUTPUT, SEED, GAMES, PAIRS)
print("Training decisions", report["training"]["decisions"], "Updates", report["training"]["updates"])
print(json.dumps({k: report[k] for k in ("before", "after")}, indent=2))
"""


def build():
    cells = [cell("intro", INTRO, "markdown"),
             cell("settings", 'SEED, GAMES, PAIRS = 26, 512, 50\nOUTPUT = "/kaggle/working/selfplay"\n'),
             cell("deck", f"HOG = {HOG!r}\n")]
    for name in ("arena", "learning", "evaluate", "pilot"):
        source = (ROOT / f"simulator/{name}.py").read_text(encoding="utf8")
        source = source.partition('if __name__ == "__main__":')[0]
        cells.append(cell(name, "".join(line for line in source.splitlines(True)
                                       if not line.startswith(("from simulator.", "from data_pipeline.")))))
    cells.append(cell("run", RUN))
    kernel = dict(name="python3", display_name="Python 3", language="python")
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=kernel), cells=cells)


if __name__ == "__main__":
    path = ROOT / "local_data/CR-Vision-Hog-Self-Play.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(build(), indent=1), encoding="utf8")
    print(path)
