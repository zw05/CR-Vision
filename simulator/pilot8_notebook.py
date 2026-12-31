"""Build the private CPU comparison on frozen Pilot 5 checkpoints."""
import json

from simulator.selfplay_notebook import ROOT, notebook

INTRO = """# Hog 2.6 · Pilot 8

Attach only private Pilot 5 version 1. Run on private CPU with Internet off.
The primary comparison is waiting minus defense-only score on the two new
opponents. Pair both seats and all three frozen seeds within each opening.
Compare defense against rules and unchanged PPO separately. Examine the old
combined spending rule, hand rotation and subsequent damage on Punish and Cascade.
"""
SETTINGS = """INPUT = "/kaggle/input"
OUTPUT = "/kaggle/working/pilot8"
PAIRS, FIRST_OPENING = 100, 81000
"""
RUN = """result = run_pilot8(INPUT, OUTPUT, PAIRS, FIRST_OPENING)
for label, comparisons in result["contrasts"].items():
    for name in result["groups"]:
        row = comparisons[name]
        print(label, name, row["delta"]["score"], row["ci95"]["score"])
"""


def build():
    modules = ("arena", "efficiency", "learning", "evaluate", "challengers", "paired",
               "pilot4", "diagnose", "pilot5", "overrides", "unseen", "pilot6",
               "selective", "rivals7", "pilot7", "waiting", "rivals8", "pilot8")
    return notebook(INTRO, SETTINGS, modules, RUN)


if __name__ == "__main__":
    path = ROOT / "local_data/CR-Vision-Hog-Pilot-8.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build(), indent=1), encoding="utf8")
    print(path)
