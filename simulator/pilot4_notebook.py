"""Build an evaluation-only notebook. The input is a private Kaggle notebook output."""
import json

from simulator.selfplay_notebook import ROOT, notebook

INTRO = """# Hog 2.6 · Pilot 4

Attach the private Pilot 3 self-play notebook output (version 3). Run on CPU with Internet disabled. No training or model export.

For each checkpoint compare its learned correction on and off. The primary result is the difference in mean match score against two new opponents. A win scores 1, a draw 0.5 and a loss 0. Both seats share the same opening. Intervals resample openings, conditional on this set of trained models and opponents. Matches against tactics alone and a different frozen checkpoint are reported separately.
"""
SETTINGS = """INPUT = "/kaggle/input"
OUTPUT = "/kaggle/working/pilot4"
FIRST_OPENING, PAIRS = 40000, 100
"""
RUN = """report = run_pilot4(INPUT, OUTPUT, FIRST_OPENING, PAIRS)
print("Games", report["games"])
for label, item in {"primary": report["primary"], **report["by_opponent"]}.items():
    print(label, "rules", item["rules"]["score"], "PPO", item["trained"]["score"],
          "difference", item["delta"]["score"], "95% interval", item["ci95"]["score"])
"""


def build():
    return notebook(INTRO, SETTINGS, ("arena", "efficiency", "learning", "challengers", "paired", "pilot4"), RUN)


if __name__ == "__main__":
    path = ROOT / "local_data/CR-Vision-Hog-Pilot-4.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(build(), indent=1), encoding="utf8")
    print(path)
