"""Build the private Pilot 5 Kaggle notebook without embedding models."""
import json

from simulator.selfplay_notebook import ROOT, notebook

INTRO = """# Hog 2.6 · Pilot 5

Attach the private Pilot 3 self-play output (version 3). Use CPU with Internet off.

First reproduce the Economist regression on openings 40000–40099. Test replacing seed 2026's choices with the rules when they cost less, more or the same. These are diagnostic games only.

For each seed, compare the saved Pilot 3 model with two new 512-game runs. Both use efficiency scoring. Only the second rotates frozen Pilot 3 opponents into one quarter of games. Score all policies and the efficient tactical rules alone against Economist and Adaptive on the same fresh deals from both seats. Keep the resulting weights and reports private.
"""
SETTINGS = """INPUT = "/kaggle/input"
OUTPUT = "/kaggle/working/pilot5"
GAMES, PAIRS, FIRST_OPENING = 512, 100, 50000
"""
RUN = """result = run_pilot5(INPUT, OUTPUT, GAMES, PAIRS, FIRST_OPENING)
for contrast, groups in result["contrasts"].items():
    for opponent, row in groups.items():
        print(contrast, opponent, "score change", row["delta"]["score"], "95% interval", row["ci95"]["score"])
"""


def build():
    modules = ("arena", "efficiency", "learning", "evaluate", "challengers", "paired",
               "pilot4", "diagnose", "pilot5")
    return notebook(INTRO, SETTINGS, modules, RUN)


if __name__ == "__main__":
    path = ROOT / "local_data/CR-Vision-Hog-Pilot-5.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(build(), indent=1), encoding="utf8")
    print(path)
