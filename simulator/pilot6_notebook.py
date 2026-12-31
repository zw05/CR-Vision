"""Portable private Pilot 6 training and evaluation notebook."""
import json

from simulator.selfplay_notebook import ROOT, notebook

INTRO = """# Hog 2.6 · Pilot 6

Use CPU, Internet off, with only the private Pilot 5 notebook output attached. The original efficiency models are fixed comparison policies. Diagnostic replays use the familiar opponents on 50 previous openings.

Retrain from scratch under the revised reward with the same seeds, deals, training opponents and update counts. The primary comparison is revised minus Pilot 5 match score against Punish and Cascade. Compare both with efficient tactical rules alone. Familiar opponents are reported separately. Keep reports and weights private.
"""
SETTINGS = """INPUT = "/kaggle/input"
OUTPUT = "/kaggle/working/pilot6"
GAMES, PAIRS, FIRST_OPENING, DIAGNOSTIC_PAIRS = 512, 100, 60000, 50
"""
RUN = """result = run_pilot6(INPUT, OUTPUT, GAMES, PAIRS, FIRST_OPENING, DIAGNOSTIC_PAIRS)
print("Effect of reverting each class of decisions", result["overrides"])
for label, groups in result["contrasts"].items():
    for group, row in groups.items():
        print(label, group, "score change", row["delta"]["score"], "95% interval", row["ci95"]["score"])
"""


def build():
    modules = ("arena", "efficiency", "learning", "evaluate", "challengers", "paired",
               "pilot4", "diagnose", "pilot5", "overrides", "unseen", "pilot6")
    return notebook(INTRO, SETTINGS, modules, RUN)


if __name__ == "__main__":
    path = ROOT / "local_data/CR-Vision-Hog-Pilot-6.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(build(), indent=1), encoding="utf8")
    print(path)
