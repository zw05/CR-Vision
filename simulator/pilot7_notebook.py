"""Portable CPU evaluation of frozen Pilot 5 policies with selective decisions."""
import json

from simulator.selfplay_notebook import ROOT, notebook

INTRO = """# Hog 2.6 · Pilot 7

Use private CPU with Internet disabled. Attach only Pilot 5 version 1. Hold the three efficiency checkpoints fixed. Compare the baseline, defense only, high-elixir tempo only, and both changes against the tactical rules on the same 100 deals in both seats.

The primary comparison is combined minus unchanged PPO on Siege and Blitz. Inspect familiar opponent scores, high-elixir waits and timely defense separately. No model training or personal gameplay is required.
"""
SETTINGS = """INPUT = "/kaggle/input"
OUTPUT = "/kaggle/working/pilot7"
PAIRS, FIRST_OPENING = 100, 71000
"""
RUN = """result = run_pilot7(INPUT, OUTPUT, PAIRS, FIRST_OPENING)
for label, comparisons in result["contrasts"].items():
    for name in result["groups"]:
        row = comparisons[name]
        print(label, name, "score change", row["delta"]["score"], "95% interval", row["ci95"]["score"])
for name, opponents in result["groups"].items():
    for arm in ("pilot5", "defense", "tempo", "combined"):
        rows = [variants[arm][opp] for variants in result["results"].values() for opp in opponents]
        print(name, arm, "waits at 8+", sum(r["waits_at_eight_or_more"] for r in rows),
              "games", sum(r["games"] for r in rows), "timely blocks", sum(r["timely_defenses"] for r in rows),
              "available", sum(r["defense_opportunities"] for r in rows))
"""


def build():
    modules = ("arena", "efficiency", "learning", "evaluate", "challengers", "paired",
               "pilot4", "diagnose", "pilot5", "overrides", "unseen", "pilot6",
               "selective", "rivals7", "pilot7")
    return notebook(INTRO, SETTINGS, modules, RUN)


if __name__ == "__main__":
    path = ROOT / "local_data/CR-Vision-Hog-Pilot-7.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build(), indent=1), encoding="utf8")
    print(path)
