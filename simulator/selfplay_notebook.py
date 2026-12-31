"""Build a self-contained notebook from the same modules exercised by offline tests."""
import json

from data_pipeline.decks import HOG
from data_pipeline.hog_notebook import ROOT, cell

INTRO = """# Hog 2.6 self-play · spending and defense

Run all on CPU with Internet disabled and no inputs. The rules and card effects are synthetic. No gameplay data or credentials are needed.

Both policies start from the same weights and prevent waits at 10 when a play is available. Compare version 2 with tactical scoring plus PPO trained against self-play, rush and counter opponents. Only learner actions enter PPO. All three evaluation opponents are held out. Each plays both seats on each opening. Replay 538 separately. See `selfplay/comparison.json` and each variant's checkpoint, replay and metrics.
"""
RUN = """comparison = compare_seeds(OUTPUT, SEEDS, GAMES, PAIRS, EVAL_SEED)
print("Seed | Variant | Opponent | Wins / Games | Near-full waits / Opportunities | Blocked / Blockable pressure | Longest playable wait")
for run in comparison["runs"]:
    for opponent, row in run["evaluation"].items():
        if opponent.startswith("vs_"):
            print(run["seed"], run["arm"], opponent, row["wins"], "/", row["games"],
                  row["near_full_waits"], "/", row["near_full_opportunities"],
                  row["blocked_pressure"], "/", row["blockable_pressure"], row["max_playable_wait_streak"])
"""


def notebook(intro, settings, modules, run):
    cells = [cell("intro", intro, "markdown"), cell("settings", settings),
             cell("deck", f"HOG = {HOG!r}\n")]
    for name in modules:
        source = (ROOT / f"simulator/{name}.py").read_text(encoding="utf8")
        source = source.partition('if __name__ == "__main__":')[0]
        cells.append(cell(name, "".join(line for line in source.splitlines(True)
                                       if not line.startswith(("from simulator.", "from data_pipeline.")))))
    cells.append(cell("run", run))
    kernel = dict(name="python3", display_name="Python 3", language="python")
    return dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=kernel), cells=cells)


def build():
    settings = ('SEEDS = [26, 1026, 2026]\nGAMES, PAIRS, EVAL_SEED = 512, 50, 20000\n'
                'OUTPUT = "/kaggle/working/selfplay"\n')
    return notebook(INTRO, settings, ("arena", "efficiency", "learning", "evaluate", "pilot"), RUN)


if __name__ == "__main__":
    path = ROOT / "local_data/CR-Vision-Hog-Self-Play.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(build(), indent=1), encoding="utf8")
    print(path)
