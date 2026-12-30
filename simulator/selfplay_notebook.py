"""Build a self-contained notebook from the same modules exercised by offline tests."""
import json

from data_pipeline.decks import HOG
from data_pipeline.hog_notebook import ROOT, cell

INTRO = """# Hog 2.6 self-play · full-elixir comparison

Run all on CPU with Internet disabled and no inputs. Both players learn through a single shared policy in an abstract two-lane simulation. The rules and card effects are synthetic. No gameplay data or credentials are needed.

For each seed, train once with the original policy and once with waiting disabled at full elixir when a play is legal. Both start from the same weights. Play both seats on each held-out opening. Recheck opening 538 separately. Results cover only this simulator. See `selfplay/comparison.json` and the checkpoint, replay and metrics in each seed and variant folder.
"""
RUN = """comparison = compare_seeds(OUTPUT, SEEDS, GAMES, PAIRS, EVAL_SEED)
print("Seed | Variant | Opponent | Wins / Games | Full waits / Opportunities | Longest playable wait")
for run in comparison["runs"]:
    for opponent, row in run["evaluation"].items():
        if opponent.startswith("vs_"):
            print(run["seed"], run["arm"], opponent, row["wins"], "/", row["games"],
                  row["full_elixir_waits"], "/", row["full_elixir_opportunities"], row["max_playable_wait_streak"], sep=" ")
"""


def build():
    cells = [cell("intro", INTRO, "markdown"),
             cell("settings", 'SEEDS = [26, 1026, 2026]\nGAMES, PAIRS, EVAL_SEED = 512, 50, 10000\n'
                              'OUTPUT = "/kaggle/working/selfplay"\n'),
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
