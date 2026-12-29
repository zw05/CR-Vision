"""Run all offline checks from the project root."""
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run(*args):
    print("+", *args, flush=True)
    subprocess.run(args, check=True)


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def check_imports(folder):
    for name, source, match, count in [
        ("web", "tests/web/recording.json", "synthetic-web", 3),
        ("practice", "simulator/reference.json", "test-reference", 41),
    ]:
        path = Path(folder) / (name + ".jsonl")
        run(sys.executable, "-B", "data_pipeline/importer.py", source, path, "--match-id", match)
        batch = rows(path)
        if len(batch) != count or any(r["training_eligible"] is not False for r in batch):
            raise ValueError(f"unexpected count or eligibility in {name}")
        example = Path("examples") / (name + "-import.jsonl")
        if example.exists() and batch != rows(example):
            raise ValueError(f"{name} differs from review package")
        if name == "web":
            if [r["obs"]["elixir"] for r in batch] != [0, None, 5] or (
                batch[-1]["t_ms"], batch[-1]["target"]["action"]
            ) != (12400, "Cannon"):
                raise ValueError("annotation values changed")
        os.environ["CR_CHECK_FILE"] = str(path)
        run("pwsh", "-NoProfile", "-Command",
            "$ErrorActionPreference='Stop'; Get-Content -LiteralPath $env:CR_CHECK_FILE | "
            "ForEach-Object { if (!(Test-Json -Json $_ -SchemaFile data_pipeline/schema.json)) "
            "{ throw 'decision.v1 mismatch' } }")


if __name__ == "__main__":
    run("node", "test.cjs")
    run("node", "--test", "tests/simulator/regression.test.cjs", "tests/web/dashboard.cjs")
    for suite in ("importer", "vision", "evaluation", "storage"):
        run(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/" + suite, "-v")
    with TemporaryDirectory(dir=".") as folder:
        check_imports(folder)
    print("All offline checks passed.")
