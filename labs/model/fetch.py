"""Download a Modal run's scored outputs to data/runs/<run>/ for local reporting.

Fetch landmark rows, audits, cap cutoffs, settings, chosen epochs, per-seed predictions,
and fold and final tabular models for interpretation. Transformer models stay on the volume.
"""
import argparse
from pathlib import Path

import modal

from labs import config
from labs.model.pipeline import BASELINES, TRANSFORMERS
from labs.model.score import epoch_file, prediction_file

VOLUME = "labs-landmarks"


def outputs():
    """Volume paths the report needs, relative to the run directory."""
    paths = ["caps.json"]
    for partition in config.SETS:
        paths += [f"{partition}/landmarks.parquet", f"{partition}/audit.json"]
    for fold in [*range(1, config.FOLDS+1), 0]:
        models = f"models/{fold}"
        paths += [f"{models}/settings.json", f"{models}/{prediction_file()}"]
        for seed in config.SEEDS:
            for name in TRANSFORMERS:
                paths += [f"{models}/{prediction_file(seed, name)}", f"{models}/{epoch_file(seed, name)}"]
    return paths


def fetch(run):
    volume = modal.Volume.from_name(VOLUME)
    directory = config.RUNS_DIR / run
    paths = outputs()
    present = {Path(entry.path).name for entry in volume.listdir(f"/{run}")}
    if "run.json" in present:
        paths.append("run.json")
    else:
        print(f"Run {run} has no run.json; the report will not name its commit.")
    for fold in range(config.FOLDS + 1):
        models = f"models/{fold}"
        present = {Path(entry.path).name for entry in volume.listdir(f"/{run}/{models}")}
        paths += [f"{models}/{name}.joblib" for name in BASELINES if f"{name}.joblib" in present]
    for path in paths:
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"".join(volume.read_file(f"/{run}/{path}")))
    return directory


def main():
    parser = argparse.ArgumentParser(description="Download a Modal run's scored outputs.")
    parser.add_argument("run", help="run id printed by labs.model.jobs")
    directory = fetch(parser.parse_args().run)
    print(f"Fetched to {directory}")


if __name__ == "__main__":
    main()
