"""Run one isolated production analysis on Modal and fetch its scored outputs.

Build the report locally afterwards with `python -m labs.model.results data/runs/<run>`.
"""
import json
import subprocess
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import modal
import polars as pl

from labs import config
from labs.model.fetch import VOLUME, fetch
from labs.model.pipeline import TRANSFORMERS
from labs.model.resources import CORES, GPU, cpu_image, gpu_image
from labs.model.score import prediction_file

SMOKE_FOLD = 1
SMOKE_PRETRAIN_EPOCHS = 2
SMOKE_EPOCHS = (1, 2)

app = modal.App("labs-landmarks")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
mount = Path("/analysis")
settings = dict(volumes={str(mount): volume}, timeout=14400)


@app.function(**settings, image=cpu_image, cpu=2)
def prepare(run, partition):
    from labs.model.features import build
    volume.reload()
    root = mount / run
    frame, histories, audit = build(partition, root)
    directory = root / partition
    frame.write_parquet(directory / "landmarks.parquet")
    if partition == "train":
        histories.write_parquet(directory / "histories.parquet")
    (directory / "audit.json").write_text(json.dumps(audit))
    volume.commit()


def worker(run, fold, seed, name, action, **fit_options):
    from labs.model.fit import fit
    from labs.model.score import score
    volume.reload()
    root = mount / run
    if action == "fit":
        fit(root, fold, seed, name, **fit_options)
    # Final models (fold 0) are scored only after the holdout is prepared.
    if fold or action == "score":
        score(root, fold, seed, name)
    volume.commit()


@app.function(**settings, image=cpu_image, cpu=CORES)
def tabular(run, fold, action):
    worker(run, fold, None, None, action)


@app.function(**settings, image=gpu_image, gpu=GPU, cpu=2, memory=8192, max_containers=config.GPU_LIMIT)
def sequence(run, fold, seed, name, action, smoke=False):
    fit_options = dict(pretrain_epochs=SMOKE_PRETRAIN_EPOCHS, epoch_candidates=SMOKE_EPOCHS) if smoke else {}
    worker(run, fold, seed, name, action, **fit_options)


def git(*args):
    return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def metadata(run):
    """Code version and settings, so a report can name what produced it."""
    values = {name: value for name, value in vars(config).items()
              if name.isupper() and isinstance(value, (int, float, str, tuple))}
    return dict(run=run, started=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                commit=git("rev-parse", "--short", "HEAD"), dirty=bool(git("status", "--porcelain")),
                config=values)


@app.local_entrypoint()
def main(smoke: bool = False):
    seeds = config.SEEDS[:1] if smoke else config.SEEDS
    run = f"smoke-{uuid4().hex}" if smoke else uuid4().hex
    print(f"Modal volume run: {run}", flush=True)
    manifest = metadata(run)
    if smoke:
        manifest["smoke"] = True
        manifest["fold"] = SMOKE_FOLD
        manifest["config"].update(SEEDS=seeds, PRETRAIN_EPOCHS=SMOKE_PRETRAIN_EPOCHS, EPOCHS=SMOKE_EPOCHS)
    with volume.batch_upload() as upload:
        upload.put_file(BytesIO(json.dumps(manifest, indent=2).encode()), f"/{run}/run.json")
        for partition in ("train",) if smoke else config.SETS:
            for table in ("patients", "outcomes", "labs", "visits"):
                filename = f"{partition}/{table}.parquet"
                upload.put_file(config.DATA_DIR / filename, f"/{run}/{filename}")
    prepare.remote(run, "train")
    def submit(fold, action):
        """One CPU container for the tabular models, one GPU container per transformer variant and seed."""
        return [tabular.spawn(run, fold, action),
                *[sequence.spawn(run, fold, seed, name, action, smoke) for seed in seeds for name in TRANSFORMERS]]
    folds = (SMOKE_FOLD,) if smoke else range(config.FOLDS + 1)
    calls = [call for fold in folds for call in submit(fold, "fit")]
    for call in calls:
        call.get()
    if smoke:
        files = [prediction_file(), *(prediction_file(seeds[0], name) for name in TRANSFORMERS)]
        for filename in files:
            path = f"/{run}/models/{SMOKE_FOLD}/{filename}"
            predictions = pl.read_parquet(BytesIO(b"".join(volume.read_file(path))))
            if predictions.is_empty():
                raise RuntimeError(f"Empty smoke predictions: {path}")
            print(f"Verified {predictions.height} prediction rows in {filename}", flush=True)
        print(f"Modal smoke test passed: {run}", flush=True)
        return
    prepare.remote(run, "holdout")
    for call in submit(0, "score"):
        call.get()
    directory = fetch(run)
    print(f"Fetched outputs to {directory}\nBuild the report with: python -m labs.model.results {directory}")
