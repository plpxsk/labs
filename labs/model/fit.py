"""Persist partition-specific fitted models, including the clinical and lab scalers."""
import json
from pathlib import Path

import joblib
import polars as pl

from labs import config
from labs.model import estimators
from labs.model.features import training_fold
from labs.model.pipeline import BASELINES
from labs.model.score import epoch_file
from labs.model.timing import timed


def fit(root: Path, fold: int, seed: int | None = None, name: str | None = None, *,
        pretrain_epochs=config.PRETRAIN_EPOCHS, epoch_candidates=config.EPOCHS):
    """Fit the tabular models when seed is None, otherwise one transformer variant and seed."""
    train = training_fold(pl.read_parquet(root / "train/landmarks.parquet"), fold)
    directory = root / "models" / str(fold)
    directory.mkdir(parents=True, exist_ok=True)
    if seed is None:
        settings = {}
        for model_name in BASELINES:
            with timed(f"fold {fold} {model_name} selection and fit"):
                params = estimators.select(train, model_name)
                model = estimators.fit(train, model_name, params)
            joblib.dump(model, directory / f"{model_name}.joblib")
            settings[model_name] = params
        (directory / "settings.json").write_text(json.dumps(settings))
    else:
        import torch
        from labs.model.transformer import fit_variant
        if not torch.cuda.is_available():
            raise RuntimeError("Transformer production fits require CUDA")
        torch.set_float32_matmul_precision("high")
        histories = training_fold(pl.read_parquet(root / "train/histories.parquet"), fold)
        model, epochs = fit_variant(train, histories, seed, name, pretrain_epochs, epoch_candidates)
        torch.save(model, directory / f"{name}-{seed}.pt")
        (directory / epoch_file(seed, name)).write_text(json.dumps(epochs))
