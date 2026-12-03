"""Score saved fold or final models once, then mask labs using the same encoder."""
import joblib
import polars as pl

from labs.model.estimators import predict
from labs.model.features import LABS, baseline_window, training_fold
from labs.model.pipeline import BASELINES
from labs.model.timing import timed
from labs.model.weights import weights

KEY = ["patient_id", "landmark"]
ROWS = [*KEY, "label", "event", "time", "fold", "weight"]  # Columns shared by every prediction file.


def prediction_file(seed=None, name=None):
    """Tabular models share one file; each transformer variant and seed has its own."""
    return "predictions-tabular.parquet" if seed is None else f"predictions-{name}-{seed}.parquet"


def epoch_file(seed, name):
    """Fine-tuning epochs chosen for one transformer variant and seed."""
    return f"epochs-{name}-{seed}.json"


def score(root, fold, seed=None, name=None):
    """Score tabular models when seed is None, otherwise one transformer variant and seed."""
    dev = pl.read_parquet(root / "train/landmarks.parquet")
    target = dev.filter(pl.col("fold") == fold) if fold else pl.read_parquet(root / "holdout/landmarks.parquet")
    train = training_fold(dev, fold)
    directory = root / "models" / str(fold)
    result = target.select(*KEY, "label", "event", "time", "fold").with_columns(
        pl.Series("weight", weights(train, target)))
    if seed is None:
        with timed(f"fold {fold} tabular scoring"):
            for model_name in BASELINES:
                model = joblib.load(directory / f"{model_name}.joblib")
                result = result.with_columns(pl.Series(model_name, predict(model, target, model_name)))
    else:
        import torch
        model = torch.load(directory / f"{name}-{seed}.pt", weights_only=False)
        frame = baseline_window(target) if name == "transformer-baseline" else target
        with timed(f"fold {fold} {name} seed {seed} scoring"):
            result = result.with_columns(pl.Series(name, model.predict(frame)))
        if name == "transformer":
            with timed(f"fold {fold} {name} seed {seed} lab masking"):
                for idx, lab in enumerate(LABS):
                    result = result.with_columns(pl.Series(lab, model.predict(frame, hidden_lab=idx)))
    result.write_parquet(directory / prediction_file(seed, name))
