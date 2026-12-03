"""Average seed predictions and evaluate each model with patient-bootstrap intervals."""
import numpy as np
import polars as pl
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from labs import config
from labs.model.features import LABS
from labs.model.pipeline import MODELS, TRANSFORMERS
from labs.model.score import KEY, ROWS, prediction_file


def ensemble(directory):
    """Tabular predictions plus transformer predictions averaged over seeds."""
    frame = pl.read_parquet(directory / prediction_file()).sort(KEY)
    fields = [*TRANSFORMERS, *LABS]
    arrays = []
    for seed in config.SEEDS:
        parts = []
        for name in TRANSFORMERS:
            part = pl.read_parquet(directory / prediction_file(seed, name)).sort(KEY)
            if not frame.select(*KEY, "label", "weight").equals(part.select(*KEY, "label", "weight")):
                raise ValueError(f"{name} seed {seed} predictions do not match tabular evaluation rows")
            parts.append(part.drop(ROWS))
        columns = {column.name: column for part in parts for column in part.iter_columns()}
        arrays.append(np.column_stack([columns[field] for field in fields]))
    return frame.hstack(pl.DataFrame(np.mean(arrays, axis=0), schema=fields, orient="row"))


def bootstrap(frame, draws=1000):
    """One multiplicity vector per draw, shared across landmarks and models."""
    patients = frame.select("patient_id", "fold").unique().sort("patient_id")
    index = {pid: i for i, pid in enumerate(patients["patient_id"])}
    counts = np.zeros((draws, len(index)), dtype=np.int16)
    rng = np.random.default_rng(0)
    for group in patients.partition_by("fold"):
        ids = [index[p] for p in group["patient_id"]]
        counts[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=draws)
    return index, counts


def auc_draws(y, p, w):
    """Compute a weighted Mann–Whitney AUC per draw, giving ties half credit."""
    order = np.argsort(p)
    starts = np.r_[0, np.flatnonzero(np.diff(p[order]))+1]
    pos = np.add.reduceat(w[:, order]*y[order], starts, axis=1)
    neg = np.add.reduceat(w[:, order]*(1-y[order]), starts, axis=1)
    denom = pos.sum(axis=1)*neg.sum(axis=1)
    numerator = (pos*(np.cumsum(neg, axis=1)-.5*neg)).sum(axis=1)
    return np.divide(numerator, denom, out=np.full(len(w), np.nan), where=denom > 0)


def calibration_curve(y, p, w, bins=5):
    """Weighted mean predicted and observed risk in equal-size bins of predicted risk."""
    groups = np.array_split(np.argsort(p), min(bins, len(p)))
    return ([np.average(p[g], weights=w[g]) for g in groups],
            [np.average(y[g], weights=w[g]) for g in groups])


def scaled_brier_draws(y, p, w):
    """Scaled Brier score per draw: 1 minus Brier over that of a constant at the weighted event rate."""
    total = w.sum(axis=1)
    brier, rate = w @ (y-p)**2 / total, w @ y / total
    return 1 - brier/(rate*(1-rate))


def interval(draws):
    return np.nanquantile(draws, [.025, .975])


def evaluate(frame):
    """Per-model metrics with 95% patient-bootstrap intervals, and calibration curves, at each landmark.

    Each metric row is: landmark, model, AUC, AUC low, AUC high, average precision, Brier,
    scaled Brier, scaled Brier low, scaled Brier high, calibration intercept, calibration slope, small.
    """
    index, counts = bootstrap(frame)
    metrics, curves = [], {}
    for day in config.LANDMARKS:
        rows = frame.filter(pl.col("landmark") == day)
        known = rows.filter(pl.col("weight") > 0).drop_nulls("label")
        curves[day] = {}
        if not rows["weight"].is_finite().all() or known["label"].n_unique() < 2:
            metrics.extend([day, name, *[np.nan]*10, ""] for name in MODELS)
            continue
        y, w = known["label"].to_numpy(), known["weight"].to_numpy()
        rate = np.average(y, weights=w)
        small = "yes" if min(y.sum(), len(y)-y.sum()) < 20 else ""
        samples = counts[:, [index[p] for p in known["patient_id"]]] * w
        for name in MODELS:
            p = known[name].to_numpy()
            brier = np.average((y-p)**2, weights=w)
            x = logit(np.clip(p, 1e-7, 1-1e-7))[:, None]
            recalibration = LogisticRegression(C=np.inf, max_iter=1000).fit(x, y, sample_weight=w)
            metrics.append([day, name, roc_auc_score(y, p, sample_weight=w), *interval(auc_draws(y, p, samples)),
                            average_precision_score(y, p, sample_weight=w), brier, 1-brier/(rate*(1-rate)),
                            *interval(scaled_brier_draws(y, p, samples)), recalibration.intercept_[0],
                            recalibration.coef_[0, 0], small])
            curves[day][name] = calibration_curve(y, p, w)
    return metrics, curves
