"""Compare one outside model's day-30 holdout risks with the trained models of a local run.

Used by the Muse and TabPFN-4 comparisons. Each script supplies its model's risks by patient
and writes its own report text.
"""

import matplotlib.pyplot as plt
import polars as pl
from sklearn.metrics import roc_auc_score

from labs import config
from labs.model import figures
from labs.model.evaluate import auc_draws, bootstrap, ensemble, interval
from labs.model.pipeline import PLOT_ORDER
from labs.model.results import model_label

DAY = 30


def trained(run):
    """The trained models' day-30 holdout predictions, with each patient's label, fold and censoring weight."""
    return ensemble(run / "models/0").filter(pl.col("landmark") == DAY)


def known_rows(frame):
    """Rows with a known outcome, which are the only ones that count toward AUC."""
    return frame.filter(pl.col("weight") > 0).drop_nulls("label")


def auc(frame, names):
    """Weighted AUC with a 95% patient-bootstrap interval for the outside models, then each trained model."""
    known = known_rows(frame)
    index, counts = bootstrap(frame)
    y, w = known["label"].to_numpy(), known["weight"].to_numpy()
    draws = counts[:, [index[patient] for patient in known["patient_id"]]] * w
    metrics = []
    for model in (*names, *PLOT_ORDER):
        p = known[model].to_numpy()
        metrics.append((model, roc_auc_score(y, p, sample_weight=w), *interval(auc_draws(y, p, draws))))
    return metrics


def plot_auc(metrics, colors, path):
    """Match the style of results-auc.png, with only the outside models coloured, in the order of colors."""
    with figures.figure_style():
        fig, ax = plt.subplots(figsize=(9, 3.8))
        fig.suptitle(f"Weighted AUC at day {DAY}, holdout", x=.08, ha="left",
                     fontsize=figures.FIGURE_TITLE_SIZE, fontweight=figures.FIGURE_TITLE_WEIGHT)
        fig.text(.98, .96, "Points and 95% patient-bootstrap intervals", ha="right", va="top")
        points = (*colors, *[figures.FIGURE_REFERENCE] * (len(metrics) - len(colors)))
        for i, ((_, value, low, high), point) in enumerate(zip(metrics, points, strict=True)):
            ax.vlines(i, low, high, color=point, linewidth=.95, alpha=.83)
            ax.plot(i, value, "o", color=point, markersize=4.5)
        ax.axhline(.5, color=figures.FIGURE_REFERENCE, ls="--", linewidth=.9)
        # Outside models keep their own names, such as TabPFN-4.
        labels = [row[0] if i < len(colors) else model_label(row[0]).replace(" ", "\n")
                  for i, row in enumerate(metrics)]
        ax.set(xticks=range(len(metrics)), xticklabels=labels, ylabel="Weighted AUC")
        ax.grid(axis="y")
        fig.tight_layout(rect=(0, 0, 1, .97))
        fig.savefig(path)
        plt.close(fig)


def auc_table(metrics):
    return ["| Model | Weighted AUC | 95% interval |", "| --- | ---: | ---: |",
            *[f"| {model} | {value:.3f} | {low:.3f}–{high:.3f} |" for model, value, low, high in metrics]]


def agreement(frame, name):
    """Spearman rank agreement of the outside model with each trained model."""
    return {model: frame.select(pl.corr(name, model, method="spearman")).item() for model in PLOT_ORDER}


def risk_table(frame, name, rank):
    """Spread of each model's predicted risks, and its rank agreement with the outside model."""
    def row(model):
        p = frame[model]
        together = "—" if model == name else f"{rank[model]:.2f}"
        return (f"| {model} | {p.mean():.2f} | {p.median():.2f} | {p.quantile(.25):.2f}–{p.quantile(.75):.2f} "
                f"| {p.min():.2f}–{p.max():.2f} | {together} |")

    return [f"| Model | Mean | Median | 25–75% | Min–max | Rank agreement with {name} (Spearman) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            *[row(model) for model in (name, *PLOT_ORDER)]]


def write(filename, lines):
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / filename).write_text("\n".join(lines))
