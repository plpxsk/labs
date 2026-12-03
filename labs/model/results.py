"""Build a short, figure-first results report from a fetched run.

Writes results.md and results-*.png to docs/reports/.
Usage: python -m labs.model.results data/runs/<run> [--reports docs/reports]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
from tabulate import tabulate

from labs import config
from labs.model.evaluate import ensemble, evaluate
from labs.model.features import LABS, training_fold
from labs.model import figures
from labs.model.interpret import interpret
from labs.model.pipeline import MODELS, PLOT_ORDER, TRANSFORMERS
from labs.model.score import epoch_file
from labs.model.weights import survival

SAMPLES = ("Development", "Holdout")
HORIZON = config.HORIZON_DAYS
DAYS = [f"day {day}" for day in config.LANDMARKS]
# Column names for the rows returned by evaluate().
METRICS = ["day", "model", "auc", "auc_low", "auc_high", "ap", "brier", "scaled_brier", "scaled_brier_low",
           "scaled_brier_high", "intercept", "slope", "small"]


def table(rows, headers):
    return tabulate(rows, headers=headers, tablefmt="github", floatfmt=".3f", missingval="—").replace("nan", "NE") + "\n"


def estimate(point, low, high, small=""):
    """Point estimate with its 95% interval; * marks fewer than 20 deaths or survivors."""
    if np.isnan(point):
        return "NE"
    return f"{point:.2f} [{low:.2f}, {high:.2f}]" + ("*" if small else "")


def auc(row):
    return estimate(row["auc"], row["auc_low"], row["auc_high"], row["small"])


def brier(row):
    return estimate(row["scaled_brier"], row["scaled_brier_low"], row["scaled_brier_high"], row["small"])


def slopes(metrics):
    """Calibration slope per model and landmark, development / holdout in one cell."""
    lookup = {(r["sample"], r["model"], r["day"]): r["slope"] for r in metrics.iter_rows(named=True)}
    def cell(name, day):
        return " / ".join("NE" if np.isnan(s) else f"{s:.2f}" for s in (lookup[sample, name, day] for sample in SAMPLES))
    return table([[name, *[cell(name, day) for day in config.LANDMARKS]] for name in MODELS], ["model", *DAYS])


def by_landmark(metrics, sample, cell):
    """One row per model and one column per landmark."""
    rows = metrics.filter(pl.col("sample") == sample)
    lookup = {(r["model"], r["day"]): r for r in rows.iter_rows(named=True)}
    return table([[name, *[cell(lookup[name, day]) for day in config.LANDMARKS]] for name in MODELS],
                 ["model", *DAYS])


def save_with_legend(fig, path):
    entries = {}
    for ax in fig.axes:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles))
    if entries:
        fig.legend(list(entries.values()), list(entries), ncols=len(entries), loc="lower center")
    fig.tight_layout(rect=(0, figures.FIGURE_LEGEND_MARGIN, 1, 1))
    fig.savefig(path)
    plt.close(fig)


@figures.figure_style()
def plot_survival(partitions, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.8), sharey=True)
    fig.suptitle("Kaplan–Meier mortality after landmark", x=.08, ha="left", fontsize=figures.FIGURE_TITLE_SIZE, fontweight=figures.FIGURE_TITLE_WEIGHT)
    for title, frame, ax in zip(SAMPLES, partitions, axes):
        for day, color, linestyle in zip(config.LANDMARKS, figures.FIGURE_LANDMARKS, figures.FIGURE_LINESTYLES):
            rows = frame.filter(pl.col("landmark") == day)
            km = survival(rows)
            times = np.r_[0, np.unique(rows["time"].filter(rows["time"] <= HORIZON)), HORIZON]
            ax.step(times, 1-km(times), where="post", label=f"Day {day}",
                    color=color, linestyle=linestyle, linewidth=1.55)
        ax.set(title=title, xlabel="Days after landmark", xlim=(0, HORIZON), ylim=(0, None),
               xticks=sorted({0, HORIZON, *(day for day in config.LANDMARKS if 0 < day < HORIZON)}))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y")
    axes[0].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[0].set_ylabel("Cumulative mortality")
    save_with_legend(fig, path)


@figures.figure_style()
def plot_coverage(partitions, path):
    """Share of patients at each landmark with at least one result for each lab."""
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 5.75), sharey=True, layout="constrained")
    fig.suptitle("Lab coverage by landmark", fontsize=figures.FIGURE_TITLE_SIZE, fontweight=figures.FIGURE_TITLE_WEIGHT)
    for title, frame, ax in zip(SAMPLES, partitions, axes):
        shares = np.zeros((len(LABS), len(config.LANDMARKS)))
        for j, day in enumerate(config.LANDMARKS):
            sequences = frame.filter(pl.col("landmark") == day)["sequence"].to_list()
            observed = [np.isfinite(np.asarray(s, dtype=float)).any(axis=0) for s in sequences if s]
            shares[:, j] = np.sum(observed, axis=0) / len(sequences)
        image = figures.heatmap(ax, shares, figures.FIGURE_COVERAGE, 0, 1, figures.lab_labels(LABS), config.LANDMARKS)
        ax.set_title(title)
    figures.colorbar(fig, image, axes, "Share with at least one result", percent=True)
    fig.savefig(path)
    plt.close(fig)


@figures.figure_style()
def plot_metric(metrics, column, label, reference, path):
    """One metric with its 95% interval for each model at each landmark, one panel per sample."""
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.8), sharey=True)
    fig.suptitle(f"{label} by landmark", x=.08, ha="left", fontsize=figures.FIGURE_TITLE_SIZE, fontweight=figures.FIGURE_TITLE_WEIGHT)
    fig.text(.98, .96, "Points and 95% patient-bootstrap intervals", ha="right", va="top")
    offsets = np.linspace(-.29, .29, len(MODELS))
    colors = dict(zip(MODELS, figures.FIGURE_MODELS))
    for title, ax in zip(SAMPLES, axes):
        for name, offset in zip(PLOT_ORDER, offsets):
            color = colors[name]
            rows = metrics.filter((pl.col("sample") == title) & (pl.col("model") == name)).sort("day")
            points, lows, highs = (rows[c].to_numpy() for c in (column, f"{column}_low", f"{column}_high"))
            x = np.arange(len(rows)) + offset
            ax.vlines(x, lows, highs, color=color, linewidth=.95, alpha=.83)
            ax.plot(x, points, "o", color=color, markersize=4.5, label=model_label(name))
        ax.axhline(reference, color=figures.FIGURE_REFERENCE, ls="--", linewidth=.9)
        ax.set(xticks=range(len(DAYS)), xticklabels=config.LANDMARKS, xlabel="Landmark (days)", title=title)
        ax.grid(axis="y")
    axes[0].set_ylabel(label)
    save_with_legend(fig, path)


def model_label(name):
    return "XGBoost" if name == "xgboost" else name.replace("-", " ").capitalize()


@figures.figure_style()
def plot_calibration(curves, title, path, upper=1):
    fig, axes = plt.subplots(1, len(curves), figsize=(10.3, 3.4), sharex=True, sharey=True, squeeze=False)
    fig.suptitle(f"{title} calibration", x=.08, ha="left", fontsize=figures.FIGURE_TITLE_SIZE, fontweight=figures.FIGURE_TITLE_WEIGHT)
    colors = dict(zip(MODELS, figures.FIGURE_MODELS))
    for (day, models), ax in zip(curves.items(), axes[0]):
        ax.set(title=f"Day {day}", xlabel="Predicted risk", xlim=(0, upper), ylim=(0, upper), aspect="equal")
        ax.plot([0, upper], [0, upper], color=figures.FIGURE_REFERENCE, ls="--", linewidth=.9)
        ax.grid(axis="y")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for name in filter(models.__contains__, PLOT_ORDER):
            predicted, observed = models[name]
            ax.plot(predicted, observed, ".-", color=colors[name], label=model_label(name), linewidth=1.2)
    axes[0, 0].set_ylabel("Observed risk")
    save_with_legend(fig, path)


def landmarks(partitions):
    """Eligible patients, outcomes and Kaplan–Meier mortality per sample and landmark."""
    rows = []
    for title, frame in zip(SAMPLES, partitions):
        for day in config.LANDMARKS:
            subset = frame.filter(pl.col("landmark") == day)
            labels = subset["label"]
            rows.append([title, day, len(subset), labels.sum(), (labels == 0).sum(), labels.null_count(),
                         1-survival(subset)(HORIZON)])
    return rows


def audits(root):
    rows = []
    for title, partition in zip(SAMPLES, config.SETS):
        audit = json.loads((root / partition / "audit.json").read_text())
        rows.append([title, audit["patients"], audit["excluded"], audit["followup_after_death"], audit["early_deaths"]])
    return rows


def censoring(development, frames):
    """One row per sample and landmark; development pools the out-of-fold weights."""
    rows = []
    for title, partition, frame in zip(SAMPLES, config.SETS, frames):
        folds = range(1, config.FOLDS+1) if partition == "train" else [0]
        for day in config.LANDMARKS:
            g = [survival(training_fold(development, fold).filter(pl.col("landmark") == day), reverse=True)(HORIZON)
                 for fold in folds]
            w = frame.filter(pl.col("landmark") == day).drop_nulls("label")["weight"].to_numpy()
            rows.append([title, day, np.mean(g), np.median(w), w.max(), round(w.sum()**2/(w@w))])
    return rows


def epochs(root):
    """Fine-tuning epochs chosen in each fold, listed per seed."""
    rows = []
    for fold in [*range(1, config.FOLDS+1), 0]:
        directory = root / "models" / str(fold)
        rows.append([fold or "final", *[" / ".join(str(json.loads((directory / epoch_file(seed, name)).read_text()))
                                                   for seed in config.SEEDS) for name in TRANSFORMERS]])
    return rows


def provenance(root):
    """Name the run and code version, from run.json when the run recorded it."""
    path = root / "run.json"
    if not path.exists():
        return f"run `{root.name}`, code version not recorded"
    run = json.loads(path.read_text())
    state = ", uncommitted changes" if run["dirty"] else ""
    return f"run `{run['run']}` (commit `{run['commit']}`{state}, started {run['started']})"


def predictions(root, partitions):
    """Seed-averaged predictions: out-of-fold for development, final models for the holdout."""
    frames = [pl.concat([ensemble(root / "models" / str(i)) for i in range(1, config.FOLDS+1)]),
              ensemble(root / "models/0")]
    keys = ["patient_id", "landmark", "fold", "label", "time", "event"]
    for partition, frame, expected in zip(config.SETS, frames, partitions):
        if not frame.select(keys).sort(keys[:2]).equals(expected.select(keys).sort(keys[:2])):
            raise ValueError(f"Incomplete or mismatched predictions for {partition}")
        frame.write_parquet(root / partition / "predictions.parquet")
    return frames


def report(root, reports):
    """Build the report from a fetched run directory and write it, with figures, to reports."""
    reports.mkdir(parents=True, exist_ok=True)
    partitions = [pl.read_parquet(root / p / "landmarks.parquet") for p in config.SETS]
    frames = predictions(root, partitions)
    evaluations = [evaluate(frame) for frame in frames]
    maximum = max((float(value) for _, curves in evaluations for models in curves.values()
                   for pair in models.values() for series in pair for value in series if np.isfinite(value)),
                  default=1)
    upper = min(1, np.ceil((maximum + .02) * 10) / 10)
    parts = []
    for title, partition, (scores, curves) in zip(SAMPLES, config.SETS, evaluations):
        plot_calibration(curves, title, reports / f"results-calibration-{partition}.png", upper)
        parts.append(pl.DataFrame(scores, schema=METRICS, orient="row").with_columns(sample=pl.lit(title)))
    metrics = pl.concat(parts)
    plot_survival(partitions, reports / "results-cohort.png")
    plot_coverage(partitions, reports / "results-coverage.png")
    plot_metric(metrics, "auc", "Weighted AUC", .5, reports / "results-auc.png")
    plot_metric(metrics, "scaled_brier", "Scaled Brier", 0, reports / "results-brier.png")
    interpret(frames[0], frames[1], reports, root / "models", *partitions)

    text = f"""# Two-year mortality after treatment landmarks

Generated by `make report` from {provenance(root)}. Do not edit by hand.

- **Development** uses out-of-fold predictions and gives the primary estimates. **Holdout** uses the final models and confirms them.
- Brackets are 95% patient-bootstrap intervals over 1,000 draws. `*` marks fewer than 20 deaths or survivors. NE is inestimable.

## Cohort

![Kaplan–Meier mortality after each landmark](results-cohort.png)

Each line follows patients who were alive and still in the study at that landmark. It shows the estimated percentage who died over the next two years, accounting for patients whose follow-up ended early.

{table(landmarks(partitions), ["sample", "day", "eligible", "deaths", "survivors", "censored", "KM mortality"])}
## Discrimination

![Weighted AUC by model and landmark](results-auc.png)

**Development AUC**

{by_landmark(metrics, "Development", auc)}
**Holdout AUC**

{by_landmark(metrics, "Holdout", auc)}
## Calibration

Scaled Brier above 0 beats a constant prediction at the event rate. A calibration slope below 1 means predictions are too extreme.

![Scaled Brier by model and landmark](results-brier.png)

**Development scaled Brier**

{by_landmark(metrics, "Development", brier)}
**Holdout scaled Brier**

{by_landmark(metrics, "Holdout", brier)}
**Calibration slope (development / holdout)**

{slopes(metrics)}
![Development calibration by risk quintile](results-calibration-train.png)

![Holdout calibration by risk quintile](results-calibration-holdout.png)

## Lab masking

The plot shows AUC lost by the transformer when one lab is removed. [Masking intervals and baseline model interpretation](interpret.md).

![Development and holdout AUC loss after masking one lab](interpret.png)

## Details

**Audit**

{table(audits(root), ["sample", "patients", "excluded", "follow-up after death", f"died before day {config.LANDMARKS[0]}"])}
**Lab coverage**

![Share of patients with each lab by landmark](results-coverage.png)

**Censoring.** G({HORIZON}) is the probability of remaining uncensored, from training patients. ESS is the effective sample size of the weights.

{table(censoring(partitions[0], frames), ["sample", "day", f"G({HORIZON})", "median weight", "max weight", "ESS"])}
**Fine-tuning epochs** chosen from {", ".join(map(str, config.EPOCHS))}, for seeds {" / ".join(map(str, config.SEEDS))}.

{table(epochs(root), ["fold", *TRANSFORMERS])}
**All metrics**

{table(metrics.select("sample", "day", "model", "auc", "ap", "brier", "scaled_brier", "intercept", "slope", "small").rows(),
       ["sample", "day", "model", "AUC", "AP", "Brier", "scaled Brier", "intercept", "slope", "small"])}"""
    (reports / "results.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description="Build docs/reports/results.md from a fetched run.")
    parser.add_argument("run", type=Path, help="fetched run directory, such as data/runs/<run>")
    parser.add_argument("--reports", type=Path, default=config.REPORTS_DIR, help="output folder")
    args = parser.parse_args()
    report(args.run, args.reports)
    print(f"Wrote {args.reports / 'results.md'}")


if __name__ == "__main__":
    main()
