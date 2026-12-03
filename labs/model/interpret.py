"""Report transformer lab masking and fitted baseline model summaries."""
from textwrap import fill

import joblib
import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from sklearn.metrics import roc_auc_score
from tabulate import tabulate

from labs import config
from labs.model import figures
from labs.model.evaluate import auc_draws, bootstrap
from labs.model.features import LABS
from labs.model.pipeline import BASELINES, columns

COLUMNS = [*map(str, config.LANDMARKS), "pooled"]


def importance(frame):
    """Full minus masked AUC per lab: point estimates and 95% patient-bootstrap bounds.

    The last column averages the landmarks, using the same draws so a patient's rows move together.
    """
    index, counts = bootstrap(frame)
    shape = (len(LABS), len(config.LANDMARKS))
    points, draws = np.full(shape, np.nan), np.full((*shape, len(counts)), np.nan)
    for i, day in enumerate(config.LANDMARKS):
        rows = frame.filter(pl.col("landmark") == day)
        known = rows.filter(pl.col("weight") > 0).drop_nulls("label")
        if not rows["weight"].is_finite().all() or known["label"].n_unique() < 2:
            continue
        y, w = known["label"].to_numpy(), known["weight"].to_numpy()
        samples = counts[:, [index[p] for p in known["patient_id"]]] * w
        full = roc_auc_score(y, known["transformer"], sample_weight=w)
        full_draws = auc_draws(y, known["transformer"].to_numpy(), samples)
        for j, lab in enumerate(LABS):
            points[j, i] = full - roc_auc_score(y, known[lab], sample_weight=w)
            draws[j, i] = full_draws - auc_draws(y, known[lab].to_numpy(), samples)
    points = np.column_stack([points, points.mean(axis=1)])
    draws = np.concatenate([draws, draws.mean(axis=1, keepdims=True)], axis=1)
    low, high = np.nanquantile(draws, [.025, .975], axis=2)
    return points, low, high


def section(title, estimates):
    cells = [[f"{p:.3f} ({lo:.3f}, {hi:.3f})" for p, lo, hi in zip(*row)] for row in zip(*estimates)]
    return f"\n## {title}\n\n" + tabulate([[lab, *row] for lab, row in zip(LABS, cells)],
                                          headers=["lab", *COLUMNS], tablefmt="github") + "\n"


def baseline_features(name, model):
    features = columns(name)
    if name != "agglomerate":
        return features
    groups = model.named_steps["columntransformer"].named_transformers_["groups"].labels_
    pooled = ["Mean of " + ", ".join(lab for lab, group in zip(LABS, groups, strict=True) if group == index)
              for index in np.unique(groups)]
    return [*features[:-len(LABS)], *pooled]


def fitted_models(directory, name):
    """Load the final fit and any development-fold fits available locally."""
    models = {}
    for fold in range(config.FOLDS + 1):
        path = directory / str(fold) / f"{name}.joblib"
        if path.is_file():
            models[fold] = joblib.load(path)
    return models


def shap_values(model, inputs):
    from xgboost import DMatrix

    booster = model.steps[-1][1].get_booster()
    return booster.predict(DMatrix(inputs), pred_contribs=True)[:, :-1]


def shap_summaries(inputs, contributions):
    contrasts = np.full(inputs.shape[1], np.nan)
    for i, (feature, attribution) in enumerate(zip(inputs.T, contributions.T, strict=True)):
        observed = feature[np.isfinite(feature)]
        levels = np.unique(observed)
        if len(levels) < 2:
            continue
        low, high = levels if len(levels) == 2 else np.quantile(observed, [.25, .75])
        if low < high:
            contrasts[i] = attribution[feature >= high].mean() - attribution[feature <= low].mean()
    return np.abs(contributions).mean(axis=0), contrasts


def feature_label(feature):
    if feature.endswith("_flag"):
        return f"{figures.lab_labels([feature[:-5]])[0]} recorded"
    if feature.startswith("Mean of "):
        labs = feature.removeprefix("Mean of ").split(", ")
        return fill("Mean of " + ", ".join(figures.lab_labels(labs)), width=34)
    if feature.startswith("ecog_"):
        return "ECOG " + feature.removeprefix("ecog_")
    return figures.lab_labels([feature])[0]


def xgboost_estimates(models, features, dev, holdout):
    """SHAP summaries split like the transformer masking: fold fits on their left-out patients, final fit on holdout.

    Keys are fold numbers, with 0 for the final fit on holdout.
    """
    estimates = {}
    for fold, model in models.items():
        inputs = dev.filter(pl.col("fold") == fold).select(features).to_numpy()
        if fold and len(inputs):
            estimates[fold] = shap_summaries(inputs, shap_values(model, inputs))
    inputs = holdout.select(features).to_numpy()
    estimates[0] = shap_summaries(inputs, shap_values(models[0], inputs))
    return estimates


def plot_baseline(name, title, models, holdout, path, dev=None):
    final_features = baseline_features(name, models[0])
    if name == "xgboost":
        estimates = xgboost_estimates(models, final_features, dev, holdout)
        axis_labels = ("Mean absolute SHAP (log-odds)",
                       "High − low mean SHAP (log-odds)\nHigher values contribute more to risk →")
    else:
        estimates = {}
        for fold, model in models.items():
            coefficients = dict(zip(baseline_features(name, model), model.steps[-1][1].coef_[0], strict=True))
            estimates[fold] = (np.array([coefficients.get(feature, np.nan) for feature in final_features]),)
        axis_labels = ("Log-odds coefficient per standardized input unit\nHigher predicted mortality risk →",)

    # Rank by the final fit so the same feature rows appear in every panel.
    rank = np.argsort(-np.abs(estimates[0][0]), kind="stable")[:12]
    labels = [feature_label(final_features[i]) for i in rank]
    height = 2.2 + .30 * (len(rank) + sum(label.count("\n") for label in labels))
    fig, grid = plt.subplots(1, len(axis_labels), figsize=(8, height), sharey=True, squeeze=False)
    positions = np.arange(len(rank))
    folds = [fold for fold in estimates if fold]
    fold_label = "Fold fit on its left-out patients" if name == "xgboost" else "Development fold"
    offsets = np.linspace(-.24, .24, config.FOLDS) if config.FOLDS > 1 else [0]
    for column, (ax, label) in enumerate(zip(grid[0], axis_labels, strict=True)):
        ax.axvline(0, color=figures.FIGURE_REFERENCE, linewidth=.8)
        ax.grid(axis="x")
        for i, fold in enumerate(folds):
            ax.scatter(estimates[fold][column][rank], positions + offsets[fold - 1], s=12,
                       color=figures.FIGURE_REFERENCE, alpha=.7, label=fold_label if i == 0 else None)
        ax.scatter(estimates[0][column][rank], positions, marker="D", s=28, color=figures.FIGURE_LANDMARKS[0],
                   label="Holdout (final fit)" if name == "xgboost" else "Final fit", zorder=4)
        ax.set(xlabel=label, ylim=(len(rank) - .5, -.5))
        if name == "xgboost" and column == 0:
            ax.set_xlim(left=0)
    grid[0, 0].set_yticks(positions, labels)
    grid[0, 0].tick_params(axis="y", length=0)
    fig.suptitle(title, fontsize=figures.FIGURE_TITLE_SIZE, fontweight=figures.FIGURE_TITLE_WEIGHT)
    handles, legend = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, ncols=len(legend), loc="lower center")
    fig.tight_layout(rect=(0, .07, 1, .96))
    fig.savefig(path)
    plt.close(fig)


def baseline_sections(directory, dev, holdout, reports):
    """Compare fitted feature summaries across development folds and the final fit."""
    sections = ["\n## Baseline model interpretation\n"]
    sections.append("Diamonds mark the final development fits used to score the holdout. Gray points show individual "
                    "development-fold fits. Their spread describes fold-to-fold variability. The tables show final-fit estimates.\n")
    sections.append("Labs ridge and agglomerate ridge fill missing lab values with the training median. "
                    "A recording flag tells them whether a lab was actually measured in the baseline window, "
                    "so a missing result and a measured value at the median can have different predictions. "
                    "Which labs were measured can reflect both patient health and testing practices. "
                    "XGBoost learns how to route missing lab values at tree splits and uses no separate "
                    "lab-recording flags.\n")
    for name in BASELINES:
        title = "XGBoost" if name == "xgboost" else f"{name.capitalize()} ridge"
        sections.append(f"\n### {title}\n")
        try:
            models = fitted_models(directory, name)
        except ModuleNotFoundError as error:
            if name != "xgboost" or error.name != "xgboost":
                raise
            sections.append("The saved model requires the optional XGBoost dependency.\n")
            continue
        if 0 not in models:
            sections.append("The saved final model is unavailable locally. Fetch this run to include its fitted summary.\n")
            continue
        model = models[0]
        if len(models) > 1 and name == "xgboost" and not holdout.is_empty():
            sections.append("SHAP values are split like the lab masking above. Each development-fold fit is "
                            "explained on its own left-out patients (gray points). The final fit is explained on the holdout "
                            "(diamonds). The left panel shows mean absolute TreeSHAP contributions. The right compares mean "
                            "contributions in the highest and lowest observed quartiles, or the two observed "
                            "levels for binary features. Positive contrasts mean higher values contributed more "
                            "to predicted risk. Blank rows have no distinct comparison groups. Features are "
                            "ranked by the final fit within each landmark.\n")
            for day in config.LANDMARKS:
                patients = holdout.filter(pl.col("landmark") == day)
                development = dev.filter(pl.col("landmark") == day)
                if patients.is_empty():
                    continue
                filename = "interpret-xgboost.png" if day == config.LANDMARKS[0] else f"interpret-xgboost-{day}.png"
                plot_baseline(name, f"XGBoost at day {day}", models, patients, reports / filename, development)
                sections.append(f"#### Day {day}\n\n"
                                f"![XGBoost feature strength and direction at day {day}]({filename})\n\n"
                                f"Computed on {len(development)} eligible development patients and "
                                f"{len(patients)} eligible holdout patients at day {day}.\n")
            sections.append("#### Final-fit split gain\n")
        elif len(models) > 1 and name != "xgboost":
            filename = f"interpret-{name}.png"
            plot_baseline(name, title, models, holdout, reports / filename)
            sections.append(f"![{title} feature estimates by fit]({filename})\n")
            if name == "agglomerate":
                sections.append("The plot shows the 12 predictors with the largest absolute coefficients in the "
                                "final fit. Each diamond is the final coefficient. Clinical features and lab-recording "
                                "flags get one dot per available fold. Pooled labs get a dot only when that fold grouped "
                                "exactly the same labs together. Group membership can differ even when fits use the "
                                "same number of clusters.\n")
        features = baseline_features(name, model)
        estimator = model.steps[-1][1]
        if name == "xgboost":
            gains = estimator.get_booster().get_score(importance_type="total_gain")
            values = np.array([gains.get(f"f{i}", 0) for i in range(len(features))])
            if values.sum():
                values = 100 * values / values.sum()
            headers = ["Feature", "Share of total split gain (%)"]
            sections.append("Split gain measures how much the fitted trees used a feature to improve their objective. "
                            "It gives no direction of association.\n")
        else:
            values = estimator.coef_[0]
            headers = ["Feature", "Log-odds coefficient"]
            sections.append("Coefficients are signed and ranked by absolute size. Positive values raise predicted "
                            "mortality risk. Inputs were standardized after median imputation. Lab values use "
                            "log1p measurements, and lab flags indicate whether a baseline value was recorded.\n")
        rows = sorted(zip(features, values, strict=True), key=lambda row: -abs(row[1]))
        sections.append(tabulate(rows, headers=headers, tablefmt="github", floatfmt=".3f") + "\n")
    return "\n".join(sections)


@figures.figure_style()
def interpret(dev, holdout, reports, models, dev_features, holdout_features):
    development, confirmation = importance(dev), importance(holdout)
    panels = (("Development", development[0]), ("Holdout", confirmation[0]))
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 5.75), sharey=True, layout="constrained")
    fig.suptitle("AUC loss after masking one lab", fontsize=figures.FIGURE_TITLE_SIZE,
                 fontweight=figures.FIGURE_TITLE_WEIGHT)
    magnitudes = np.abs(np.stack([points for _, points in panels]))
    bound = max(.001, np.max(magnitudes[np.isfinite(magnitudes)], initial=0))
    for ax, (title, points) in zip(axes, panels, strict=True):
        image = figures.heatmap(ax, points, figures.FIGURE_MASKING, -bound, bound,
                                figures.lab_labels(LABS), [*COLUMNS[:-1], "Pooled"])
        ax.set_title(title)
    figures.colorbar(fig, image, axes, "Full AUC minus masked AUC")
    fig.savefig(reports / "interpret.png")
    plt.close(fig)
    text = ("# Model interpretation\n\nGenerated by `make report`. Do not edit by hand.\n\n"
            "- Cells are full minus masked AUC with 95% patient-bootstrap intervals. Positive means the lab helped.\n"
            "- Masking removes both the value and the flag that the lab was ordered. Correlated labs can substitute.\n"
            "- The pooled column averages the landmarks.\n")
    text += section("Development (out of fold)", development) + section("Holdout", confirmation)
    text += "\n![Development and holdout lab masking](interpret.png)\n"
    (reports / "interpret.md").write_text(text + baseline_sections(models, dev_features, holdout_features, reports))
