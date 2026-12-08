"""Score the day-30 holdout with TabPFN-4 on the hosted API and compare it with the trained models.

TabPFN-4 is fitted once on every train-fold patient at day 30, with the same censoring weights
as the trained models. It then predicts the holdout, predicts it again with each lab hidden,
and explains its predictions with permutation SHAP.

Everything the API returns is saved under data/tabpfn/runs/<id>/ before any report is built,
so `report` makes no API calls.
"""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from secrets import token_hex

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from labs import config
from labs.model import figures
from labs.model.evaluate import auc_draws, bootstrap, interval
from labs.model.features import LABS, UNITS
from labs.model.interpret import feature_label, shap_summaries
from labs.model.pipeline import columns
from labs.model.weights import weights
from scripts import holdout
from scripts.holdout import DAY
from scripts.muse_holdout import MUSE_COLOR
from scripts.muse_holdout import RUNS as MUSE_RUNS
from scripts.muse_holdout import saved_scores as muse_scores

NAME = "TabPFN-4"
COLOR = "#8e44ad"
ENV_FILE = config.ROOT / ".env"
RUNS = config.DATA_DIR / "tabpfn/runs"
# The xgboost inputs: clinical features and raw labs, with missing labs left as NaN.
# The landmark indicators are dropped because every day-30 row has them all at 0.
FEATURES = [name for name in columns("xgboost") if not name.startswith("day_")]
# Feature groups that match the input columns Muse was asked to score.
GROUPS = {"Age": ["age"], "Sex": ["male", "sex_missing"],
          "ECOG": ["ecog_1", "ecog_2", "ecog_3", "ecog_missing"], "Labs": LABS}
SMOKE_ROWS = 10  # Per class, in the smoke test's training set.


def inputs(run):
    """Day-30 train rows with a known outcome and their censoring weights, and the day-30 holdout rows."""
    train = pl.read_parquet(run / "train/landmarks.parquet").filter(pl.col("landmark") == DAY)
    w = weights(train, train)
    target = pl.read_parquet(run / "holdout/landmarks.parquet").filter(pl.col("landmark") == DAY)
    return train.filter(w > 0), w[w > 0], target.sort("patient_id")


def table(rows):
    return rows.select(FEATURES).to_pandas()


def classifier():
    from dotenv import dotenv_values

    token = os.getenv("TABPFN_TOKEN") or dotenv_values(ENV_FILE).get("TABPFN_TOKEN")
    if not token:
        raise SystemExit(f"Set TABPFN_TOKEN in {ENV_FILE}. See .env.example.")
    os.environ["TABPFN_TOKEN"] = token
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    from tabpfn_client import TabPFNClassifier

    return TabPFNClassifier(model_path=config.TABPFN_MODEL, random_state=0)


def masked(target):
    """One copy of the holdout per lab, with that lab hidden."""
    return pl.concat([target.with_columns(pl.lit(None, pl.Float64).alias(lab), masked_lab=pl.lit(lab))
                      for lab in LABS])


def shap_rows(rows, features, background, permutations):
    """The most rows permutation SHAP sends, from the tabpfn_client.explain docs."""
    return background * (1 + rows * (1 + 2 * permutations * (features - 1)))


def score(run, smoke, yes):
    from tabpfn_client import estimate_cost
    from tabpfn_client.explain import permutation_shap

    train, w, target = inputs(run)
    background, permutations = config.TABPFN_SHAP_BACKGROUND, config.TABPFN_SHAP_PERMUTATIONS
    if smoke:
        keep = pl.concat([train.with_row_index().filter(pl.col("label") == label).head(SMOKE_ROWS)
                          for label in (0, 1)])["index"].to_numpy()
        train, w, target = train[keep], w[keep], target.head(3)
        background, permutations = 5, 1
    model = classifier()
    X, y = table(train), train["label"].to_numpy()
    cost = estimate_cost(X, table(target), model_version="v4").estimated_cost
    print(f"Fitting {NAME} on {len(X)} train rows to predict {target.height} holdout rows, about {cost:,} tokens.")
    model.fit(X, y, sample_weight=w)

    directory = RUNS / (f"smoke-{token_hex(3)}" if smoke else token_hex(3))
    directory.mkdir(parents=True)
    meta = dict(run=run.name, model=config.TABPFN_MODEL, model_id=str(model.model_id_),
                client=version("tabpfn-client"), train_rows=len(X), smoke=smoke)
    (directory / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    # Save each answer as soon as it arrives, so a paid response is never lost.
    target.select("patient_id", pl.Series(NAME, model.predict_proba(table(target))[:, 1])).write_parquet(
        directory / "predictions.parquet")

    hidden = masked(target)
    hidden.select("patient_id", "masked_lab", pl.Series("risk", model.predict_proba(table(hidden))[:, 1])).write_parquet(
        directory / "masked.parquet")

    limit = shap_rows(target.height, len(FEATURES), background, permutations)
    print(f"Permutation SHAP predicts at most {limit:,} masked rows.")
    if not (yes or smoke) and input("Run permutation SHAP? [y/N] ").strip().lower() != "y":
        print(f"Skipped SHAP. Saved predictions and lab masking to {directory}")
        return directory
    explanation = permutation_shap(model.predict_proba, table(target), background=X, n_background=background,
                                   n_permutations=permutations, random_state=0)
    values = explanation.values[..., 1]  # The death class.
    target.select("patient_id").hstack(pl.DataFrame(values, schema=FEATURES, orient="row")).write_parquet(
        directory / "shap.parquet")
    print(f"Saved {NAME} run {directory.name} to {directory}")
    return directory


def masking(frame, masked_risks):
    """Full minus masked weighted AUC per lab, with 95% patient-bootstrap intervals."""
    # The trained-model frame already has one column per lab, holding the transformer's masked risks.
    frame = frame.drop(LABS).join(masked_risks.pivot("masked_lab", index="patient_id", values="risk"),
                                  on="patient_id", validate="1:1")
    known = holdout.known_rows(frame)
    index, counts = bootstrap(frame)
    y, w = known["label"].to_numpy(), known["weight"].to_numpy()
    draws = counts[:, [index[patient] for patient in known["patient_id"]]] * w
    full = known[NAME].to_numpy()
    full_auc, full_draws = roc_auc_score(y, full, sample_weight=w), auc_draws(y, full, draws)
    rows = []
    for lab in LABS:
        p = known[lab].to_numpy()
        rows.append((lab, full_auc - roc_auc_score(y, p, sample_weight=w), *interval(full_draws - auc_draws(y, p, draws))))
    return sorted(rows, key=lambda row: -row[1])


def explain(target, values):
    """SHAP points out of 100 per feature, and the contrast between high and low values."""
    inputs = target.select(FEATURES).cast(pl.Float64).to_numpy()
    strength, contrasts = shap_summaries(inputs, values.select(FEATURES).to_numpy())
    points = 100 * strength / strength.sum()
    return sorted(zip(FEATURES, points, contrasts, strict=True), key=lambda row: -row[1])


def direction(contrast):
    if not np.isfinite(contrast):
        return "unclear"
    return "higher_risk" if contrast > 0 else "lower_risk"


def comparison(feature, target):
    observed = target[feature].drop_nulls()
    if observed.n_unique() <= 2:
        return f"{feature_label(feature)} = 1 vs 0" if observed.n_unique() == 2 else ""
    low, high = observed.quantile(.25), observed.quantile(.75)
    if feature in LABS:  # Labs are stored as log1p values.
        return f"top vs bottom quartile (≥ {np.expm1(high):.3g} vs ≤ {np.expm1(low):.3g} {UNITS[feature]})"
    return f"top vs bottom quartile (≥ {high:.3g} vs ≤ {low:.3g})"


def plot_bars(rows, xlabel, title, path, intervals=False):
    with figures.figure_style():
        fig, ax = plt.subplots(figsize=(7.5, .28 * len(rows) + 1.2))
        rows = rows[::-1]  # Largest at the top.
        positions, values = np.arange(len(rows)), np.array([row[1] for row in rows])
        ax.barh(positions, values, color=COLOR, alpha=.85)
        if intervals:
            low, high = np.array([row[2] for row in rows]), np.array([row[3] for row in rows])
            ax.errorbar(values, positions, xerr=[values - low, high - values],
                        fmt="none", color=figures.FIGURE_REFERENCE, linewidth=.9)
            ax.axvline(0, color=figures.FIGURE_REFERENCE, linewidth=.9)
        ax.set_yticks(positions, [str(feature_label(row[0])) for row in rows])
        ax.set(xlabel=xlabel)
        fig.suptitle(title, x=.02, ha="left", fontsize=figures.FIGURE_TITLE_SIZE, fontweight=figures.FIGURE_TITLE_WEIGHT)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def with_muse(frame):
    """Add Muse's saved day-30 risks, if a Muse run scored every patient, so the AUC plot can show it next to TabPFN-4."""
    if not list(MUSE_RUNS.glob("*/result.json")):
        return None, "No saved Muse run, so Muse is not shown."
    scores, muse_run = muse_scores(frame)
    if scores.height != frame.height:
        return None, f"Muse run `{muse_run}` scored {scores.height} of {frame.height} patients, so Muse is not shown."
    return frame.join(scores, on="patient_id", validate="1:1"), f"Muse is from Muse run `{muse_run}`."


def report(run, directory):
    meta = json.loads((directory / "run.json").read_text())
    source_run = meta["run"]
    if source_run != run.name:
        raise ValueError(f"{NAME} run {directory.name} was scored from model run {source_run}, "
                         f"but the report selected model run {run.name}")
    predictions = pl.read_parquet(directory / "predictions.parquet")
    frame = holdout.trained(run)
    if set(frame["patient_id"]) != set(predictions["patient_id"]):
        raise ValueError(f"{NAME} run {directory.name} scored a different holdout than run {run.name}")
    frame = frame.join(predictions, on="patient_id", validate="1:1")
    muse, muse_note = with_muse(frame)
    known = holdout.known_rows(frame)
    metrics = holdout.auc(muse, (NAME, "Muse")) if muse is not None else holdout.auc(frame, (NAME,))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    colors = (COLOR, MUSE_COLOR) if muse is not None else (COLOR,)
    holdout.plot_auc(metrics, colors, config.REPORTS_DIR / "tabpfn-holdout-auc.png")
    target = inputs(run)[2]

    lines = [
        f"# {NAME} day-30 holdout", "",
        f"Briefly, {NAME} (`{meta['model']}`, tabpfn-client {meta['client']}) was fitted on the {meta['train_rows']} "
        f"day-30 train patients with known outcomes, using the trained models' censoring weights. "
        f"{NAME} run `{directory.name}` is compared with model run `{run.name}`.", "",
        f"All {frame.height} holdout patients were scored. Weighted AUC used the {known.height} with known outcomes. "
        f"{muse_note}", "",
        "![Weighted AUC by model](tabpfn-holdout-auc.png)", "",
        *holdout.auc_table(metrics), "",
        f"## {NAME} interpretation", "",
        f"In summary, two methods show which inputs {NAME} relies on. Lab masking measures the effect on accuracy. "
        "SHAP measures the effect on each predicted risk.", "",
        "### Lab masking", "",
        f"Each lab was hidden in turn for every holdout patient, and {NAME} predicted again from the same fit. "
        "Positive means the lab helped. Correlated labs can stand in for each other.", "",
        "![AUC lost by masking each lab](tabpfn-holdout-masking.png)", "",
        "| Lab | Full minus masked AUC | 95% interval |", "| --- | ---: | ---: |",
    ]
    rows = masking(frame, pl.read_parquet(directory / "masked.parquet"))
    plot_bars(rows, "Full minus masked weighted AUC", f"{NAME}: AUC lost by masking one lab",
              config.REPORTS_DIR / "tabpfn-holdout-masking.png", intervals=True)
    lines += [f"| {feature_label(lab)} | {value:.3f} | {low:.3f}–{high:.3f} |" for lab, value, low, high in rows]

    path = directory / "shap.parquet"
    lines += ["", "### SHAP feature importance", ""]
    if not path.exists():
        lines += [f"{NAME} run `{directory.name}` has no SHAP values.", ""]
    else:
        values = pl.read_parquet(path)
        if not values["patient_id"].equals(target["patient_id"]):
            raise ValueError(f"SHAP rows in {path} do not match the day-30 holdout")
        rows = explain(target, values)
        plot_bars(rows, "SHAP points (out of 100)", f"{NAME}: SHAP feature importance",
                  config.REPORTS_DIR / "tabpfn-holdout-shap.png")
        grouped = {group: sum(points for feature, points, _ in rows if feature in members)
                   for group, members in GROUPS.items()}
        lines += [
            "Permutation SHAP splits each predicted risk into one part per input. Points are the mean absolute part, "
            "scaled to sum to 100 like Muse's points. Direction compares the mean part in the highest and lowest "
            "observed quartiles, or the two levels of a binary input. "
            "A missing lab is its own value, so it can carry risk too.", "",
            "![SHAP feature importance](tabpfn-holdout-shap.png)", "",
            "| Group | Points |", "| --- | ---: |",
            *[f"| {group} | {points:.0f} |" for group, points in sorted(grouped.items(), key=lambda item: -item[1])],
            "", "| Feature | Points | Direction | Comparison |", "| --- | ---: | --- | --- |",
            *[f"| {feature_label(feature)} | {points:.1f} | {direction(contrast)} | {comparison(feature, target)} |"
              for feature, points, contrast in rows],
        ]
    holdout.write("tabpfn-holdout.md", [*lines, ""])
    risk(frame, known)


def risk(frame, known):
    """Compare TabPFN-4's risks with the trained models' predicted probabilities."""
    censoring_weights = known["weight"].to_numpy()
    mean_risk = np.average(known[NAME].to_numpy(), weights=censoring_weights)
    death_rate = np.average(known["label"].to_numpy(), weights=censoring_weights)
    rank = holdout.agreement(frame, NAME)
    low, high = min(rank, key=lambda m: rank[m]), max(rank, key=lambda m: rank[m])
    lines = [
        f"# {NAME} predicted risk", "",
        f"Briefly, {NAME} and the trained models each give a probability of death within {config.HORIZON_DAYS} days "
        f"after day {DAY}. The table summarizes predictions for all {frame.height} holdout patients.", "",
        *holdout.risk_table(frame, NAME, rank), "",
        f"- Among the {known.height} patients with known outcomes, {NAME}'s IPCW-weighted mean predicted risk "
        f"was {mean_risk:.1%} and the IPCW-weighted observed death rate was {death_rate:.1%}.",
        f"- Its rank agreement with the trained models ranged from {rank[low]:.2f} ({low}) to {rank[high]:.2f} ({high}).",
        "",
        f"Like the trained models, {NAME} learns from the train patients' outcomes and censoring weights. "
        "Unlike them, it is not fitted by gradient descent: a model pretrained on synthetic tables reads the "
        "train rows as context and predicts each holdout row in one pass.", "",
    ]
    holdout.write("tabpfn-risk.md", lines)


def newest():
    runs = [path for path in RUNS.glob("*/run.json") if not path.parent.name.startswith("smoke-")]
    if not runs:
        raise SystemExit(f"No saved {NAME} run in {RUNS}. Run `make tabpfn` first.")
    return max(runs, key=lambda path: path.stat().st_mtime).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("all", "smoke", "report"))
    parser.add_argument("run", type=Path, help="local model run, data/runs/<run>")
    parser.add_argument("--yes", action="store_true", help="run permutation SHAP without asking")
    args = parser.parse_args()
    if not (args.run / "models/0").is_dir():
        parser.error(f"{args.run} is not a fetched model run")
    if args.action == "report":
        run_id = os.getenv("TABPFN_RUN")
        directory = RUNS / run_id if run_id else newest()
    else:
        directory = score(args.run, args.action == "smoke", args.yes)
        if args.action == "smoke":
            print(f"{NAME} smoke test passed: {directory}")
            return
    report(args.run, directory)
    print(f"Wrote {config.REPORTS_DIR / 'tabpfn-holdout.md'} and tabpfn-risk.md")


if __name__ == "__main__":
    main()
