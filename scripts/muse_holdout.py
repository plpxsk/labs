"""Score the day-30 holdout with Muse and compare its weighted AUC with the trained models."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from secrets import token_hex

import polars as pl

from labs import config

URL = "https://moments--ep-muse-spark-open-816b-a42b-server.us-west.modal.direct/v1"
MODEL = "meta-models/Muse-Spark-Open-816B-A42B"
ENV_FILE = config.ROOT / ".env.muse"
DAY = 30
PREDICTORS = {
    "patients": ("age", "sex"),
    "labs": ("day", "lab", "value", "units"),
    "visits": ("day", "ecog"),
}
PREPARED = config.DATA_DIR / "muse/day-30-input.json"
RUNS = PREPARED.parent / "runs"
SMOKE_PATIENTS = 3
# max_tokens covers reasoning and the answer, so allow the endpoint's maximum.
MAX_OUTPUT = 262144
# The model card recommends high or xhigh effort for complex problems, and
# temperature 1.0 with top_p 1.0.
REASONING_EFFORT = "high"
TEMPERATURE = 1.0
TOP_P = 1.0
# The response streams, so this is the longest wait for its next piece.
STALL_SECONDS = 600
PROGRESS_SECONDS = 30
MUSE_COLOR = "#e67e22"
PROMPT = f"""This is a research benchmark on a multiple myeloma holdout.
Day 0 is first treatment. The raw tables below join on row_id. Null means unknown.
The clinical inputs are age, sex, and baseline ECOG. Use the latest recorded
ECOG in the baseline window and treat ECOG 4 as part of the same category as 3.
Lab and visit records are from days {config.BASELINE_DAYS[0]} through {DAY}.
For every patient in patients, predict the probability of death within
{config.HORIZON_DAYS} days after day {DAY}. Each patient is alive and under observation
at day {DAY}. Use the supplied tables. Score each patient independently.

Return one JSON object with a rows array. For each patient include a prediction
row with its original row_id and a risk in [0, 1]. For each input column other
than row_id include an importance row using its table.column name. Allocate
exactly 100 nonnegative integer importance points across all these columns,
including zero-point columns. For each feature, state its direction
(higher_risk, lower_risk, mixed, unclear) and the higher value or category
comparison it refers to. Set fields that do not apply to a row to null.
"""


def strict(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


ROW = strict({
    "kind": {"type": "string", "enum": ["prediction", "importance"]},
    "row_id": {"type": ["string", "null"]},
    "risk": {"type": ["number", "null"]},
    "feature": {"type": ["string", "null"]},
    "importance": {"type": ["integer", "null"]},
    "direction": {"type": ["string", "null"]},
    "comparison": {"type": ["string", "null"]},
})
SCHEMA = strict({"rows": {"type": "array", "items": ROW}})


def row_keys(cohort):
    patients = cohort.select("patient_id").sort("patient_id")
    # Bind the opaque keys to this exact cohort so a same-sized run cannot silently misjoin.
    cohort_id = hashlib.sha256(json.dumps(patients["patient_id"].to_list()).encode()).hexdigest()[:16]
    return patients.with_columns(
        pl.Series("row_id", [f"{cohort_id}-{i}" for i in range(1, patients.height + 1)])
    )


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load(smoke):
    """Return the prepared tables and patient keys, cut to a few patients for a smoke test."""
    tables = json.loads(PREPARED.read_text())
    patients = tables["patients"]
    keys = [row[patients["columns"].index("row_id")] for row in patients["rows"]]
    if smoke:
        keys = keys[:SMOKE_PATIENTS]
        for table in tables.values():
            column = table["columns"].index("row_id")
            table["rows"] = [row for row in table["rows"] if row[column] in keys]
    return tables, keys


def ask(prompt, patients):
    """Stream Muse's answer, printing progress, and return everything it sent."""
    from dotenv import dotenv_values
    from openai import OpenAI

    env = dotenv_values(ENV_FILE)
    client = OpenAI(base_url=URL, max_retries=0, timeout=STALL_SECONDS,
                    api_key=f"{env['MODAL_PROXY_TOKEN_ID']}.{env['MODAL_PROXY_TOKEN_SECRET']}")
    print(f"Streaming from {MODEL} with {REASONING_EFFORT} reasoning effort...", flush=True)
    stream = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}],
        # Structured output makes Muse return parseable JSON in this shape.
        response_format={"type": "json_schema",
                         "json_schema": {"name": "day_30_holdout", "strict": True, "schema": SCHEMA}},
        temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_OUTPUT,
        extra_body={"reasoning_effort": REASONING_EFFORT},
        stream=True, stream_options={"include_usage": True},
    )
    start = shown = time.monotonic()
    reasoning, answer, reason, usage = "", "", None, None

    def progress():
        line = (f"{time.monotonic() - start:5.0f}s  reasoning {len(reasoning):,} chars  "
                f"answer {len(answer):,} chars  predictions {answer.count('prediction')}/{patients}")
        if not answer:
            line += "  … " + " ".join(reasoning[-70:].split())
        print(line, flush=True)

    for chunk in stream:
        usage = chunk.usage or usage
        for choice in chunk.choices:
            # The Muse server streams its reasoning in reasoning_content.
            reasoning += getattr(choice.delta, "reasoning_content", None) or ""
            answer += choice.delta.content or ""
            reason = choice.finish_reason or reason
        if time.monotonic() - shown >= PROGRESS_SECONDS:
            shown = time.monotonic()
            progress()
    progress()
    usage = usage.model_dump() if usage else None
    print(f"Muse finished ({reason}) using {usage}")
    return {"model": MODEL, "finish_reason": reason, "usage": usage,
            "reasoning": reasoning, "answer": answer}


def read(result, keys):
    """Take Muse's risks and feature importance as given."""
    # Run d2f7f5 saved the parsed answer as output.
    output = result["output"] if "output" in result else json.loads(result["answer"])
    rows = [row for row in output.get("rows", []) if isinstance(row, dict)]
    scores = {}
    for row in rows:
        if row.get("kind") == "prediction" and row.get("row_id") in keys \
                and isinstance(row.get("risk"), (int, float)):
            scores.setdefault(row["row_id"], row["risk"])
    importance = [row for row in rows if row.get("kind") == "importance"]
    print(f"Muse scored {len(scores)} of {len(keys)} patients "
          f"and returned {len(importance)} feature importance rows.")
    return scores, importance


def report(run, keys, scores, importance, muse_run):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score

    from labs.model.evaluate import auc_draws, bootstrap, ensemble, interval
    from labs.model import figures
    from labs.model.pipeline import PLOT_ORDER
    from labs.model.results import model_label

    # The saved predictions carry each patient's label, fold and censoring weight.
    frame = ensemble(run / "models/0").filter(pl.col("landmark") == DAY)
    muse = row_keys(frame)
    if set(muse["row_id"]) != set(keys):
        raise ValueError("The Muse input was prepared from a different holdout than this run")
    muse = muse.filter(pl.col("row_id").is_in(list(scores)))
    frame = frame.join(muse.select("patient_id", Muse=pl.col("row_id").replace_strict(scores, return_dtype=pl.Float64)),
                       on="patient_id")
    known = frame.filter(pl.col("weight") > 0).drop_nulls("label")
    index, counts = bootstrap(frame)
    y, w = known["label"].to_numpy(), known["weight"].to_numpy()
    draws = counts[:, [index[patient] for patient in known["patient_id"]]] * w
    metrics = []
    for model in ("Muse", *PLOT_ORDER):
        p = known[model].to_numpy()
        metrics.append((model, roc_auc_score(y, p, sample_weight=w), *interval(auc_draws(y, p, draws))))

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # Match the style of results-auc.png, with only Muse coloured.
    with figures.figure_style():
        fig, ax = plt.subplots(figsize=(9, 3.8))
        fig.suptitle("Weighted AUC at day 30, holdout", x=.08, ha="left",
                     fontsize=figures.FIGURE_TITLE_SIZE, fontweight=figures.FIGURE_TITLE_WEIGHT)
        fig.text(.98, .96, "Points and 95% patient-bootstrap intervals", ha="right", va="top")
        for i, ((model, auc, low, high), color) in enumerate(zip(metrics, (MUSE_COLOR, *[figures.FIGURE_REFERENCE] * len(PLOT_ORDER)))):
            ax.vlines(i, low, high, color=color, linewidth=.95, alpha=.83)
            ax.plot(i, auc, "o", color=color, markersize=4.5)
        ax.axhline(.5, color=figures.FIGURE_REFERENCE, ls="--", linewidth=.9)
        ax.set(xticks=range(len(metrics)), xticklabels=[model_label(row[0]).replace(" ", "\n") for row in metrics],
               ylabel="Weighted AUC")
        ax.grid(axis="y")
        fig.tight_layout(rect=(0, 0, 1, .97))
        fig.savefig(config.REPORTS_DIR / "muse-holdout-auc.png")
        plt.close(fig)

    lines = [
        "# Muse day-30 holdout", "",
        f"Muse run `{muse_run}` compared with model run `{run.name}` on the {frame.height} of "
        f"{len(keys)} patients Muse scored. Weighted AUC used the {known.height} with known outcomes.", "",
        "![Weighted AUC by model](muse-holdout-auc.png)", "",
        "| Model | Weighted AUC | 95% interval |", "| --- | ---: | ---: |",
        *[f"| {model} | {auc:.3f} | {low:.3f}–{high:.3f} |" for model, auc, low, high in metrics],
        "", "## Muse feature importance", "",
        "Muse was asked to split 100 points across the input columns. Its rows are shown as given.", "",
        "| Feature | Points | Direction | Comparison |", "| --- | ---: | --- | --- |",
        *[f"| {' | '.join(cell(row.get(field)) for field in ('feature', 'importance', 'direction', 'comparison'))} |"
          for row in sorted(importance, key=points, reverse=True)],
        "",
    ]
    (config.REPORTS_DIR / "muse-holdout.md").write_text("\n".join(lines))
    risk(frame, known, PLOT_ORDER)


def risk(frame, known, models):
    """Compare Muse's raw risks with the trained models' predicted probabilities."""
    muse = frame["Muse"]
    rank = {model: frame.select(pl.corr("Muse", model, method="spearman")).item() for model in models}
    low, high = min(rank, key=lambda m: rank[m]), max(rank, key=lambda m: rank[m])
    top = known.filter(pl.col("Muse") >= .95)

    def row(model):
        p = frame[model]
        agreement = "—" if model == "Muse" else f"{rank[model]:.2f}"
        return (f"| {model} | {p.mean():.2f} | {p.median():.2f} | {p.quantile(.25):.2f}–{p.quantile(.75):.2f} "
                f"| {p.min():.2f}–{p.max():.2f} | {agreement} |")

    lines = [
        "# Muse predicted risk", "",
        f"Briefly, Muse and the trained models each give a probability of death within {config.HORIZON_DAYS} days "
        f"after day {DAY}. This compares those raw probabilities for {frame.height} holdout patients. "
        f"Of the {known.height} with known outcomes, {known['label'].mean():.0%} died.", "",
        "| Model | Mean | Median | 25–75% | Min–max | Rank agreement with Muse (Spearman) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *[row(model) for model in ("Muse", *models)],
        "", "## Muse risks", "",
        "In summary, these compare Muse's risks with the observed death rate and the trained models.", "",
        f"- Muse's mean risk is {muse.mean():.2f}, against an observed death rate of {known['label'].mean():.0%}.",
        f"- A quarter of patients got {muse.quantile(.75):.2f} or more. Of the {top.height} with known outcomes "
        f"and a risk of 0.95 or more, {(top['label'] == 0).sum()} survived.",
        f"- Muse used {muse.n_unique()} distinct values for {frame.height} patients.",
        f"- Its rank agreement with the trained models ranged from {rank[low]:.2f} ({low}) to {rank[high]:.2f} ({high}).",
        "", "## How each predicts risk", "",
        "Briefly, the trained models learn their probabilities from outcomes, and Muse states them directly.", "",
        f"Each trained model is fitted on past patients to output the probability of death within "
        f"{config.HORIZON_DAYS} days after the landmark day. The fit minimises a weighted log loss, "
        "with weights for patients whose follow-up ended early, which pulls predictions toward the real death rate.", "",
        "Muse never sees an outcome. It reads the raw tables and uses medical knowledge from pretraining to state a "
        "probability. Nothing ties that number to this group's death rate.", "",
        "There is no model code for Muse. The prompt in `scripts/muse_holdout.py` asks for the risks, "
        "and the script reads each risk as Muse gave it.", "",
        "```python",
        '# prompt: "For each patient include a prediction row with its original row_id and a risk in [0, 1]."',
        'if row.get("kind") == "prediction" and row.get("row_id") in keys \\',
        '        and isinstance(row.get("risk"), (int, float)):',
        '    scores.setdefault(row["row_id"], row["risk"])',
        "```", "",
    ]
    (config.REPORTS_DIR / "muse-risk.md").write_text("\n".join(lines))


def points(row):
    value = row.get("importance")
    return value if isinstance(value, (int, float)) else 0


def cell(value):
    return " ".join(str("" if value is None else value).split()).replace("|", r"\|")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("all", "preview", "score", "report", "smoke"))
    parser.add_argument("run", type=Path, nargs="?", help="local model run to compare with")
    args = parser.parse_args()
    tables, keys = load(args.action == "smoke")
    prompt = PROMPT + "\n" + json.dumps(tables, separators=(",", ":"))
    if args.action == "preview":
        # Row IDs and numbers tokenize densely. Run d2f7f5 measured 1.9 characters per token.
        print(f"{len(keys)} patients, {len(prompt):,} characters, about {len(prompt) // 2:,} tokens")
        return
    if args.action == "report":
        run_id = os.getenv("MUSE_RUN")
        path = RUNS / run_id / "result.json" if run_id else max(
            RUNS.glob("*/result.json"), key=lambda path: path.stat().st_mtime)
        result = json.loads(path.read_text())
    else:
        result = ask(prompt, len(keys))
        if args.action == "smoke":
            read(result, keys)
            return
        # Save before reading, so a paid response is never lost.
        path = RUNS / token_hex(3) / "result.json"
        save(path, result)
        print(f"Muse run {path.parent.name} saved to {path}")
    scores, importance = read(result, keys)
    if args.action in ("all", "report") and args.run and args.run.is_dir():
        report(args.run, keys, scores, importance, path.parent.name)
        print(f"Wrote {config.REPORTS_DIR / 'muse-holdout.md'} and muse-risk.md")
    elif args.action != "score":
        print("Skipping Muse report: no local model run.")


if __name__ == "__main__":
    main()
