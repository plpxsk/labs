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
from scripts import holdout
from scripts.holdout import DAY

URL = "https://moments--ep-muse-spark-open-816b-a42b-server.us-west.modal.direct/v1"
MODEL = "meta-models/Muse-Spark-Open-816B-A42B"
ENV_FILE = config.ROOT / ".env"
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


def saved_result():
    """The Muse run named by MUSE_RUN, or else the newest saved one."""
    run_id = os.getenv("MUSE_RUN")
    if run_id:
        return RUNS / run_id / "result.json"
    return max(RUNS.glob("*/result.json"), key=lambda path: path.stat().st_mtime)


def saved_scores(frame):
    """Muse's risks by patient from its saved run, for the holdout patients in frame, and the Muse run id."""
    _, keys = load(False)
    path = saved_result()
    scores, _ = read(json.loads(path.read_text()), keys)
    muse = row_keys(frame)
    if set(muse["row_id"]) != set(keys):
        raise ValueError("The Muse input was prepared from a different holdout than this run")
    muse = muse.filter(pl.col("row_id").is_in(list(scores)))
    return muse.select("patient_id", Muse=pl.col("row_id").replace_strict(scores, return_dtype=pl.Float64)), \
        path.parent.name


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
    frame = holdout.trained(run)
    muse = row_keys(frame)
    if set(muse["row_id"]) != set(keys):
        raise ValueError("The Muse input was prepared from a different holdout than this run")
    muse = muse.filter(pl.col("row_id").is_in(list(scores)))
    frame = frame.join(muse.select("patient_id", Muse=pl.col("row_id").replace_strict(scores, return_dtype=pl.Float64)),
                       on="patient_id")
    known = holdout.known_rows(frame)
    metrics = holdout.auc(frame, ("Muse",))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    holdout.plot_auc(metrics, (MUSE_COLOR,), config.REPORTS_DIR / "muse-holdout-auc.png")

    lines = [
        "# Muse day-30 holdout", "",
        f"Muse run `{muse_run}` compared with model run `{run.name}` on the {frame.height} of "
        f"{len(keys)} patients Muse scored. Weighted AUC used the {known.height} with known outcomes.", "",
        "![Weighted AUC by model](muse-holdout-auc.png)", "",
        *holdout.auc_table(metrics),
        "", "## Muse feature importance", "",
        "Muse was asked to split 100 points across the input columns. Its rows are shown as given.", "",
        "| Feature | Points | Direction | Comparison |", "| --- | ---: | --- | --- |",
        *[f"| {' | '.join(cell(row.get(field)) for field in ('feature', 'importance', 'direction', 'comparison'))} |"
          for row in sorted(importance, key=points, reverse=True)],
        "",
    ]
    holdout.write("muse-holdout.md", lines)
    risk(frame, known)


def risk(frame, known):
    """Compare Muse's raw risks with the trained models' predicted probabilities."""
    muse = frame["Muse"]
    rank = holdout.agreement(frame, "Muse")
    low, high = min(rank, key=lambda m: rank[m]), max(rank, key=lambda m: rank[m])
    top = known.filter(pl.col("Muse") >= .95)

    lines = [
        "# Muse predicted risk", "",
        f"Briefly, Muse and the trained models each give a probability of death within {config.HORIZON_DAYS} days "
        f"after day {DAY}. This compares those raw probabilities for {frame.height} holdout patients. "
        f"Of the {known.height} with known outcomes, {known['label'].mean():.0%} died.", "",
        *holdout.risk_table(frame, "Muse", rank),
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
    holdout.write("muse-risk.md", lines)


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
        path = saved_result()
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
