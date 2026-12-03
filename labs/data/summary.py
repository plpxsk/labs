"""Summarize the CoMMpass tables as Markdown reports.

Writes two reports with the same labs, visits, baseline and outcome tables:
- docs/reports/summary.md: the split, then the train set. Use this one during development.
- docs/reports/summary-holdout.md: the holdout set. Keep it closed until final evaluation.
A lab visit is a patient and day with at least one lab result.
Baseline is each patient's first visit or first lab visit.
"""
import argparse
from pathlib import Path

import polars as pl
from tabulate import tabulate

from labs import config
from labs.data import record


def load(set_dir):
    """Read one set's tables into a dict of DataFrames."""
    return {name: pl.read_parquet(set_dir / f"{name}.parquet") for name in record.SCHEMAS}


def markdown(rows, headers, floatfmt):
    """Format rows as a Markdown table."""
    return tabulate(rows, headers=headers, tablefmt="pipe", floatfmt=floatfmt)


def numeric(series):
    """Return one row describing a numeric variable."""
    values = series.drop_nulls()
    return [
        len(values),
        series.null_count(),
        values.median(),
        values.quantile(0.25, interpolation="linear"),
        values.quantile(0.75, interpolation="linear"),
        values.min(),
        values.max(),
    ]


def numeric_table(columns):
    """Describe several numeric variables, one row each."""
    rows = [[name, *numeric(series)] for name, series in columns.items()]
    return markdown(rows, ["", "n", "missing", "median", "q1", "q3", "min", "max"], ".0f")


def counts(columns, unit="patients"):
    """Count each category of several variables in one table, with missing values last."""
    rows = []
    for name, series in columns.items():
        table = series.cast(pl.String).fill_null("Missing").value_counts(sort=True, name=unit)
        category = table.columns[0]
        table = pl.concat([
            table.filter(pl.col(category) != "Missing"),
            table.filter(pl.col(category) == "Missing"),
        ])
        total = table[unit].sum()
        for i, (value, count) in enumerate(table.iter_rows()):
            rows.append([name if i == 0 else "", value, count, 100 * count / total])
    return markdown(rows, ["variable", "category", unit, "percent"], ("", "", ".0f", ".1f"))


def per_patient(people, table, name):
    """Return one value per patient, with 0 for patients missing from the table."""
    return people.select("patient_id").join(table, on="patient_id", how="left")[name].fill_null(0)


def split(sets):
    """Count patients and deaths in the holdout set and in each train fold."""
    def row(name, patients, outcomes):
        deaths = outcomes.filter(pl.col("days_to_death").is_not_null()).height
        return [name, patients.height, deaths]

    train, holdout = sets["train"], sets["holdout"]
    rows = [row("holdout", holdout["patients"], holdout["outcomes"])]
    for fold in range(1, config.FOLDS + 1):
        patients = train["patients"].filter(pl.col("fold") == fold)
        rows.append(row(f"train fold {fold}", patients, train["outcomes"].join(patients, on="patient_id", how="semi")))
    rows.append(row("train", train["patients"], train["outcomes"]))
    return markdown(rows, ["", "patients", "deaths"], ".0f")


def first_ecog(tables):
    """Return each patient's first recorded ECOG score."""
    return (
        tables["visits"].sort("day")
        .group_by("patient_id")
        .agg(pl.col("ecog").drop_nulls().first())
    )


def characteristics(sets):
    """Compare age, sex and first ECOG across the holdout, each train fold and the whole train set."""
    people = sets["train"]["patients"].join(first_ecog(sets["train"]), on="patient_id", how="left")
    holdout = sets["holdout"]["patients"].join(first_ecog(sets["holdout"]), on="patient_id", how="left")
    groups = {"holdout": holdout}
    for fold in range(1, config.FOLDS + 1):
        groups[f"train fold {fold}"] = people.filter(pl.col("fold") == fold)
    groups["train"] = people

    def share(frame, column, values):
        count = frame.filter(pl.col(column).is_in(values)).height if values else frame[column].null_count()
        return f"{count} ({100 * count / frame.height:.1f}%)"

    def age(frame):
        values = frame["age"].drop_nulls()
        return f"{values.median():.0f} ({values.quantile(0.25):.0f}–{values.quantile(0.75):.0f})"

    rows = [
        ["patients", *[frame.height for frame in groups.values()]],
        ["age, median (IQR)", *[age(frame) for frame in groups.values()]],
        ["male", *[share(frame, "sex", ["male"]) for frame in groups.values()]],
        ["female", *[share(frame, "sex", ["female"]) for frame in groups.values()]],
        ["ECOG 0", *[share(frame, "ecog", [0]) for frame in groups.values()]],
        ["ECOG 1", *[share(frame, "ecog", [1]) for frame in groups.values()]],
        ["ECOG 2", *[share(frame, "ecog", [2]) for frame in groups.values()]],
        ["ECOG 3–4", *[share(frame, "ecog", [3, 4]) for frame in groups.values()]],
        ["ECOG missing", *[share(frame, "ecog", None) for frame in groups.values()]],
    ]
    return markdown(rows, ["", *groups], ".0f")


def labs(tables):
    """Describe lab missingness and visit frequency for one set."""
    results, visits, people = tables["labs"], tables["visits"], tables["patients"]
    by_visit = record.lab_visits(results)
    first_day = by_visit.group_by("patient_id").agg(pl.col("day").min().alias("first_day"))
    baseline = results.join(first_day, on="patient_id").filter(pl.col("day") == pl.col("first_day"))

    missingness = (
        results.group_by("lab")
        .agg(
            pl.col("units").unique().sort().str.join(", "),
            pl.col("patient_id").n_unique().alias("patients_measured"),
        )
        .join(results.unique(["patient_id", "day", "lab"]).group_by("lab").len(name="visits_measured"), on="lab")
        .join(baseline.unique(["patient_id", "lab"]).group_by("lab").len(name="baseline_measured"), on="lab", how="left")
        .with_columns(pl.col("baseline_measured").fill_null(0))
        .select(
            pl.col("lab").cast(pl.String),
            "units",
            (100 * (1 - pl.col("patients_measured") / people.height)).alias("patients never measured %"),
            (100 * (1 - pl.col("visits_measured") / by_visit.height)).alias("lab visits missing %"),
            (100 * (1 - pl.col("baseline_measured") / first_day.height)).alias("baseline missing %"),
        )
        .sort("lab visits missing %", "lab")
    )

    frequency = numeric_table({
        "visits per patient": visits.group_by("patient_id").len()["len"],
        "lab visits per patient": per_patient(people, by_visit.group_by("patient_id").len(), "len"),
        "lab tests per lab visit": by_visit["lab_tests"],
        "first visit day": visits.group_by("patient_id").agg(pl.col("day").min())["day"],
        "days between lab visits": by_visit.select(pl.col("day").diff().over("patient_id"))["day"],
    })
    return f"""## Labs

There are {results.height} lab results across {results["lab"].n_unique()} tests, at {by_visit.height} lab visits out of {visits.height} visits. Missing percentages are out of all patients, all lab visits, and each patient's first lab visit.

{markdown(missingness.rows(), missingness.columns, ".1f")}

{frequency}"""


def visits(tables):
    """Summarize visit-level ECOG scores and their overlap with lab visits."""
    visits = tables["visits"]
    keys = ["patient_id", "day"]
    all_days = visits.select(keys).unique()
    ecog_days = visits.drop_nulls("ecog").select(keys).unique()
    lab_days = record.lab_visits(tables["labs"])
    both = ecog_days.join(lab_days, on=keys, how="semi").height

    return f"""## ECOG visits

Of {all_days.height:,} distinct patient-days with a visit, {ecog_days.height:,} had an ECOG score and {lab_days.height:,} had labs. {both:,} had both, {ecog_days.height - both:,} had ECOG only, and {lab_days.height - both:,} had labs only.

The table counts all visit records. Missing includes removed ECOG scores of 5.

{counts({"ECOG": visits["ecog"]}, unit="visit records")}"""


def baseline(tables):
    """Describe baseline variables for one set."""
    people = tables["patients"]
    return f"""## Baseline

Age, sex, race, ethnicity and ISS stage are recorded once per patient. ECOG is the first score recorded for each patient. ECOG 5 means dead, so it is removed from the data.

{numeric_table({"age at first treatment (years)": people["age"]})}

{counts({
    "sex": people["sex"],
    "race": people["race"],
    "ethnicity": people["ethnicity"],
    "ISS stage": people["iss_stage"],
    "first ECOG": people.join(first_ecog(tables), on="patient_id", how="left")["ecog"],
})}"""


def outcomes(tables):
    """Describe survival, follow-up and treatment lines for one set."""
    results = tables["outcomes"]
    dead = results.filter(pl.col("vital_status") == "Dead")
    lines = tables["treatments"].group_by("patient_id").agg(pl.col("line").drop_nulls().n_unique())
    return f"""## Outcomes

{dead.height} of {results.height} patients ({100 * dead.height / results.height:.1f}%) have died. Last known disease status and lost to follow-up are blank or "Unknown" for every patient, so they are left out.

{numeric_table({
    "days to death": dead["days_to_death"],
    "days to last follow-up": results["days_to_last_follow_up"],
    "treatment lines": per_patient(results, lines, "line"),
})}

{counts({
    "vital status": results["vital_status"],
    "cause of death (deaths only)": dead["cause_of_death"],
})}"""


def sections(tables):
    return "\n\n".join([labs(tables), visits(tables), baseline(tables), outcomes(tables)])


def summary(sets):
    return f"""# CoMMpass data summary

This report describes the train set of the open MMRF CoMMpass cases from the NCI Genomic Data Commons. Generated by `make summary`. Day 0 is each patient's first treatment.

## Split

`labs/data/split.py` holds out {config.HOLDOUT_FRACTION:.0%} of patients and divides the rest into {config.FOLDS} cross-validation folds. Both are stratified by death and by lab availability, meaning no lab visits or the low, middle or high third of lab visit counts. The holdout is described separately in [summary-holdout.md](summary-holdout.md) and stays closed until final evaluation.

{split(sets)}

### Baseline characteristics by split

Age, sex and the first recorded ECOG score for the holdout, each train fold and the whole train set. Age is at first treatment. Percentages are of the patients in each column.

{characteristics(sets)}

{sections(sets["train"])}
"""


def holdout(sets):
    return f"""# CoMMpass holdout summary

This report describes the holdout set, with the same tables as [summary.md](summary.md). Keep it closed until final evaluation. Generated by `make summary`. Day 0 is each patient's first treatment.

{sections(sets["holdout"])}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=config.DATA_DIR)
    parser.add_argument("--out", type=Path, default=config.REPORTS_DIR)
    args = parser.parse_args()
    for name in config.SETS:
        if not (args.data / name / "patients.parquet").exists():
            parser.error(f"{args.data / name} has no tables. Run `python labs/data/build.py` first.")

    sets = {name: load(args.data / name) for name in config.SETS}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, report in [("summary.md", summary), ("summary-holdout.md", holdout)]:
        path = args.out / name
        path.write_text(report(sets))
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
