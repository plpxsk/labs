"""Assign each CoMMpass patient to the holdout set or to one of the train folds.

The holdout keeps 20% of patients. The rest are divided into 5 cross-validation folds.
Both are stratified by lab availability and death.
- Lab availability: no lab visits, or the low, middle or high third of lab visit counts.
- Outcome: death recorded or not.
Writes data/split.json, which is tracked by git so the split never changes by accident.
"""
import argparse
import json
from pathlib import Path

import polars as pl
from tabulate import tabulate

from labs import config
from labs.data import record


def strata(tables):
    """Return one row per patient with its lab and outcome stratum."""
    visits_per_patient = record.lab_visits(tables["labs"]).group_by("patient_id").len(name="lab_visits")
    patients = (
        tables["outcomes"]
        .select("patient_id", pl.col("days_to_death").is_not_null().alias("died"))
        .join(visits_per_patient, on="patient_id", how="left")
        .with_columns(pl.col("lab_visits").fill_null(0))
    )
    with_labs = patients.filter(pl.col("lab_visits") > 0).with_columns(
        pl.col("lab_visits").rank("ordinal")
        .qcut(len(config.LAB_STRATA), labels=list(config.LAB_STRATA))
        .cast(pl.String)
        .alias("labs")
    )
    return patients.join(with_labs.select("patient_id", "labs"), on="patient_id", how="left").with_columns(
        pl.col("labs").fill_null("none")
    )


def assign(patients):
    """Shuffle each stratum, take the holdout from the front, then deal the rest into folds."""
    stratum = ["labs", "died"]
    position = pl.int_range(pl.len()).shuffle(seed=config.SEED).over(stratum)
    holdout_size = (pl.len() * config.HOLDOUT_FRACTION).round().cast(pl.Int64).over(stratum)
    return patients.sort("patient_id").with_columns(
        pl.when(position < holdout_size)
        .then(pl.lit("holdout"))
        .otherwise(((position - holdout_size) % config.FOLDS + 1).cast(pl.String))
        .alias("group")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=config.RAW)
    parser.add_argument("--out", type=Path, default=config.SPLIT)
    parser.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = parser.parse_args()
    if not args.raw.exists():
        parser.error(f"{args.raw} not found. Run `python labs/data/download.py` first.")
    if args.out.exists() and not args.force:
        parser.error(f"{args.out} already exists. Pass --force to replace it, which changes every downstream result.")

    patients = assign(strata(record.tables(record.load(args.raw))))
    counts = (
        patients.group_by("labs", "died", "group").len()
        .pivot("group", index=["labs", "died"], values="len", sort_columns=True)
        .fill_null(0)
        .sort("labs", "died")
    )
    print(tabulate(counts.rows(), headers=counts.columns, tablefmt="pipe"))

    def ids(group):
        return patients.filter(pl.col("group") == group)["patient_id"].to_list()

    split = {
        "holdout": ids("holdout"),
        "train": {str(fold): ids(str(fold)) for fold in range(1, config.FOLDS + 1)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(split, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
