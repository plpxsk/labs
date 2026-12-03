"""Prepare the reusable day-30 predictor tables for Muse."""

import argparse

import polars as pl

from labs import config
from labs.data.record import LABS
from scripts.muse_holdout import DAY, PREDICTORS, PREPARED, row_keys, save


def snapshot(directory):
    outcomes = pl.read_parquet(directory / "outcomes.parquet")
    death = pl.col("days_to_death")
    eligible = outcomes.filter(
        (death.is_not_null() == (pl.col("vital_status") == "Dead").fill_null(False))
        & (pl.coalesce(death, "days_to_last_follow_up") > DAY)
    )
    mapping = row_keys(eligible)
    if mapping.is_empty() or mapping["patient_id"].n_unique() != mapping.height:
        raise ValueError("Expected one outcome record per eligible holdout patient")
    tables = {}
    for name, columns in PREDICTORS.items():
        frame = pl.read_parquet(directory / f"{name}.parquet", columns=["patient_id", *columns])
        frame = frame.join(mapping, on="patient_id", how="inner", maintain_order="left")
        if name == "patients":
            if frame.height != mapping.height or frame["row_id"].n_unique() != mapping.height:
                raise ValueError("Raw patients table does not match the day-30 cohort")
        else:
            frame = frame.filter(pl.col("day").is_between(config.BASELINE_DAYS[0], DAY))
            if name == "visits":
                frame = frame.with_columns(
                    pl.when(pl.col("ecog").is_between(0, 4)).then(pl.col("ecog")).alias("ecog")
                )
            else:
                frame = frame.filter(pl.col("lab").is_in(list(LABS.values())))
        tables[name] = frame.drop("patient_id")
    return {name: {"columns": table.columns, "rows": table.rows()} for name, table in tables.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        tables = snapshot(config.DATA_DIR / "holdout")
        save(PREPARED, tables)
        print(f"Prepared {len(tables['patients']['rows'])} patients in {PREPARED}")
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        parser.exit(1, f"Muse data: {error}\n")


if __name__ == "__main__":
    main()
