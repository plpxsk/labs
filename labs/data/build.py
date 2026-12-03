"""Build typed train and holdout tables from the raw CoMMpass case records and the split.

Each set gets five Parquet tables, keyed by patient_id:
- patients.parquet: one row per patient with baseline age, sex, race, ethnicity and ISS stage,
  plus the cross-validation fold of train patients (empty for holdout).
- outcomes.parquet: one row per patient with vital status, death and last follow-up.
- labs.parquet: one row per lab result.
- visits.parquet: one row per visit with ECOG performance status.
- treatments.parquet: one row per treatment record, with the line of therapy as a number and as text.
Day 0 is each patient's first treatment. Column types are set in labs/data/record.py.
"""
import argparse
import json
from pathlib import Path

import polars as pl

from labs import config
from labs.data import record


def folds(split):
    """Return one row per patient with its set and fold, checking each patient appears once."""
    rows = [{"patient_id": patient_id, "set": "holdout", "fold": None} for patient_id in split["holdout"]]
    for fold, patient_ids in split["train"].items():
        rows += [{"patient_id": patient_id, "set": "train", "fold": int(fold)} for patient_id in patient_ids]
    assignments = pl.DataFrame(rows, schema={"patient_id": pl.String, "set": pl.String, "fold": pl.Int64})
    if assignments["patient_id"].is_duplicated().any():
        raise ValueError("split.json lists some patients more than once")
    return assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=config.RAW)
    parser.add_argument("--split", type=Path, default=config.SPLIT)
    parser.add_argument("--out", type=Path, default=config.DATA_DIR)
    args = parser.parse_args()
    for path, script in [(args.raw, "download.py"), (args.split, "split.py")]:
        if not path.exists():
            parser.error(f"{path} not found. Run `python labs/data/{script}` first.")

    tables = record.tables(record.load(args.raw))
    assignments = folds(json.loads(args.split.read_text()))
    unassigned = tables["patients"].join(assignments, on="patient_id", how="anti")
    if unassigned.height:
        raise ValueError(f"{unassigned.height} patients in {args.raw} are missing from {args.split}")

    baseline = [column for column in record.SCHEMAS["patients"] if column != "patient_id"]
    tables["patients"] = tables["patients"].join(assignments, on="patient_id").select("patient_id", "fold", *baseline)
    for set_name in config.SETS:
        patient_ids = assignments.filter(pl.col("set") == set_name)["patient_id"]
        for name, table in tables.items():
            rows = table.filter(pl.col("patient_id").is_in(patient_ids.implode())).sort("patient_id", maintain_order=True)
            path = args.out / set_name / f"{name}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows.write_parquet(path)
            print(f"Wrote {rows.height} rows to {path}")


if __name__ == "__main__":
    main()
