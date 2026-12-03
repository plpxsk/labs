"""Clean raw measurements once and build patient histories and landmark rows."""
import json
from collections import defaultdict

import numpy as np
import polars as pl

from labs import config
from labs.data.record import LABS as GDC_LABS

LABS = list(GDC_LABS.values())
UNITS = dict(zip(LABS, ["mmol/L", *(["x10^9 cells/L"] * 3), "umol/L", "mmol/L",
                        "mmol/L", "g/L", "g/dL", "mmol/L", "ukat/L", "mg/dL", "mcg/mL",
                        "g/dL", "mg/dL", "mg/dL", "g/L", "g/L", "g/L"], strict=True))
CLINICAL = ["age", "male", "sex_missing", "ecog_1", "ecog_2", "ecog_3", "ecog_missing",
            *[f"day_{day}" for day in config.LANDMARKS[1:]]]


def measurements(directory, outcomes):
    labs = pl.read_parquet(directory / "labs.parquet").join(
        outcomes.select("patient_id", "days_to_death"), on="patient_id", validate="m:1")
    labs = labs.filter(pl.col("value").is_finite() & (pl.col("days_to_death").is_null()
                       | (pl.col("day") < pl.col("days_to_death"))))
    for lab, unit in labs.select("lab", "units").unique().iter_rows():
        if unit != UNITS[lab]:
            raise ValueError(f"Unexpected unit for {lab}: {unit}")
    return labs


def cutoffs(labs):
    return {lab: np.quantile(labs.filter(pl.col("lab") == lab)["value"], [.005, .995]).tolist()
            for lab in LABS}


def clean(labs, caps):
    parts, counts = [], {}
    for lab, (low, high) in caps.items():
        group = labs.filter(pl.col("lab") == lab)
        counts[lab] = [(group["value"] < low).sum(), (group["value"] > high).sum()]
        parts.append(group.with_columns(pl.col("value").clip(low, high)))
    visits = pl.concat(parts).drop_nulls("day").group_by("patient_id", "day", "lab").agg(
        pl.col("value").median()).sort("patient_id", "day")
    if visits["value"].min() < 0:
        raise ValueError("Negative lab after capping")
    return visits, counts


def baseline_ecog(visits):
    """Latest ECOG in the baseline window per patient, with 3 and 4 combined."""
    start, stop = config.BASELINE_DAYS
    rows = visits.filter(pl.col("day").is_between(start, stop) & pl.col("ecog").is_in([0, 1, 2, 3, 4]))
    return {pid: min(score, 3) for pid, score in
            rows.sort("patient_id", "day", "ecog").select("patient_id", "ecog").iter_rows()}


def build(partition, root):
    """Landmark rows and pretraining histories, with log1p lab values everywhere."""
    directory = root / partition
    outcomes = pl.read_parquet(directory / "outcomes.parquet")
    patients = pl.read_parquet(directory / "patients.parquet").join(outcomes, on="patient_id", validate="1:1")
    raw = measurements(directory, outcomes)
    path = root / "caps.json"
    if partition == "train":
        caps = cutoffs(raw)
        if path.exists() and json.loads(path.read_text()) != caps:
            raise ValueError(f"{path} does not match the development data; delete it to recompute")
        path.write_text(json.dumps(caps, indent=2))
    visits, counts = clean(raw, json.loads(path.read_text()))
    histories = defaultdict(dict)
    for pid, day, lab, value in visits.select("patient_id", "day", "lab", "value").iter_rows():
        histories[pid].setdefault(day, {})[lab] = value
    start, stop = config.BASELINE_DAYS
    first = config.LANDMARKS[0]
    if first < stop:
        raise ValueError("The first landmark must not precede the end of the baseline window")
    ecog = baseline_ecog(pl.read_parquet(directory / "visits.parquet"))
    rows, sequences = [], []
    audit = dict(patients=len(patients), excluded=0, followup_after_death=0, early_deaths=0, caps=counts)
    for p in patients.sort("patient_id").iter_rows(named=True):
        pid, death, follow = p["patient_id"], p["days_to_death"], p["days_to_last_follow_up"]
        if (death is not None) != (p["vital_status"] == "Dead"):
            audit["excluded"] += 1
            continue
        end = death if death is not None else follow
        audit["followup_after_death"] += int(death is not None and follow is not None and follow > death)
        audit["early_deaths"] += int(death is not None and 0 < death <= first)
        history = histories[pid]
        days = sorted(history)
        log_values = {d: [float(np.log1p(history[d][lab])) if lab in history[d] else None
                          for lab in LABS] for d in days}
        baseline = {}
        for day in days:
            if start <= day <= stop:
                baseline.update({lab: v for lab, v in zip(LABS, log_values[day]) if v is not None})
        clinical = dict(patient_id=pid, fold=p["fold"], age=p["age"], male=int(p["sex"] == "male"),
                        sex_missing=int(p["sex"] not in ("male", "female")), ecog_missing=int(pid not in ecog))
        clinical.update({f"ecog_{i}": int(ecog.get(pid) == i) for i in (1, 2, 3)})
        for landmark in config.LANDMARKS:
            info = clinical | {f"day_{d}": int(d == landmark) for d in config.LANDMARKS[1:]}
            if landmark == first and days:
                sequences.append(info | dict(days=[d-first for d in days], sequence=list(log_values.values())))
            if end is None or end <= landmark:
                continue
            time = end - landmark
            label = int(death is not None and time <= config.HORIZON_DAYS) if death is not None or time >= config.HORIZON_DAYS else None
            available = [d for d in days if start <= d <= landmark]
            rows.append(info | dict(landmark=landmark, time=time, event=death is not None, label=label,
                                    days=[d-landmark for d in available], sequence=[log_values[d] for d in available])
                        | {lab: baseline.get(lab) for lab in LABS}
                        | {f"{lab}_flag": int(lab in baseline) for lab in LABS})
    return pl.DataFrame(rows, infer_schema_length=None), pl.DataFrame(sequences, infer_schema_length=None), audit


def baseline_window(frame):
    """Slice in absolute patient time while retaining landmark-relative token times."""
    lengths = [sum(day + landmark <= config.BASELINE_DAYS[1] for day in days)
               for days, landmark in frame.select("days", "landmark").iter_rows()]
    return frame.with_columns(pl.col(c).list.slice(0, pl.lit(pl.Series(lengths))) for c in ("days", "sequence"))


def training_fold(frame, fold):
    return frame if fold == 0 else frame.filter(pl.col("fold") != fold)
