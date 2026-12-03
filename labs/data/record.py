"""Flatten raw CoMMpass case records into typed tables.

Shared by split.py and build.py, so both use one definition of patients, visits and lab visits.
Day 0 is each patient's first treatment, the GDC index date for every CoMMpass case.
All days count from it, so visits before treatment have negative days.
"""
import json

import polars as pl

# Short names for the GDC laboratory_test values. Units are kept as reported.
LABS = {
    "Hemoglobin": "hemoglobin",
    "Platelets": "platelets",
    "Leukocytes": "leukocytes",
    "Absolute Neutrophil": "neutrophils",
    "Creatinine": "creatinine",
    "Blood Urea Nitrogen": "bun",
    "Calcium": "calcium",
    "Albumin": "albumin",
    "Total Protein": "total_protein",
    "Glucose": "glucose",
    "Lactate Dehydrogenase": "ldh",
    "C-Reactive Protein": "crp",
    "Beta 2 Microglobulin": "b2m",
    "M Protein": "m_protein",
    "Serum Free Immunoglobulin Light Chain, Kappa": "kappa_flc",
    "Serum Free Immunoglobulin Light Chain, Lambda": "lambda_flc",
    "Immunoglobulin G": "igg",
    "Immunoglobulin A": "iga",
    "Immunoglobulin M": "igm",
}

LINES = {
    "First line of therapy": 1,
    "Second line of therapy": 2,
    "Third line of therapy": 3,
    "Fourth line of therapy": 4,
    "Fifth line of therapy": 5,
    "Sixth line of therapy": 6,
    "Seventh line of therapy": 7,
    "Eighth line of therapy": 8,
}

SCHEMAS = {
    "patients": {
        "patient_id": pl.String,
        "age": pl.Int64,
        "sex": pl.String,
        "race": pl.String,
        "ethnicity": pl.String,
        "iss_stage": pl.String,
        "diagnosis_day": pl.Int64,
    },
    "outcomes": {
        "patient_id": pl.String,
        "vital_status": pl.String,
        "days_to_death": pl.Int64,
        "cause_of_death": pl.String,
        "days_to_last_follow_up": pl.Int64,
    },
    "labs": {
        "patient_id": pl.String,
        "day": pl.Int64,
        "lab": pl.Enum(list(LABS.values())),
        "value": pl.Float64,
        "units": pl.String,
    },
    "visits": {
        "patient_id": pl.String,
        "day": pl.Int64,
        "ecog": pl.Int64,
    },
    "treatments": {
        "patient_id": pl.String,
        "line": pl.Int64,
        "line_text": pl.String,
        "agent": pl.String,
        "type": pl.String,
        "start_day": pl.Int64,
        "end_day": pl.Int64,
    },
}

MISSING_TEXT = {"", "not reported", "unknown", "not allowed to collect"}


def clean(value):
    """Return None for values the GDC uses to mean missing."""
    if isinstance(value, str) and value.strip().lower() in MISSING_TEXT:
        return None
    return value


def whole(value):
    """Return a whole number of days or scores as an int, keeping None."""
    return None if value is None else int(value)


def ecog(value):
    """Return the ECOG score as an int, or None if missing.

    ECOG 5 means the patient is dead, so it would leak the outcome into the inputs. It is removed.
    """
    score = whole(clean(value))
    return None if score == 5 else score


def load(path):
    """Read the raw case records written by download.py."""
    return json.loads(path.read_text())["data"]["hits"]


def tables(cases):
    """Flatten the case records into one typed DataFrame per table."""
    rows = {name: [] for name in SCHEMAS}
    for case in cases:
        patient_id = case["submitter_id"]
        demographic = case["demographic"]
        diagnosis = case["diagnoses"][0]
        rows["patients"].append({
            "patient_id": patient_id,
            "age": demographic.get("age_at_index"),
            "sex": clean(demographic.get("sex_at_birth")),
            "race": clean(demographic.get("race")),
            "ethnicity": clean(demographic.get("ethnicity")),
            "iss_stage": clean(diagnosis.get("iss_stage")),
            "diagnosis_day": whole(diagnosis.get("days_to_diagnosis")),
        })
        rows["outcomes"].append({
            "patient_id": patient_id,
            "vital_status": clean(demographic.get("vital_status")),
            "days_to_death": whole(demographic.get("days_to_death")),
            "cause_of_death": clean(demographic.get("cause_of_death")),
            "days_to_last_follow_up": whole(diagnosis.get("days_to_last_follow_up")),
        })
        for visit in case["follow_ups"]:
            day = visit["days_to_follow_up"]
            rows["visits"].append({
                "patient_id": patient_id,
                "day": day,
                "ecog": ecog(visit.get("ecog_performance_status")),
            })
            for test in visit.get("molecular_tests") or []:
                rows["labs"].append({
                    "patient_id": patient_id,
                    "day": day,
                    "lab": LABS[test["laboratory_test"]],
                    "value": test["test_value"],
                    "units": test["test_units"],
                })
        for treatment in diagnosis.get("treatments", []):
            line_text = clean(treatment.get("regimen_or_line_of_therapy"))
            rows["treatments"].append({
                "patient_id": patient_id,
                "line": LINES.get(line_text) if line_text else None,
                "line_text": line_text,
                "agent": clean(treatment.get("therapeutic_agents")),
                "type": clean(treatment.get("treatment_type")),
                "start_day": whole(treatment.get("days_to_treatment_start")),
                "end_day": whole(treatment.get("days_to_treatment_end")),
            })
    return {name: pl.DataFrame(rows[name], schema=schema) for name, schema in SCHEMAS.items()}


def lab_visits(labs):
    """Return one row per lab visit, a patient and day with at least one lab result."""
    return labs.group_by("patient_id", "day").len(name="lab_tests").sort("patient_id", "day")
