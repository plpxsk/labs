import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np
import polars as pl

from labs import config
from labs.model.features import LABS
from scripts import tabpfn_holdout
from scripts.tabpfn_holdout import FEATURES, NAME, explain, inputs, masked, masking, score


def landmarks(partition, patients, rng):
    """Landmark rows for every patient at every landmark, with a few censored before the horizon."""
    rows = []
    for i in range(patients):
        died = i % 3 == 0
        time = 400 if died else (200 if i % 7 == 1 else 900)  # i % 7 == 1 and alive: censored early.
        for day in config.LANDMARKS:
            row = dict(patient_id=f"{partition}-{i:03d}", landmark=day, fold=i % 5 + 1 if partition == "train" else None,
                       label=int(died) if time >= config.HORIZON_DAYS or died else None, event=died, time=time)
            row.update({name: float(rng.random()) for name in FEATURES})
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)


class FakeModel:
    """Stands in for the hosted TabPFNClassifier and records what it was given."""
    model_id_ = "fake-model"

    def fit(self, X, y, sample_weight=None):
        self.fit_args = (X, y, sample_weight)

    def predict_proba(self, X):
        risk = X["age"].to_numpy()
        return np.column_stack([1 - risk, risk])


class TabPFNHoldoutTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name) / "run"
        rng = np.random.default_rng(0)
        for partition, patients in (("train", 60), ("holdout", 15)):
            (self.run_dir / partition).mkdir(parents=True)
            landmarks(partition, patients, rng).write_parquet(self.run_dir / partition / "landmarks.parquet")
        self.runs = Path(tmp.name) / "tabpfn"

    def test_inputs_use_day_30_rows_with_known_outcomes(self):
        train, w, target = inputs(self.run_dir)
        self.assertEqual(set(train["landmark"]), {30})
        self.assertEqual(set(target["landmark"]), {30})
        self.assertEqual(len(train), len(w))
        self.assertTrue((w > 0).all())
        self.assertEqual(train["label"].null_count(), 0)
        self.assertEqual(target["patient_id"].to_list(), sorted(target["patient_id"]))
        self.assertNotIn("day_180", FEATURES)

    def test_masked_hides_exactly_one_lab_per_copy(self):
        target = inputs(self.run_dir)[2]
        hidden = masked(target)
        self.assertEqual(len(hidden), len(LABS) * len(target))
        for lab in LABS:
            copy = hidden.filter(pl.col("masked_lab") == lab)
            self.assertEqual(copy[lab].null_count(), len(target))
            others = [name for name in FEATURES if name != lab]
            self.assertTrue(copy.select(others).equals(target.select(others)))

    def test_score_fits_with_weights_and_saves_every_answer(self):
        model = FakeModel()

        def shap(_predict, X, **_options):
            values = np.zeros((len(X), len(FEATURES), 2))
            values[:, FEATURES.index("age"), 1] = X["age"] - .5
            return SimpleNamespace(values=values)

        with mock.patch.object(tabpfn_holdout, "classifier", return_value=model), \
                mock.patch.object(tabpfn_holdout, "RUNS", self.runs), \
                mock.patch("tabpfn_client.estimate_cost", return_value=SimpleNamespace(estimated_cost=1)), \
                mock.patch("tabpfn_client.explain.permutation_shap", side_effect=shap):
            directory = score(self.run_dir, smoke=False, yes=True)
        train, w, target = inputs(self.run_dir)
        X, y, sample_weight = model.fit_args
        self.assertEqual(list(X.columns), FEATURES)
        np.testing.assert_array_equal(y, train["label"].to_numpy())
        np.testing.assert_array_equal(sample_weight, w)
        predictions = pl.read_parquet(directory / "predictions.parquet")
        np.testing.assert_allclose(predictions[NAME], target["age"])
        self.assertEqual(len(pl.read_parquet(directory / "masked.parquet")), len(LABS) * len(target))
        self.assertEqual(pl.read_parquet(directory / "shap.parquet").columns, ["patient_id", *FEATURES])

    def test_report_rejects_scores_from_another_run_with_the_same_patients(self):
        target = inputs(self.run_dir)[2]
        self.runs.mkdir()
        (self.runs / "run.json").write_text(json.dumps({"run": "other-run"}))
        target.select("patient_id", **{NAME: pl.col("age")}).write_parquet(self.runs / "predictions.parquet")

        with mock.patch.object(tabpfn_holdout.holdout, "trained", return_value=target):
            with self.assertRaisesRegex(ValueError, "was scored from model run other-run"):
                tabpfn_holdout.report(self.run_dir, self.runs)

    def test_report_rejects_duplicate_predictions(self):
        target = inputs(self.run_dir)[2]
        self.runs.mkdir()
        (self.runs / "run.json").write_text(json.dumps({"run": self.run_dir.name}))
        predictions = target.select("patient_id", **{NAME: pl.col("age")})
        pl.concat([predictions, predictions.head(1)]).write_parquet(self.runs / "predictions.parquet")

        with mock.patch.object(tabpfn_holdout.holdout, "trained", return_value=target):
            with self.assertRaisesRegex(pl.exceptions.ComputeError, "1:1"):
                tabpfn_holdout.report(self.run_dir, self.runs)

    def test_masking_uses_tabpfn_masked_risks(self):
        """The trained-model frame has a column per lab, so the TabPFN-4 masked risks must replace it."""
        target = inputs(self.run_dir)[2].filter(pl.col("label").is_not_null())
        risk = target["age"]
        frame = target.select("patient_id", "label", "fold", weight=pl.lit(1.0), **{NAME: risk},
                              **{lab: pl.lit(.5) for lab in LABS})  # Stand-ins for the transformer's masked risks.
        masked_risks = pl.concat([target.select("patient_id", masked_lab=pl.lit(lab), risk=risk) for lab in LABS])
        masked_risks = masked_risks.with_columns(
            risk=pl.when(pl.col("masked_lab") == "b2m").then(pl.lit(.5)).otherwise("risk"))
        losses = {lab: loss for lab, loss, *_ in masking(frame, masked_risks)}
        self.assertEqual(losses["hemoglobin"], 0)
        self.assertGreater(losses["b2m"], 0)

    def test_explain_scores_points_out_of_100_with_direction(self):
        target = inputs(self.run_dir)[2]
        values = target.select("patient_id", *[pl.lit(0.0).alias(name) for name in FEATURES]).with_columns(
            age=target["age"] - .5,
            hemoglobin=.5 - target["hemoglobin"],
            albumin=.1 * (target["albumin"] - .5))
        rows = explain(target, values)
        self.assertAlmostEqual(sum(points for _, points, _ in rows), 100)
        contrast = {feature: value for feature, _, value in rows}
        self.assertGreater(contrast["age"], 0)
        self.assertLess(contrast["hemoglobin"], 0)
        self.assertEqual({rows[0][0], rows[1][0]}, {"age", "hemoglobin"})


if __name__ == "__main__":
    unittest.main()
