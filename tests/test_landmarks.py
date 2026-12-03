import importlib.util
import json
import shutil
import unittest
from unittest import mock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from labs import config
from labs.model.features import LABS, baseline_ecog, baseline_window, build, clean, measurements, training_fold
from labs.model.weights import weights


class LandmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        for partition in config.SETS:
            dest = cls.root / partition
            dest.mkdir()
            for name in ("labs", "outcomes", "patients", "visits"):
                shutil.copy(config.DATA_DIR / partition / f"{name}.parquet", dest)
        cls.rows, cls.histories, _ = build("train", cls.root)

    def test_caps(self):
        path = self.root / "caps.json"
        before = path.read_bytes()
        caps = json.loads(before)
        dev = self.root / "train"
        raw = measurements(dev, pl.read_parquet(dev / "outcomes.parquet"))
        for lab in LABS:
            group = raw.filter(pl.col("lab") == lab)
            np.testing.assert_allclose(caps[lab], np.quantile(group["value"], [.005, .995]))
        for lab, value, side in [("glucose", .004, 0), ("igm", -.16, 0), ("ldh", .10, 0),
                                 ("crp", 500, 1), ("m_protein", 40.3, 1), ("iga", 276.6, 1)]:
            sample = raw.filter(pl.col("lab") == lab).head(1).with_columns(pl.lit(float(value)).alias("value"))
            visits, _ = clean(sample, caps)
            self.assertEqual(visits["value"][0], caps[lab][side])
        # Change a holdout measurement to an extreme and verify the saved cutoff is applied.
        hold = self.root / "holdout" / "labs.parquet"
        data = pl.read_parquet(hold).with_columns(
            pl.when(pl.col("lab") == "glucose").then(1e8).otherwise(pl.col("value")).alias("value"))
        data.write_parquet(hold)
        rows, _, _ = build("holdout", self.root)
        self.assertAlmostEqual(rows["glucose"].max(), np.log1p(caps["glucose"][1]))
        self.assertEqual(path.read_bytes(), before)

    def test_counts(self):
        for day, n, deaths in zip(config.LANDMARKS, [781, 694, 610, 537], [109, 91, 80, 60]):
            rows = self.rows.filter(pl.col("landmark") == day)
            self.assertEqual((len(rows), rows["label"].sum()), (n, deaths))
            for time, event, label in rows.select("time", "event", "label").iter_rows():
                self.assertGreater(time, 0)
                self.assertEqual(label, int(event and time <= 730) if event or time >= 730 else None)

    def test_baseline_ecog(self):
        visits = pl.DataFrame(dict(patient_id=["a", "a", "a", "b", "c", "c", "d"],
                                   day=[-100, -10, 40, 5, 0, 20, None],
                                   ecog=[3, 1, 2, 4, 2, None, 1]))
        # a: day -100 and day 40 are outside the window; b: 4 is coded 3; c: missing ignored; d: no day.
        self.assertEqual(baseline_ecog(visits), {"a": 1, "b": 3, "c": 2})

    def test_stale_caps_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(self.root / "train", root / "train")
            (root / "caps.json").write_text(json.dumps({lab: [0, 1] for lab in LABS}))
            with self.assertRaisesRegex(ValueError, "does not match"):
                build("train", root)

    def test_windows_and_ecog(self):
        ecog = baseline_ecog(pl.read_parquet(self.root / "train/visits.parquet"))
        for row in self.rows.iter_rows(named=True):
            score = ecog.get(row["patient_id"])
            self.assertEqual([row[f"ecog_{i}"] for i in (1, 2, 3, "missing")],
                             [score == i for i in (1, 2, 3, None)])
            self.assertTrue(all(-90 <= t+row["landmark"] <= row["landmark"] for t in row["days"]))
        for landmark, days, seq in baseline_window(self.rows).select("landmark", "days", "sequence").iter_rows():
            self.assertEqual(len(days), len(seq))
            self.assertTrue(all(-90 <= t+landmark <= 30 for t in days))

    def test_pretraining_patients(self):
        patients = pl.read_parquet(self.root / "train/patients.parquet")
        for fold in range(1, config.FOLDS+1):
            held = patients.filter(pl.col("fold") == fold)["patient_id"]
            ids = training_fold(self.histories, fold)["patient_id"]
            self.assertEqual(len(ids), ids.n_unique())
            self.assertFalse(set(ids) & set(held))

    def test_units_checked_after_invalid_results_dropped(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            rows = pl.DataFrame(dict(patient_id=["a"]*4, lab=["glucose"]*4,
                                     day=[1, 2, 3, 4], value=[2., np.inf, 4., 5.],
                                     units=["mmol/L", "unknown", "unknown", "unknown"]))
            rows.write_parquet(directory / "labs.parquet")
            outcome = pl.DataFrame(dict(patient_id=["a"], days_to_death=[3]))
            self.assertEqual(measurements(directory, outcome)["day"].to_list(), [1])
            with self.assertRaisesRegex(ValueError, "Unexpected unit for glucose"):
                measurements(directory, outcome.with_columns(pl.lit(4).alias("days_to_death")))

    def test_unsupported_landmark(self):
        rows = pl.DataFrame(dict(time=[10, 20], event=[True, False],
                                 landmark=[180, 180], label=[1, None]))
        self.assertTrue(np.isnan(weights(rows, rows)).all())

    def test_weights(self):
        rows = pl.DataFrame(dict(time=[10, 10, 730, 800], event=[True, False, False, True],
                                 landmark=[0]*4, label=[1, None, 0, 0]))
        # At 10 remove the death first: G=2/3. At 730 it falls to 1/3.
        np.testing.assert_allclose(weights(rows, rows), [1, 0, 3, 3])

    # Light by design: training is replaced by a stub, so only a small untrained encoder is built.
    # Keep XGBoost out of any test that imports torch; loading both in one process can crash on macOS.
    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_epoch_selection_splits_by_patient(self):
        from labs.model import transformer
        train = training_fold(self.rows, 1).filter(pl.col("patient_id").is_in(
            self.rows["patient_id"].unique().sort().head(120).implode()))
        known = train.filter(weights(train, train) > 0)
        pretrained = transformer.Forecaster(known, training_fold(self.histories, 1))
        fitted_patients = []
        def fake_stage(fitted, frame, w, seed, epochs, after_epoch=None):
            fitted_patients.append(set(frame["patient_id"]))
            for epoch in range(1, epochs+1):
                after_epoch(epoch)
        with mock.patch.object(transformer, "train_stage", fake_stage):
            chosen = transformer.select_epochs(pretrained, train, baseline_window, seed=0)
        self.assertIn(chosen, config.EPOCHS)
        self.assertEqual(len(fitted_patients), config.INNER_FOLDS)
        # Grouped splits put each patient in exactly INNER_FOLDS - 1 inner training sets.
        for pid in set().union(*fitted_patients):
            self.assertEqual(sum(pid in s for s in fitted_patients), config.INNER_FOLDS - 1)
