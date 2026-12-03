import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from labs import config
from labs.model.evaluate import auc_draws, evaluate, scaled_brier_draws
from labs.model.features import LABS
from labs.model.pipeline import BASELINES, MODELS, TRANSFORMERS
from labs.model.results import report
from labs.model.score import KEY, epoch_file, prediction_file


class EvaluationTests(unittest.TestCase):
    def test_bootstrap_auc_ties(self):
        rng = np.random.default_rng(0)
        y, scores = rng.integers(0, 2, 30), rng.integers(0, 5, 30)
        weights = rng.random((10, 30))
        expected = [roc_auc_score(y, scores, sample_weight=w) for w in weights]
        np.testing.assert_allclose(auc_draws(y, scores, weights), expected)

    def test_reports_from_paired_predictions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(0)
            for partition in config.SETS:
                path = root / partition
                path.mkdir()
                training = partition == "train"
                frame = pl.DataFrame([
                    dict(patient_id=f"{partition}-{i}", landmark=d, fold=i%5+1 if training else None,
                         label=i%2, event=bool(i%2), time=100 if i%2 else 800, sequence=[[.2]*19])
                    for i in range(30) for d in config.LANDMARKS], infer_schema_length=None)
                frame.write_parquet(path / "landmarks.parquet")
                audit = dict(patients=30, excluded=0, followup_after_death=0, early_deaths=0,
                             caps={lab: [0, 0] for lab in LABS})
                (path / "audit.json").write_text(json.dumps(audit))
                for fold in (range(1, config.FOLDS+1) if training else [0]):
                    dest = root / "models" / str(fold)
                    dest.mkdir(parents=True)
                    ref = frame.filter(pl.col("fold") == fold) if training else frame
                    ref = ref.select(*KEY, "label", "event", "time", "fold").with_columns(pl.lit(1.).alias("weight"))
                    def write(names, file):
                        pred = ref.with_columns(pl.Series(n, rng.random(len(ref))) for n in names)
                        pred.write_parquet(dest / file)
                    write(BASELINES, prediction_file())
                    for seed in config.SEEDS:
                        write(["transformer", *LABS], prediction_file(seed, "transformer"))
                        write(["transformer-baseline"], prediction_file(seed, "transformer-baseline"))
                        for name in TRANSFORMERS:
                            (dest / epoch_file(seed, name)).write_text(json.dumps(5))
            (root / "run.json").write_text(json.dumps(dict(run="abc", started="2026-12-02T00:00:00+00:00",
                                                           commit="1234567", dirty=True)))
            report(root, root / "reports")
            text = (root / "reports/results.md").read_text()
            self.assertIn("run `abc` (commit `1234567`, uncommitted changes", text)
            for heading in ("## Cohort", "## Discrimination", "## Calibration", "## Lab masking", "## Details"):
                self.assertIn(heading, text)
            self.assertIn("Fine-tuning epochs", text)
            for figure in re.findall(r"\]\(([\w-]+\.png)\)", text):
                self.assertTrue((root / "reports" / figure).exists(), figure)
            self.assertEqual(pl.read_parquet(root / "train/predictions.parquet").height, 120)

    def test_scaled_brier_draws(self):
        rng = np.random.default_rng(2)
        y, p, w = rng.integers(0, 2, 40), rng.random(40), rng.random(40) + .5
        rate = np.average(y, weights=w)
        expected = 1 - np.average((y-p)**2, weights=w) / (rate*(1-rate))
        np.testing.assert_allclose(scaled_brier_draws(y, p, np.vstack([w, 2*w])), [expected, expected])

    def test_metrics_have_intervals_around_estimates(self):
        rng = np.random.default_rng(1)
        rows = [dict(patient_id=f"p{i}", fold=i % 5 + 1, landmark=day, label=int(rng.random() < .3),
                     weight=1 + rng.random(), **{name: rng.random() for name in MODELS})
                for i in range(80) for day in config.LANDMARKS]
        metrics, _ = evaluate(pl.DataFrame(rows))
        self.assertEqual(len(metrics), len(config.LANDMARKS) * len(MODELS))
        for day, name, auc, low, high, ap, brier, scaled, scaled_low, scaled_high, *_ in metrics:
            self.assertLess(low, auc)
            self.assertGreater(high, auc)
            self.assertLess(scaled_low, scaled)
            self.assertGreater(scaled_high, scaled)


class FetchTests(unittest.TestCase):
    def test_outputs_cover_report_inputs(self):
        from labs.model.fetch import outputs
        paths = outputs()
        self.assertEqual(len(paths), len(set(paths)))
        self.assertIn("holdout/audit.json", paths)
        for name in TRANSFORMERS:
            self.assertIn(f"models/0/{prediction_file(config.SEEDS[-1], name)}", paths)
            self.assertIn(f"models/{config.FOLDS}/{epoch_file(config.SEEDS[0], name)}", paths)
