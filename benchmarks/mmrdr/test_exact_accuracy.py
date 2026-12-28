"""Check the same seven-label predictions through both evaluation paths."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import suite_report as suite

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "MMRDR_Evaluation/RETFound"))
from engine_finetune import evaluate_multi_label


class ExactAccuracyTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.truth = np.array([[0]*7, [1]*7, [1]*7, [0]*7])
        self.pred = self.truth.copy()
        self.pred[2, 0] = 0  # missed lesion
        self.pred[3, 6] = 1  # false positive

    def test_finetune_and_csv(self):
        logits = torch.tensor(self.pred, dtype=torch.float32) * 2 - 1
        logits[2, 0] = 0  # sigmoid = 0.5 is negative
        batches = [(logits[s], torch.tensor(self.truth[s])) for s in (slice(1), slice(1, None))]
        metrics, _, _ = evaluate_multi_label(batches, torch.nn.Identity(), "cpu", self.folder, "test", 7)
        self.assertAlmostEqual(metrics["acc_avg"], 26/28)
        self.assertEqual(metrics["acc_exact"], 0.5)
        path = self.folder / "metrics_test.csv"
        with path.open() as f:
            row, = csv.DictReader(f)
        self.assertEqual(float(row["acc_exact"]), 0.5)
        self.assertEqual(suite.test_metrics(path)[2], 0.5)

    def test_probe(self):
        rows = [{"lesion": json.dumps(row)} for row in self.truth.tolist()]
        for i, label in enumerate(suite.LESIONS):
            np.save(self.folder / label, dict(ref=self.truth[:, i], pred=np.eye(2)[self.pred[:, i]]))
        acc, _, exact = suite.probe_metrics(self.folder, suite.LESIONS, rows)
        self.assertAlmostEqual(acc, 26/28)
        self.assertEqual(exact, 0.5)

    def test_exact_range(self):
        self.assertEqual(suite.exact_accuracy({"acc_exact": "0"}), 0.0)
        for value in ("-0.1", "1.01", "nan"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                suite.exact_accuracy({"acc_exact": value})

    def test_grade_and_historical_csv_have_no_exact(self):
        np.save(self.folder / "grade", dict(ref=np.arange(5), pred=np.eye(5)))
        rows = [{"grade": i} for i in range(5)]
        self.assertIsNone(suite.probe_metrics(self.folder, ("grade",), rows)[2])
        path = self.folder / "metrics_test.csv"
        path.write_text("acc_avg,f1_macro\n0.9,0.8\n")
        self.assertEqual(suite.test_metrics(path), (0.9, 0.8, None))
