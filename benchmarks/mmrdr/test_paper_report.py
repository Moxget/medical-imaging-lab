"""The report must not present validation, partial or failed runs as test results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from paper_report import status


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        job = self.root / "OCT_grade"
        self.task = job / "grade/task"
        self.task.mkdir(parents=True)
        self.exit = self.root / "OCT_grade.exit"
        (job / "run.log").write_text("F1 increase: 0.0 => 0.7\nEvaluation results:\n")
        (job / "run.json").write_text('{"mode":"full","target":"grade"}')
        (job / "test.csv").write_text("image\n" + "example\n" * 562)
        (self.task / "log.txt").write_text("{}\n" * 100)
        (self.task / "metrics_test.csv").write_text("acc_avg,f1_macro\n0.900,0.75\n")

    def test_no_test_scores_before_success(self):
        row = status(self.root, "OCT_grade")
        self.assertEqual(row["best_val_f1"], 0.7)
        self.assertIsNone(row["test_f1"])
        self.exit.write_text("1")
        self.assertIsNone(status(self.root, "OCT_grade")["test_acc"])

    def test_deltas_in_percentage_points(self):
        self.exit.write_text("0")
        row = status(self.root, "OCT_grade")
        self.assertAlmostEqual(row["delta_acc_pp"], 0.3)
        self.assertAlmostEqual(row["delta_f1_pp"], -0.9)
        self.assertFalse(row["match_3dp"])

    def test_partial_output(self):
        self.exit.write_text("0")
        (self.task / "log.txt").write_text("{}\n")
        self.assertIsNone(status(self.root, "OCT_grade")["test_acc"])


if __name__ == "__main__":
    unittest.main()
