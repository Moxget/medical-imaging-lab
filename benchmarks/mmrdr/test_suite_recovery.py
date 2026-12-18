"""Keep interrupted wrappers distinct from unfinished model evaluations."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import suite_report as suite


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "outputs/mmrdr/baselines-v1"
        self.folder = self.base / "resnet/OCT_grade"
        self.task = self.folder / "output_dir/dme_oct_resnet512/task"
        self.task.mkdir(parents=True)
        (self.task / "log.txt").write_text("{}\n" * 100)
        (self.folder / "exit.code").write_text("127\n")
        self.log = self.folder / "run.log"
        self.log.write_text("Evaluation results:\nbenchmarks/mmrdr/finetune_job.sh: line 50: --frozen: command not found\n")
        self.metrics = self.task / "metrics_test.csv"
        self.metrics.write_text("acc_avg,f1_macro\n0.91,0.75\n")
        self.retest = self.folder / "retest/metrics_test.csv"
        self.retest.parent.mkdir()
        for test in (self.base / "splits/OCT/oct_test.csv", self.base.parent / "mmrdr-v1/OCT_grade/test.csv"):
            test.parent.mkdir(parents=True)
            test.write_text("image\nexample\n")

    def check_status(self):
        with patch.object(suite, "BASE", self.base):
            return suite.inspect("resnet", "OCT_grade", 1)

    def test_verified_retest(self):
        shutil.copyfile(self.metrics, self.retest)
        self.assertEqual(self.check_status(), ("已完成（复测通过）", "100/100", .91, .75, None))

    def test_only_recover_exact_incident(self):
        self.assertIsNone(self.check_status()[2])
        self.retest.write_text("acc_avg,f1_macro\n0.91,0.74\n")
        self.assertIsNone(self.check_status()[2])
        shutil.copyfile(self.metrics, self.retest)
        self.log.write_text("Evaluation results:\nother: command not found\n")
        self.assertIsNone(self.check_status()[2])

    def test_queue_isolated_from_live_edits(self):
        scripts = self.root / "benchmarks/mmrdr"
        scripts.mkdir(parents=True)
        queue = scripts / "ft_queue.sh"
        shutil.copyfile(Path(__file__).with_name(queue.name), queue)
        (scripts / "finetune_job.sh").write_text(
            'set -e\nif [[ "$1" = resnet ]]; then\n'
            '  offset=$(wc -c < "$0")\n'
            '  printf "%*s--frozen --offline\\n" "$((offset - 17))" "" > "$0"\n'
            'fi\necho verified-ok\n')
        vit = self.root / "weights/mmrdr/hf/hub/models--timm--vit_large_patch16_224.augreg_in21k_ft_in1k/snapshots/0930ab3308b84cb2ae091a4a80703c459412a4c7/model.safetensors"
        vit.parent.mkdir(parents=True)
        vit.touch()
        subprocess.run(["bash", queue, "OCT_grade", "0"], timeout=5, check=True)
        log = (self.base / "OCT_grade.queue.log").read_text()
        self.assertEqual(log.count("verified-ok"), 2, log)


if __name__ == "__main__":
    unittest.main()
