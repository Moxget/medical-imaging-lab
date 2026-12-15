"""Independently re-evaluate the five ResNet checkpoints after the shell error."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
from torchvision.models import resnet50

from suite_report import BASE, TARGETS, test_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "MMRDR_Evaluation/RETFound"))
from engine_finetune import evaluate_multi_class, evaluate_multi_label
from utils.custom_datasets import ImageClassificationDataset


def retest(key):
    folder = BASE / "resnet" / key
    task, = folder.glob("output_dir/*/task")
    mod, target = key.split("_")
    n = TARGETS[key][2]
    rows = test_rows(mod, n)
    epochs = [json.loads(line)["epoch"] for line in (task / "log.txt").read_text().splitlines()]
    if epochs != list(range(100)):
        raise ValueError(f"Incomplete training for {key}")
    checkpoint = task / "checkpoint-best-f1.pth"
    with torch.serialization.safe_globals([argparse.Namespace]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args = saved["args"]
    with open(args.test_anno_file) as f:
        if (args.model != "resnet50" or args.task != task.parent.name or args.target_field != target
                or args.is_multi_label != (target == "lesion") or list(csv.DictReader(f)) != rows
                or not Path(args.data_path).samefile(BASE / "splits" / mod)):
            raise ValueError(f"Unexpected model or test split for {key}")
    model = resnet50(weights=None, num_classes=args.nb_classes)
    model.load_state_dict(saved["model"], strict=True)
    dataset = ImageClassificationDataset(args, args.is_multi_label, target, split="test")
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=8,
                                         pin_memory=True, shuffle=False, drop_last=False)
    evaluate = evaluate_multi_label if args.is_multi_label else evaluate_multi_class
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        evaluate(loader, model.cuda(), torch.device("cuda"), tmp, mode="test", num_class=args.nb_classes)
        result = Path(tmp) / "metrics_test.csv"
        with result.open() as f, (task / "metrics_test.csv").open() as original:
            new, = csv.DictReader(f)
            old, = csv.DictReader(original)
        if any(float(new[k]) != float(old[k]) for k in ("acc_avg", "f1_macro")):
            raise ValueError(f"Retest does not match original for {key}")
        print(key, "test", n, "best epoch", saved["epoch"], "accuracy", new["acc_avg"],
              "F1", new["f1_macro"], "all metrics identical", old == new, flush=True)
        Path(tmp).rename(folder / "retest")


if __name__ == "__main__":
    os.umask(0o077)
    torch.backends.cudnn.benchmark = True
    for task_name in TARGETS:
        if not (BASE / "resnet" / task_name / "retest").exists():
            retest(task_name)
