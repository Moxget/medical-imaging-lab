"""Local single-GPU runner for the MMRDR RETFound grading scripts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "MMRDR_Evaluation/RETFound"
DATA = Path(os.environ.get("MMRDR_DATA", ROOT.parent / "multi-data/MMRDR/dataset"))
WEIGHTS = ROOT / "RETFound/weights"
OUTPUT = ROOT / "outputs/mmrdr"


def split_data(folder, name, classes):
    df = pd.read_csv(folder / name)
    tr = df[df.image.str.startswith("img/tr")]
    test = df[df.image.str.startswith("img/ts")]
    if len(df) != len(tr) + len(test) or not df.image.is_unique:
        raise ValueError("Unexpected filenames or repeated paths")
    # Preserve original membership and ordering after deleting duplicate tr images.
    saved = folder / "split_v1.csv"
    if saved.exists():
        order = pd.read_csv(saved)
        if (not order.image.is_unique or set(order.image) != set(tr.image)
                or set(order.split) != {"train", "val"}):
            raise ValueError(f"Split does not match the training pool: {saved}")
        by_image = tr.set_index("image", drop=False)
        train, val = (by_image.loc[order.loc[order.split == key, "image"]].reset_index(drop=True)
                      for key in ("train", "val"))
    else:
        train, val = train_test_split(tr, test_size=1/8, stratify=tr.grade, random_state=0)
    for part in (train, val, test):
        if set(part.grade) != set(range(classes)):
            raise ValueError("Missing or unexpected grade")
    return {"train": train, "val": val, "test": test}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=["OCT", "CFP", "UWF"])
    parser.add_argument("--full", action="store_true", help="Run 100 epochs on the full split")
    parser.add_argument("--lesion", action="store_true", help="Seven-label CFP or UWF task")
    parser.add_argument("--run-dir", type=Path, help="New directory for an isolated run")
    parser.add_argument("--batch-size", type=int, choices=[2, 4, 8, 16], default=16)
    args = parser.parse_args()
    mod = args.modality
    if args.lesion and (mod == "OCT" or not args.full):
        parser.error("--lesion requires CFP or UWF and --full for label coverage")
    target = "lesion" if args.lesion else "grade"
    folder = DATA / f"MMRDR-{mod}"
    weights = WEIGHTS / ("RETFound_OCT/RETFound_mae_natureOCT.pth" if mod == "OCT"
                         else "RETFound_mae_natureCFP/RETFound_mae_natureCFP.pth")
    classes = 3 if mod == "OCT" else 5
    name = "FP.csv" if mod == "CFP" else f"{mod}.csv"
    parts = split_data(folder, name, classes)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mode = "full" if args.full else "smoke"
    if args.run_dir:
        run = args.run_dir.resolve()
        run.mkdir(mode=0o700, parents=True, exist_ok=False)
    else:
        run = Path(tempfile.mkdtemp(dir=OUTPUT, prefix=f"{mod}_{target}_{mode}_"))
    print("Run directory", run, flush=True)
    cmd = [sys.executable, "-B", "-u", "main.py", "--model", "vit_large_patch16",
           "--target_field", target, "--nb_classes", str(7 if args.lesion else classes), "--input_size", "512",
           "--finetune", str(weights), "--data_path", str(folder), "--task", target,
           "--output_dir", str(run), "--log_dir", str(run), "--seed", "0",
           "--epochs", "100" if args.full else "1", "--num_workers", "16" if args.full else "2",
           "--batch_size", str(args.batch_size), "--accum_iter", str(16 // args.batch_size),
           "--blr", "5e-3", "--layer_decay", "0.65", "--weight_decay", "0.05", "--drop_path", "0.2"]
    if args.lesion:
        cmd.append("--is_multi_label")
    for part, df in parts.items():
        subset = df
        if args.lesion:
            labels = [json.loads(x) for x in df.lesion]
            if any(len(v) != 7 or set(v) - {0, 1} for v in labels) or any(
                    set(column) != {0, 1} for column in zip(*labels)):
                raise ValueError(f"{part}: invalid lesion labels or missing class coverage")
        if not args.full:
            subset = (df.sample(n=32, random_state=0) if part == "train"
                      else df.groupby("grade").sample(n=2, random_state=0))
        print(part, len(subset), "of", len(df), flush=True)
        path = run / f"{part}.csv"
        subset.to_csv(path, index=False)
        cmd.extend([f"--{part}_anno_file", str(path)])
    env = dict(os.environ, MPLCONFIGDIR=str(OUTPUT / "mpl"), MPLBACKEND="Agg")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip()
    lock = Path(__file__).with_name("uv.lock")
    (run / "run.json").write_text(json.dumps({
        "revision": revision, "command": cmd, "mode": mode, "target": target,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "annotations_sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(),
        "split": ("cleanup-v1: original train/val minus duplicates, original ts test"
                  if (folder / "split_v1.csv").exists() else
                  "stratified by grade on tr, 1/8 validation, seed 0, original ts test"),
    }, indent=2))
    log = run / "run.log"
    with log.open("w") as stream:
        result = subprocess.run(cmd, cwd=CODE, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text()[-2500:], file=sys.stderr)
        sys.exit(result.returncode)
    task = run / target / "task"
    metrics = pd.read_csv(task / "metrics_test.csv")
    plots = ([f"confusion_matrix_class_{i}_test.png" for i in range(7)] if args.lesion
             else ["confusion_matrix_test.png"])
    if len(metrics) != 1 or metrics.isnull().any().any() or not all((task / p).is_file() for p in plots):
        raise RuntimeError("Incomplete evaluation output")
    if not args.full:
        # The upstream code has already reloaded this temporary multi-GB checkpoint.
        (task / "checkpoint-best-f1.pth").unlink()
    print("Completed", mode, "run. Log", log)


if __name__ == "__main__":
    main()
