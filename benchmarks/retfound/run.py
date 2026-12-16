"""Run the local RETFound MAE adapter on IDRiD smoke data or an ImageFolder dataset."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT / "RETFound"


def prepare(source):
    source.mkdir()
    shutil.copytree(REPO / "util", source / "util", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("engine_finetune.py", "main_finetune.py", "models_vit.py"):
        lines = (REPO / name).read_text().splitlines()
        (source / name).write_text("".join(line.rstrip() + "\n" for line in lines))
    subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i",
                    str(HERE / "local.patch")], cwd=source, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="ImageFolder root containing train, val and test")
    parser.add_argument("--modality", choices=("CFP", "OCT"), default="CFP")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    smoke = args.data is None
    if smoke and (args.epochs != 1 or args.modality != "CFP"):
        parser.error("Specify --data to train outside the IDRiD CFP smoke test")
    data = (args.data or REPO / "Data_split/smoke_data").resolve(strict=True)
    classes = sorted(d.name for d in (data / "train").iterdir() if d.is_dir())
    if len(classes) < 2 or args.epochs < 1 or args.batch_size < 1:
        parser.error("Need at least two classes and positive epochs and batch size")
    weights = REPO / "weights" / ("RETFound_OCT/RETFound_mae_natureOCT.pth"
              if args.modality == "OCT" else "RETFound_mae_natureCFP/RETFound_mae_natureCFP.pth")
    weights = weights.resolve(strict=True)
    output = ROOT / "outputs/retfound"
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=output, prefix="IDRiD_smoke_" if smoke else "train_"))
    print("Run directory", run, flush=True)
    source = run / "source"
    prepare(source)
    cmd = [sys.executable, "-B", "-u", "main_finetune.py", "--model", "RETFound_mae",
           "--model_arch", "retfound_mae", "--global_pool", "--finetune", str(weights),
           "--data_path", str(data), "--nb_classes", str(len(classes)), "--input_size", "224",
           "--epochs", str(args.epochs), "--batch_size", str(args.batch_size),
           "--warmup_epochs", str(min(10, args.epochs - 1)), "--seed", "2026",
           "--num_workers", "2", "--adaptation", "finetune", "--task", "grade",
           "--output_dir", str(run), "--log_dir", str(run / "tensorboard")]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    (run / "run.json").write_text(json.dumps({
        "revision": revision, "classes": classes, "command": cmd, "smoke": smoke,
        "uv_lock_sha256": hashlib.sha256((HERE / "uv.lock").read_bytes()).hexdigest(),
        "patch_sha256": hashlib.sha256((HERE / "local.patch").read_bytes()).hexdigest(),
    }, indent=2))
    log = run / "run.log"
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(output / "mpl"), HF_HUB_OFFLINE="1")
    with log.open("w") as stream:
        result = subprocess.run(cmd, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text()[-2500:], file=sys.stderr)
        sys.exit(result.returncode)
    with (run / "grade/metrics_test.csv").open() as stream:
        row = next(csv.DictReader(stream))
    if smoke:
        if int(row["n_samples"]) != 10:
            raise RuntimeError("Unexpected IDRiD test size")
        (run / "grade/checkpoint-best.pth").unlink()
    print("Completed evaluation. Log", log)


if __name__ == "__main__":
    main()
