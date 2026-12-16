"""Run the pinned MMRDR converters with local paths. No model inference."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from prepare_suite import HERE, SPLITS, SUITE, prepare

CONVERTERS = HERE.parents[1] / "MMRDR_Evaluation/formatting_scripts"
MODALITIES = {"OCT": "oct", "CFP": "fp", "UWF": "uwf"}


def build():
    prepare()
    dest = SUITE / "vlm"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        data = root / "data_lf"
        info, merged = {}, []
        for mod, prefix in MODALITIES.items():
            source = CONVERTERS / f"format_{prefix}.py"
            # The converters use the same placeholder for two different roots.
            script = root / source.name
            text = source.read_text().replace(f"$YOUR_PATH/{mod}", str(SPLITS / mod))
            text = text.replace(f"$YOUR_PATH/{prefix}_", str(SPLITS / mod / (prefix + "_")))
            if "$YOUR_PATH" in text:
                raise ValueError(f"Unresolved paths in {source}")
            script.write_text(text)
            subprocess.run([sys.executable, str(script)], cwd=root, check=True)
            for kind in (["grade"] if mod == "OCT" else ["grade", "lesion"]):
                name = f"{prefix}_{kind}"
                training = []
                for split in ("train", "valid", "test"):
                    samples = json.loads((data / f"{name}_{split}.json").read_text())
                    with (SPLITS / mod / f"{prefix}_{split}.csv").open() as f:
                        rows = list(csv.DictReader(f))
                    for sample, row in zip(samples, rows, strict=True):
                        path = SPLITS / mod / row["image"]
                        if sample["images"] != [str(path)] or not path.is_file():
                            raise ValueError(f"Invalid image mapping in {name}/{split}")
                    if split != "test":
                        training.extend(samples)
                if training != json.loads((data / f"{name}_train_valid.json").read_text()):
                    raise ValueError(f"Unexpected merged data in {name}")
                merged.extend(training)
                info[name + "_test"] = len(samples)
        (data / "multi_modal.json").write_text(json.dumps(merged, ensure_ascii=False))
        info["multi_modal"] = len(merged)
        datasets = {name: {"file_name": name + ".json", "formatting": "sharegpt",
                           "columns": {"messages": "messages", "images": "images"},
                           "tags": {"role_tag": "role", "content_tag": "content",
                                    "user_tag": "user", "assistant_tag": "assistant"}} for name in info}
        (data / "dataset_info.json").write_text(json.dumps(datasets, indent=2))
        (data / "counts.json").write_text(json.dumps(info, indent=2))
        data.rename(dest / "data_lf")
        print(info)


if __name__ == "__main__":
    os.umask(0o077)
    build()
