"""Make the data layout expected by the original MMRDR shell scripts."""
from pathlib import Path
import hashlib
import os
from run import DATA, OUTPUT, split_data

HERE = Path(__file__).resolve().parent
SUITE = OUTPUT / "baselines-v1"
SPLITS = SUITE / "splits"


def prepare():
    for entry in (HERE / "v1.sha256").read_text().splitlines():
        expected, rel = entry.split()
        if hashlib.sha256((DATA / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected annotations: {rel}")
    for mod, prefix in (("OCT", "oct"), ("CFP", "fp"), ("UWF", "uwf")):
        raw = DATA / f"MMRDR-{mod}"
        parts = split_data(raw, prefix.upper() + ".csv", 3 if mod == "OCT" else 5)
        folder = SPLITS / mod
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "img").exists():
            (folder / "img").symlink_to((raw / "img").resolve(), target_is_directory=True)
        if not (folder / "img").samefile(raw / "img"):
            raise ValueError(f"Unexpected images for {mod}")
        for split, df in parts.items():
            ref = OUTPUT / "mmrdr-v1" / (mod + "_grade") / (split + ".csv")
            data = df.to_csv(index=False).encode()
            if ref.exists() and ref.read_bytes() != data:
                raise ValueError(f"Differs from RETFound split: {ref}")
            if mod != "OCT":
                import json
                for flags in df.lesion:
                    labels = json.loads(flags)
                    if len(labels) != 7 or set(labels) - {0, 1}:
                        raise ValueError("Invalid lesion labels")
            suffix = "valid" if split == "val" else split
            path = folder / f"{prefix}_{suffix}.csv"
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError(path)
            if not path.exists():
                path.write_bytes(data)
            if mod == "OCT":
                alias = folder / f"oct_{split}_data.csv"
                if not alias.exists():
                    alias.symlink_to(path.name)
            print(mod, split, len(df), hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    os.umask(0o077)
    prepare()
