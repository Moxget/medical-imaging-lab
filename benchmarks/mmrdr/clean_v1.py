"""Apply the reviewed MMRDR v1 correction and tr-only removal list. Dry run by default."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil

from run import DATA, split_data

BACKUP = DATA.parent / "backups/train-cleanup-v1"
SOURCES = {
    "CFP": ("FP.csv", "26ed97a9d428b8d6d095d52f547a574b2cb4ad2fa475caf60497cb0bfeeee92c", 96),
    "UWF": ("UWF.csv", "b784d1c41209f91b12715953a52001855e31e20c4c6a74061df7afee0367f201", 8),
}
OLD = b'UWF,img/tr000215.jpg,1,"[1, 0, 2, 0, 0, 0, 0]",1\n'
NEW = b'UWF,img/tr000215.jpg,1,"[1, 0, 1, 0, 0, 0, 0]",1\n'


def plan(mod, rows):
    name, expected, count = SOURCES[mod]
    folder = DATA / f"MMRDR-{mod}"
    meta = folder / name
    original = meta.read_bytes()
    if hashlib.sha256(original).hexdigest() != expected or (folder / "split_v1.csv").exists():
        raise ValueError(f"Expected the unmodified release: {meta}")
    parts = split_data(folder, name, 5)
    membership = {f: split for split, part in parts.items() for f in part.image}
    remove = {"img/" + r["remove"] for r in rows}
    if len(remove) != count or len(rows) != count:
        raise ValueError(f"Unexpected removal count for {mod}")
    for row in rows:
        src, keep = "img/" + row["remove"], "img/" + row["retain"]
        if (not re.fullmatch(r"img/tr[0-9]{6}\.jpg", src) or keep in remove
                or keep not in membership or membership[src] != row["original_split"]):
            raise ValueError(row)
        data = (folder / src).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"] or data != (folder / keep).read_bytes():
            raise ValueError(f"Unverified duplicate: {src}")
    if mod == "UWF":
        if original.count(OLD) != 1:
            raise ValueError("Expected exactly one UWF correction")
        original = original.replace(OLD, NEW)
    lines = original.splitlines(keepends=True)
    cleaned = b"".join(line for line in lines if line.split(b",", 2)[1].decode() not in remove)
    split_csv = "image,split\n" + "".join(
        f"{image},{split}\n" for image, split in membership.items()
        if split != "test" and image not in remove)
    print(mod, "remove", count, "retained records", cleaned.count(b"\n") - 1)
    return meta, cleaned, split_csv, sorted(folder / image for image in remove)


def apply(plans):
    BACKUP.mkdir(parents=True, exist_ok=False)
    moved, replaced, created = [], [], []
    try:
        # Stage each new CSV and back up both originals before changing the data tree.
        for meta, cleaned, order, _ in plans:
            base = BACKUP / meta.parent.name
            (base / "img").mkdir(parents=True)
            shutil.copy2(meta, base / meta.name)
            (base / "clean.csv").write_bytes(cleaned)
            (base / "split_v1.csv").write_text(order)
        for meta, _, _, files in plans:
            base = BACKUP / meta.parent.name
            for src in files:
                dest = base / "img" / src.name
                src.rename(dest)
                moved.append((src, dest))
            sidecar = meta.parent / "split_v1.csv"
            (base / sidecar.name).rename(sidecar)
            created.append(sidecar)
            (base / "clean.csv").replace(meta)
            replaced.append((meta, base / meta.name))
    except BaseException:
        for meta, old in replaced:
            shutil.copy2(old, meta)
        for sidecar in created:
            sidecar.rename(BACKUP / sidecar.parent.name / sidecar.name)
        for src, dest in moved:
            dest.rename(src)
        raise
    print("Backups:", BACKUP)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with Path(__file__).with_name("remove_v1.csv").open() as stream:
        manifest = list(csv.DictReader(stream))
    plans = [plan(mod, [r for r in manifest if r["modality"] == mod]) for mod in SOURCES]
    if args.apply:
        apply(plans)
    else:
        print("Dry run only. No data modified.")
