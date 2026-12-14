"""Read-only audit of MMRDR CSV labels, file coverage and byte-identical images."""
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

from run import DATA, OUTPUT, split_data


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(mod):
    folder = DATA / f"MMRDR-{mod}"
    parts = split_data(folder, "FP.csv" if mod == "CFP" else f"{mod}.csv", 3 if mod == "OCT" else 5)
    names = {name: split for split, frame in parts.items() for name in frame.image}
    files = {f"img/{p.name}" for p in (folder / "img").glob("*.jpg") if p.stat().st_size}
    if files != names.keys():
        raise ValueError(f"{mod}: missing/empty {len(names.keys()-files)}, unlisted {len(files-names.keys())}")
    invalid = []
    if mod != "OCT":
        for frame in parts.values():
            for row in frame.itertuples():
                flags = ast.literal_eval(row.lesion)
                if len(flags) != 7 or not set(flags) <= {0, 1}:
                    invalid.append(row.image)
    groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, sha in zip(names, pool.map(digest, (folder / n for n in names))):
            groups[sha].append(name)
    duplicates = [group for group in groups.values() if len(group) > 1]
    return {
        "files": len(files), "split_counts": {s: len(d) for s, d in parts.items()},
        "invalid_lesions": invalid, "duplicate_groups": len(duplicates),
        "tr_ts_overlap": sum(len({n[4:6] for n in group}) > 1 for group in duplicates),
        "train_val_overlap": sum({"train", "val"} <= {names[n] for n in group} for group in duplicates),
        "duplicates": duplicates,
    }


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {mod: audit(mod) for mod in ("OCT", "CFP", "UWF")}
    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2))
    for mod, result in report.items():
        print(mod, {k: v for k, v in result.items() if k != "duplicates"})
