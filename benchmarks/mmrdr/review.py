"""Build a new, self-contained MMRDR review directory. Never edit the dataset."""
import ast
import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run import DATA, OUTPUT, split_data
from audit import digest

# A group appears once, in its highest-priority category.
KINDS = {
    "A": "病灶标记越界",
    "B": "跨原始训练与测试",
    "C": "跨本地训练与验证",
    "D": "仅测试集内重复",
    "E": "仅训练集内重复",
    "F": "仅验证集内重复",
}


def collect():
    rows = []
    for mod in ("CFP", "OCT", "UWF"):
        folder = DATA / f"MMRDR-{mod}"
        name = "FP.csv" if mod == "CFP" else f"{mod}.csv"
        parts = split_data(folder, name, 3 if mod == "OCT" else 5)
        local = {f: split for split, frame in parts.items() for f in frame.image}
        if set(local) != {p.relative_to(folder).as_posix() for p in (folder/"img").glob("*.jpg")}:
            raise ValueError(f"CSV and images differ in {mod}")
        with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                image = row["image"]
                path = folder / image
                invalid = False
                if mod != "OCT":
                    try:
                        flags = ast.literal_eval(row["lesion"])
                        invalid = (not isinstance(flags, list) or len(flags) != 7 or
                                   any(type(v) is not int or v not in (0, 1) for v in flags))
                    except (ValueError, SyntaxError):
                        invalid = True
                rows.append(dict(row, mod=mod, file=path.name, source=str(path),
                                 csv=name, line=reader.line_num, split=local[image],
                                 invalid=invalid, size=path.stat().st_size))
    groups = defaultdict(list)
    with ThreadPoolExecutor(4) as pool:
        for r, sha in zip(rows, pool.map(digest, (Path(r["source"]) for r in rows))):
            r["sha256"] = sha
            groups[sha].append(r)
    issues = []
    for sha, members in groups.items():
        if len(members) == 1 and not members[0]["invalid"]:
            continue
        first = Path(members[0]["source"]).read_bytes()
        for r in members[1:]:
            if Path(r["source"]).read_bytes() != first:
                raise ValueError(f"Byte mismatch in {sha}")
        splits = {r["split"] for r in members}
        cross = "test" in splits and len(splits) > 1
        val = {"train", "val"} <= splits
        conflicts = [f for f in ("grade", "lesion", "lr") if len({r[f] for r in members}) > 1]
        kind = ("A" if len(members) == 1 else "B" if cross else "C" if val else
                {"test": "D", "train": "E", "val": "F"}[members[0]["split"]])
        issues.append(dict(kind=kind, cross=cross, val=val, conflicts=conflicts, rows=members))
    issues.sort(key=lambda g: (g["kind"], g["rows"][0]["mod"], g["rows"][0]["file"]))
    print("Scanned", len(rows), "files. Cross-modality groups",
          sum(len({r["mod"] for r in g["rows"]}) > 1 for g in issues))
    return issues


def build(out):
    issues = collect()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    counts = Counter()
    for g in issues:
        kind = g["kind"]
        counts[kind] += 1
        gid = f"{kind}{counts[kind]:03d}"
        g["id"] = gid
        folder = out / f"{kind}_{KINDS[kind]}" / gid
        folder.mkdir(parents=True)
        for r in g["rows"]:
            copy = folder / f'{r["mod"]}_{r["file"]}'
            shutil.copyfile(r["source"], copy)
            if digest(copy) != r["sha256"]:
                raise ValueError(f"Copy verification failed for {copy}")
            r["copy"] = copy.relative_to(out).as_posix()
        with (folder/"labels.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(g["rows"][0]))
            writer.writeheader()
            writer.writerows(g["rows"])
    with (out/"files.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["组号","类别","跨tr_ts","跨train_val","组内冲突","模态","文件名","本地划分","原表","行号","grade","lesion","lr","病灶越界","字节数","SHA256","副本","原件"])
        for g in issues:
            for r in g["rows"]:
                writer.writerow([g["id"], KINDS[g["kind"]], int(g["cross"]), int(g["val"]),
                                 ",".join(g["conflicts"]), r["mod"], r["file"], r["split"], r["csv"],
                                 r["line"], r["grade"], r["lesion"], r["lr"], int(r["invalid"]),
                                 r["size"], r["sha256"], r["copy"], r["source"]])
    (out/"groups.json").write_text(json.dumps(issues, ensure_ascii=False, indent=2))
    print(out, counts, "files", sum(len(g["rows"]) for g in issues),
          "conflict groups", sum(bool(g["conflicts"]) for g in issues))


if __name__ == "__main__":
    os.umask(0o077)
    build(OUTPUT / "review")
