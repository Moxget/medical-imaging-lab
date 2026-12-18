"""Read an isolated RETFound run directory and report only final held-out metrics."""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import time

REFERENCE = "https://www.nature.com/articles/s41597-026-07005-9/tables/3"
# Table 3, RETFound FT. Order: accuracy, F1, original test size.
TARGETS = {
    "OCT_grade": (0.897, 0.759, 562),
    "CFP_grade": (0.822, 0.714, 2225),
    "UWF_grade": (0.736, 0.712, 2597),
    "CFP_lesion": (0.951, 0.682, 2225),
    "UWF_lesion": (0.920, 0.769, 2597),
}


def read(path):
    return path.read_text(errors="replace") if path.is_file() else ""


def exact_accuracy(row):
    # Historical CSVs and single-label grading runs have no exact-match field.
    if row.get("acc_exact") in (None, ""):
        return None
    value = float(row["acc_exact"])
    if not 0 <= value <= 1:
        raise ValueError("Invalid exact accuracy")
    return value


def status(root, key):
    acc, f1, n = TARGETS[key]
    folder = root / key
    task = folder / key.split("_")[1] / "task"
    log = read(folder / "run.log")
    # The upstream evaluator also calls validation "Test Metrics". Only the
    # final CSV written after checkpoint reload is eligible for comparison.
    count = len(read(task / "log.txt").splitlines())
    code = read(root / f"{key}.exit").strip()
    increases = re.findall(r"F1 increase: .*? => ([0-9.eE+-]+)", log)
    val = max(map(float, increases), default=None)
    state = "训练中" if log else "等待启动"
    row = dict(task=key, status=state, epochs=count, best_val_f1=val,
               n_test=n, paper_acc=acc, paper_f1=f1, test_acc=None,
               test_f1=None, delta_acc_pp=None, delta_f1_pp=None, match_3dp=None, acc_exact=None)
    if not code:
        if count == 100:
            row["status"] = "测试中"
        if log and time.time() - (folder / "run.log").stat().st_mtime > 900:
            row["status"] = "日志超过15分钟未更新"
        return row
    if code != "0":
        row["status"] = f"失败（{code}）"
        return row
    try:
        meta = json.loads((folder / "run.json").read_text())
        rows = list(csv.DictReader(read(task / "metrics_test.csv").splitlines()))
        test_count = len(read(folder / "test.csv").splitlines()) - 1
        if (meta["mode"] != "full" or meta["target"] != key.split("_")[1]
                or count != 100 or len(rows) != 1 or test_count != n
                or "Evaluation results:" not in log):
            raise ValueError("Missing full test evidence")
        a, f = (float(rows[0][field]) for field in ("acc_avg", "f1_macro"))
        if not (0 <= a <= 1 and 0 <= f <= 1):
            raise ValueError("Invalid metrics")
        row.update(status="已完成", test_acc=a, test_f1=f, acc_exact=exact_accuracy(rows[0]),
                   delta_acc_pp=(a-acc)*100, delta_f1_pp=(f-f1)*100, match_3dp=round(a,3)==acc and round(f,3)==f1)
    except (OSError, ValueError, KeyError, TypeError):
        row["status"] = "输出待核查"
    return row


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(data)
    tmp.replace(path)


def report(root):
    rows = [status(root, key) for key in TARGETS]
    done = [r for r in rows if r["status"] == "已完成"]
    matches = sum(r["match_3dp"] for r in done)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# MMRDR v1 · RETFound 实测对照", "",
        f"更新于 {stamp}　|　已完成 {len(done)}/5 项　|　两项指标均与论文三位小数相同的任务数为 {matches}。", "",
        "仅在完成 100 轮并重载验证集最佳权重后填入测试结果。差值为实测减论文，单位为百分点。", "",
        "|任务|状态|已完成轮数|最佳验证 F1|论文 Acc|测试 Acc|差值|论文 F1|测试 F1|差值|整图 Exact ACC|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        key = r["task"]
        values = [f"[{key}]({key}/run.log)", r["status"], f'{r["epochs"]}/100']
        for field in ("best_val_f1","paper_acc","test_acc","delta_acc_pp","paper_f1","test_f1","delta_f1_pp","acc_exact"):
            value = r[field]
            values.append("—" if value is None else (f"{value:+.2f}" if field.startswith("delta") else f"{value:.4f}"))
        lines.append("|" + "|".join(values) + "|")
    lines.extend(["",f"目标来自 [Tang 等，Scientific Data，表 3 的 RETFound FT 行]({REFERENCE})。",
        "分级使用整体准确率和宏 F1。病灶任务使用七个标签各自准确率的均值和宏 F1，阈值为 0.5。整图 Exact ACC 要求七项全部正确，含全阴性图。分级或缺失值显示为 —。", "",
        "CFP 和 UWF 使用清理版，训练侧共移出 104 张，UWF 有一条病灶标记按用户指定修正。官方测试集保持不变。"
        "验证集为本地划分。原始 OCT 标签 0/1/2 共 1006/220/1712 张，与[论文表 2](https://www.nature.com/articles/s41597-026-07005-9/tables/2) 的 1017/280/1641 张有差异。"
        "本次使用单个种子 0，数值一致只表示报告精度下相同。", ""])
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    write(root / "comparison.csv", buf.getvalue())
    write(root / "REPORT.md", "\n".join(lines))
    return all(read(root / f"{key}.exit").strip() for key in TARGETS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    while True:
        complete = report(args.root)
        if not args.watch or complete:
            break
        time.sleep(60)
