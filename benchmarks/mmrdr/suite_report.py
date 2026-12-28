"""Summarize the original shell scripts and the completed RETFound run."""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from paper_report import REFERENCE, TARGETS, exact_accuracy, read, status, write

BASE = Path(__file__).resolve().parents[2] / "outputs/mmrdr/baselines-v1"
TASKS = ("CFP_grade", "CFP_lesion", "UWF_grade", "UWF_lesion", "OCT_grade")
# Accuracy and F1 in Table 3 column order.
PAPER = {
    "resnet": [(0.823, 0.702), (0.944, 0.671), (0.745, 0.733), (0.923, 0.774), (0.890, 0.701)],
    "vit": [(0.805, 0.694), (0.940, 0.682), (0.690, 0.676), (0.910, 0.766), (0.883, 0.700)],
    "keepfit": [(0.787, 0.684), (0.929, 0.643), (0.662, 0.660), (0.883, 0.716), (0.778, 0.664)],
    "flair": [(0.806, 0.707), (0.922, 0.673), (0.666, 0.659), (0.870, 0.685), (0.728, 0.559)],
    "retfound": [TARGETS[key][:2] for key in TASKS],
}
NAMES = {"resnet": "ResNet-50", "vit": "ViT-L/16", "keepfit": "KeepFIT",
         "flair": "FLAIR", "retfound": "RETFound"}
LESIONS = ("MA", "HE", "IH", "VB-IRMA", "NVM", "VH", "RD")


def probe_metrics(folder, labels, rows):
    # Only load locally produced results in private run directories.
    grade = labels == ("grade",)
    truth = np.array([int(r["grade"]) if grade else json.loads(r["lesion"]) for r in rows])
    preds = []
    classes = (3 if folder.name == "OCT" else 5) if grade else 2
    for i, label in enumerate(labels):
        result = np.load(folder / (label + ".npy"), allow_pickle=True).item()
        if not np.array_equal(result["ref"], truth if grade else truth[:, i]):
            raise ValueError(f"Test label mismatch in {folder}/{label}")
        p = result["pred"]
        if (p.shape != (len(rows), classes) or not np.allclose(p.sum(axis=1), 1)
                or not np.all((p >= 0) & (p <= 1))):
            raise ValueError(f"Bad probabilities in {folder}/{label}")
        preds.append(p.argmax(axis=1))
    pred = preds[0] if grade else np.column_stack(preds)
    exact = None if grade else accuracy_score(truth, pred)
    return float(np.mean(truth == pred)), f1_score(truth, pred, average="macro", zero_division=0), exact


RETESTED = "已完成（复测通过）"
WRAPPER_ERROR = "benchmarks/mmrdr/finetune_job.sh: line 50: --frozen: command not found"


def test_metrics(path):
    row, = list(csv.DictReader(path.read_text().splitlines()))
    return float(row["acc_avg"]), float(row["f1_macro"]), exact_accuracy(row)


def inspect(model, key, n):
    mod, target = key.split("_")
    if model == "retfound":
        old = status(BASE.parent / "mmrdr-v1", key)
        return old["status"], f'{old["epochs"]}/100', old["test_acc"], old["test_f1"], old["acc_exact"]
    probe = model in ("keepfit", "flair")
    folder = BASE / model / (mod if probe else key)
    code = read(folder / "exit.code").strip()
    log = folder / "run.log"
    progress = "—"
    if not log.is_file():
        if probe and read(folder.parent / "exit.code").strip():
            return "队列异常", progress, None, None, None
        if probe and "Starting" not in read(BASE / f"{model}.queue.log"):
            return "待校验权重", progress, None, None, None
        return "等待启动", progress, None, None, None
    state = "运行中"
    if probe:
        labels = ("grade",) if target == "grade" else LESIONS
        count = sum((folder / (label + ".npy")).is_file() for label in labels)
        progress = f"{count}/{len(labels)}"
        if count == 0 and target == "lesion" and not (folder / "grade.npy").exists():
            state = "等待分级"
        if count == len(labels):
            rows = test_rows(mod, n)
            return "已完成", progress, *probe_metrics(folder, labels, rows)
    else:
        task = next(folder.glob("output_dir/*/task"), None)
        count = len(read(task / "log.txt").splitlines()) if task else 0
        progress = f"{count}/100"
        if count == 100:
            state = "测试中"
        if code and count == 100:
            text = read(log)
            retest = folder / "retest/metrics_test.csv"
            recover = (model == "resnet" and code == "127" and retest.is_file()
                       and text.rstrip().endswith(WRAPPER_ERROR))
            if (code == "0" or recover) and "Evaluation results:" in text:
                test_rows(mod, n)
                metrics = test_metrics(task / "metrics_test.csv")
                if code == "0":
                    return "已完成", progress, *metrics
                if metrics == test_metrics(retest):
                    return RETESTED, progress, *metrics
                return "复测不一致", progress, None, None, None
    if code:
        state = "输出待核查" if code == "0" else f"失败 ({code})"
    elif time.time() - log.stat().st_mtime > 900:
        state = "日志已停更超过15分钟"
    return state, progress, None, None, None


def test_rows(mod, n):
    prefix = {"CFP": "fp", "UWF": "uwf", "OCT": "oct"}[mod]
    data = (BASE / "splits" / mod / f"{prefix}_test.csv").read_bytes()
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    if len(rows) != n or data != (BASE.parent / "mmrdr-v1" / f"{mod}_grade/test.csv").read_bytes():
        raise ValueError(f"Inconsistent test data for {mod}")
    return rows


def report():
    rows = []
    for model, targets in PAPER.items():
        for key, (pa, pf) in zip(TASKS, targets):
            n = TARGETS[key][2]
            try:
                state, progress, a, f, exact = inspect(model, key, n)
                if state in ("已完成", RETESTED) and not (0 <= a <= 1 and 0 <= f <= 1):
                    raise ValueError("Invalid metrics")
            except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError) as error:
                print(model, key, error, flush=True)
                state, progress, a, f, exact = "输出待核查", "—", None, None, None
            rows.append(dict(model=NAMES[model], task=key, status=state, progress=progress, n_test=n,
                             paper_acc=pa, test_acc=a, delta_acc_pp=None if a is None else 100*(a-pa),
                             paper_f1=pf, test_f1=f, delta_f1_pp=None if f is None else 100*(f-pf),
                             acc_exact=exact))
    done = sum(r["status"] in ("已完成", RETESTED) for r in rows[:-5])
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# MMRDR v1 视觉模型复现", "", f"{stamp}　新增实验完成 {done}/20 项，另列 RETFound 供比较。", "",
             "微调进度按轮次计，线性探测按已保存的测试预测文件数计。差值为实测减论文，单位为百分点。", "",
             "|模型|任务|状态|进度|测试量|论文 Acc|测试 Acc|差值|论文 F1|测试 F1|差值|整图 Exact ACC|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        values = []
        for field, value in row.items():
            if field.startswith("delta") and value is not None:
                values.append(f"{value:+.2f}")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append("—" if value is None else str(value))
        lines.append("|" + "|".join(values) + "|")
    if any(r["status"] == RETESTED for r in rows):
        lines.extend(["", "标为“复测通过”的任务在测试结束后遇到启动脚本错误，原始退出码 127 已保留。"
                      "使用验证集最佳权重独立复测，准确率和宏 F1 均与原始测试记录完全一致。"
                      "[复测日志](resnet/retest.log)"])
    lines.extend(["", f"论文基准取自 [MMRDR 表 3]({REFERENCE})。只列测试结果，验证集指标不参与对照。",
                  "分级采用整体准确率和宏 F1。病灶采用七项二分类准确率的均值及七个阳性类别的宏 F1。"
                  "整图 Exact ACC 要求七项全部正确，含全阴性图。分级或缺失值显示为 —。"
                  "KeepFIT、FLAIR 根据原脚本保存的逐样本概率取最大概率类别，并核对测试标签和顺序后汇总。",
                  "本次使用与 RETFound 相同的 v1 清理版、固定测试集和本地验证划分。训练侧移除 104 张，修正 1 条 UWF 标签。"
                  "OCT 原始标签分布与论文表 2 存在差异，详见 [RETFound 报告](../mmrdr-v1/REPORT.md)。",
                  "本表不含视觉语言模型。", ""])
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    write(BASE / "comparison.csv", buf.getvalue())
    write(BASE / "REPORT.md", "\n".join(lines))
    return (all((BASE / model / key / "exit.code").exists() for model in ("resnet", "vit") for key in TASKS)
            and all((BASE / model / "exit.code").exists() for model in ("keepfit", "flair")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    while not report() and args.watch:
        time.sleep(60)
