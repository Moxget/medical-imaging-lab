"""Wait for verified downloads and free GPUs. Run one zero-shot model at a time."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from download import ROOT, REVISIONS

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
OUT = LAB / "outputs/mmrdr/baselines-v1/vlm"
sys.path.insert(0, str(LAB / "MMRDR_Evaluation"))
from compute_from_jsonl import MODES, read_jsonl, compute_metrics

TASKS = ("fp_grade", "fp_lesion", "uwf_grade", "uwf_lesion", "oct_grade")
TARGETS = {
    "InternVL3-38B-hf": [(.615,.285), (.544,.294), (.364,.278), (.220,.341), (.543,.261)],
    "InternVL3-78B-hf": [(.625,.356), (.550,.249), (.371,.280), (.257,.323), (.183,.165)],
    "HuatuoGPT-Vision-34B": [(.634,.433), (.517,.230), (.453,.413), (.152,.239), (.215,.240)]
}
NAMES = {k.split("/")[1]: v for k, v in REVISIONS.items()}


def free_gpus():
    query = ["nvidia-smi", "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"]
    rows = subprocess.check_output(query, text=True).splitlines()
    return [uuid for uuid, free, busy in (row.split(", ") for row in rows)
            if int(free) >= 23000 and int(busy) < 5]


def write(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(content)
    temp.replace(path)


def score(folder, counts):
    scores = {}
    for key in TASKS:
        path = folder / (key + ".jsonl")
        if not path.exists():
            continue
        mode = "dme" if key == "oct_grade" else key.split("_")[1]
        classes, multi = MODES[mode]
        pred, truth = read_jsonl(path, multi)
        if len(pred) != counts[key + "_test"]:
            continue
        invalid = 0 if multi else sum(value not in classes for value in pred)
        if invalid:
            scores[key] = f"存在 {invalid} 条未匹配类别的输出，保留原文待核查"
            continue
        metrics = compute_metrics(pred, truth, classes, multi)
        scores[key] = {k: float(metrics[k]) for k in ("avg_accuracy", "avg_f1")}
    write(folder / "scores.json", json.dumps(scores, ensure_ascii=False, indent=2))
    return scores


def report(active, counts):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# MMRDR 视觉语言模型零样本复现", "", stamp, "",
             "|模型|已下载 GB / 总计 GB|状态|已保存预测 / 总数|",
             "|---|---:|---|---:|"]
    details = ["", "|模型|任务|论文 Acc / F1|实测 Acc / F1|", "|---|---|---|---|"]
    for name, rev in NAMES.items():
        dest, folder = ROOT / name, OUT / name
        files = json.loads((ROOT / (name + ".json")).read_text())["siblings"]
        files = [x for x in files if x["rfilename"] not in (".gitattributes", "README.md")]
        total = sum(x["size"] for x in files)
        size = 0
        for entry in files:
            for suffix in ("", ".partial"):
                try:
                    size += (dest / (entry["rfilename"] + suffix)).stat().st_size
                    break
                except FileNotFoundError:
                    pass
        state = "下载中" if (ROOT / "download.log").stat().st_mtime > time.time()-3600 else "下载待核查"
        if (dest / "DOWNLOAD_PAUSED").is_file():
            state = "下载已暂停"
        if (dest / "VERIFIED").exists():
            state = "等待空闲显卡"
        if active == name:
            state = "推理中"
        if (folder / "exit.code").exists():
            state = "已结束，见下表" if (folder / "exit.code").read_text().strip() == "0" else "异常，检查日志"
        n = sum(p.read_bytes().count(b"\n") for p in folder.glob("*.jsonl"))
        wanted = sum(counts[key + "_test"] for key in TASKS)
        lines.append(f"|[{name}]({name}/run.log)|{size/1e9:.2f} / {total/1e9:.2f}|{state}|{n} / {wanted}|")
        scores = json.loads((folder / "scores.json").read_text()) if (folder / "scores.json").exists() else {}
        for key, (a, f) in zip(TASKS, TARGETS[name]):
            value = scores.get(key, "—")
            if isinstance(value, dict):
                value = f"{value['avg_accuracy']:.4f} / {value['avg_f1']:.4f}"
            details.append(f"|{name}|{key}|{a:.3f} / {f:.3f}|{value}|")
    lines.extend(details + ["", "下载量包含未校验分片。仅在全部文件校验完成后启动该模型。"
                            "按作者 compute_from_jsonl.py 计算病灶完全匹配准确率和宏 F1，"
                            "与普通视觉模型的逐标签平均准确率口径不同。",
                            "采用 BF16 多卡分层推理，未进行 LoRA 微调。[论文表 3](https://www.nature.com/articles/s41597-026-07005-9/tables/3)", ""])
    write(OUT / "REPORT.md", "\n".join(lines))


def main():
    while not all((ROOT / (name + ".json")).exists() for name in NAMES):
        time.sleep(10)
    counts = json.loads((OUT / "data_lf/counts.json").read_text())
    for name in NAMES:
        (OUT / name).mkdir(exist_ok=True)
        (OUT / name / "run.log").touch(exist_ok=True)
    while True:
        report(None, counts)
        pending = [name for name in NAMES if not (OUT / name / "exit.code").exists()]
        if not pending:
            break
        for name in pending:
            marker = ROOT / name / "VERIFIED"
            if not marker.exists() or marker.read_text().strip() != NAMES[name]:
                continue
            needed = 8 if "78B" in name else 4
            devices = free_gpus()[:needed]
            if len(devices) < needed:
                continue
            folder = OUT / name
            project = HERE / "huatuo" if "Huatuo" in name else HERE
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices), TRANSFORMERS_OFFLINE="1",
                       HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
            cmd = ["uv", "run", "--frozen", "--offline", "--project", str(project),
                   "python", "-B", str(HERE / "infer.py"), name]
            with (folder / "run.log").open("a") as log:
                print(datetime.now(timezone.utc), devices, file=log, flush=True)
                with subprocess.Popen(cmd, env=env, stdout=log, stderr=log) as proc:
                    while proc.poll() is None:
                        report(name, counts)
                        try:
                            proc.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            pass
                code = proc.returncode
            try:
                scores = score(folder, counts)
                if len(scores) != len(TASKS):
                    code = code or 1
            except Exception as exc:
                print(name, repr(exc), flush=True)
                code = code or 1
            write(folder / "exit.code", str(code))
            break
        else:
            time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
