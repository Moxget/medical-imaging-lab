# Benchmark 运行与维护指南

这里集中维护数据检查、训练、测试和指标汇总的脚本与依赖。计划、结果入口和复盘统一放在主仓库的本地目录 `实验管理/`。需要运行或排查任务时再使用本指南。

MMRDR 全量实验的[实时结果、后台队列和复现入口](mmrdr/README.md)单独维护。

所有命令从 `medical-imaging-lab` 根目录执行。先按任务选入口。

| 任务 | 使用的源码 | 本地入口 |
| --- | --- | --- |
| MMRDR 的 OCT、CFP、UWF 分级 | `MMRDR_Evaluation/RETFound`，提交 `5d223f4` | [mmrdr/run.py](mmrdr/run.py) |
| 独立 RETFound 的 IDRiD 验证与新数据集分类 | `RETFound`，提交 `42bae98`，附本地补丁 | [retfound/run.py](retfound/run.py) |

两套入口共享预训练权重，各自使用独立的 uv 环境。MMRDR 根据验证集宏 F1 选模型。独立入口默认按宏 F1、宏 OVR AUROC 和未加权 kappa 的均值选模型。比较方法时应先统一选择标准和数据划分。

## 本机快速运行

本机已完成初始化。下面每条训练命令默认只跑 1 轮小样本。可按空闲情况更换显卡编号。

```bash
cd /data/lr/medical-imaging-lab
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4
uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/run.py OCT
uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/run.py CFP
uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/run.py UWF
uv run --project benchmarks/retfound --frozen python benchmarks/retfound/run.py
```

脚本在 `outputs/mmrdr/` 或 `outputs/retfound/` 下创建独立的原始目录。按北京时间启动日将运行记录归档到 `outputs/<项目>/YYYYMMDD/YYYYMMDD-N/`，保留脚本使用的原始路径。查看 `run.json`、`run.log`、`metrics_test.csv` 和混淆矩阵。小样本流程重载最佳权重并测试后清理临时检查点。正式训练会保留检查点。

## 换机器或重建

```bash
git submodule update --init -- RETFound MMRDR_Evaluation
uv sync --project benchmarks/retfound --locked --python 3.10
uv sync --project benchmarks/mmrdr --locked --python 3.10
bash benchmarks/retfound/import_local.sh /data/lr/inspiration/RETFound
(cd weights/RETFound && sha256sum -c ../../benchmarks/retfound/SHA256SUMS)
```

- 导入脚本使用现有旧项目的目录结构。6 份完整的 `.pth` 和相关说明复制到 `weights/RETFound/`，通过 `RETFound/weights` 访问。已有文件不会被覆盖，内容不一致时会停止。校验清单以本机旧文件为基准。
- `RETFound/Data_split` 指向 `data/RETFound/`。8 套划分及 40 张 IDRiD 验证样本链接到原始数据存储位置。换机器时需要挂载相应数据或重建链接。旧项目的环境、下载缓存、历史训练记录和不完整下载文件均未迁移。
- [local.patch](retfound/local.patch) 保存旧项目相对指定上游版本的三份 Python 源码差异，包含本地加载、池化修复和评估导出。独立入口在每次运行的 `source/` 副本上应用补丁，需要系统安装 `patch`。MMRDR 直接调用它自己的 `main.py`。
- uv 只管理 Python 依赖。需另备可用 NVIDIA 驱动及 GPU。依赖变化时在对应目录执行 `uv add 包名` 或 `uv remove 包名`，同时维护 `pyproject.toml` 和 `uv.lock`。

## MMRDR 数据检查与正式训练

默认数据根目录是主仓库旁的 `multi-data/MMRDR/dataset`。可通过 `MMRDR_DATA` 指向包含三个 `MMRDR-*` 目录的绝对路径。保留官方 `ts` 测试集。原始版按 grade 分层，从 `tr` 取 1/8 做验证，随机种子为 0。清理版优先读取各模态的 `split_v1.csv`，保持其余样本的集合归属和顺序。这是本地划分，作者未提供逐图验证名单。

```bash
uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/audit.py
```

### MMRDR 清理版 v1（2026-12-14）

共 24,356 张，原始版 24,460 张。原始 `tr` 包含本地训练集与验证集。共移出 104 张及对应 CSV 行，其中本地训练 100 张、本地验证 4 张。每张都已和保留副本逐字节比对。OCT、所有 `ts` 样本及其标注均未改变。

| 模态 | 移出 tr | 当前训练 | 当前验证 | 当前测试 | 跨 tr/ts 重复组（前 → 后） | 跨训练/验证重复组（前 → 后） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OCT | 0 | 2079 | 297 | 562 | 0 → 0 | 0 → 0 |
| CFP | 96 | 7689 | 1108 | 2225 | 34 → 0 | 8 → 0 |
| UWF | 8 | 6823 | 976 | 2597 | 2 → 0 | 3 → 0 |

- 按用户指定，将 UWF 的 `img/tr000215.jpg` 第三个 lesion 标记从 2 改为 1，新值为 `[1, 0, 1, 0, 0, 0, 0]`。此改动只修订标注，未进行临床复判。全部 grade 保持原值。
- [逐图移出与保留清单](mmrdr/remove_v1.csv) 沿用原复核组号。B 组保留测试侧，移出 38 张 tr，其中 B011 的三个 tr 副本均移出。C 组保留原本地验证侧，移出 10 张。E 组保留文件名排序靠前的一张，移出 56 张。
- D 组 4 对 CFP 测试集内部重复仍保留，以维持官方测试集。重复判定仅覆盖文件字节完全相同的图像，无法据此验证患者独立性。
- `outputs/mmrdr/audit.json` 为清理后结果。原始复核包 `outputs/mmrdr/review/` 和 `audit-original.json` 记录清理前状态。历史运行目录中的 CSV 仍对应旧版本。

### 数据版本复现与恢复

Git 保存脚本、移出清单和 [标注及划分校验值](mmrdr/v1.sha256)。实际数据目录独立于 Git，切换分支不改变数据。**当前机器已应用 v1**。仅在未经修改的 MMRDR 原始副本上执行以下复现命令。需要恢复旧版本时，在另一目录复制现有 dataset，放回备份中的同名原表和 img 内文件，在副本中移走两份 split_v1.csv，再用 MMRDR_DATA 指向该副本。

```bash
export MMRDR_DATA=/path/to/original-copy/dataset
uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/clean_v1.py
uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/clean_v1.py --apply
manifest="$PWD/benchmarks/mmrdr/v1.sha256"
(cd "$MMRDR_DATA" && sha256sum -c "$manifest")
```

默认仅检查。加 `--apply` 后在 dataset 同级的 `backups/train-cleanup-v1/` 中保留两份原始 CSV 和移出的 104 张图片。脚本会拒绝覆盖已有备份或对已清理数据重复执行。

已在 RTX 4090 上用 512×512、batch 16 完成三项分级小样本验证，训练各 32 张，验证和测试每类各 2 张。独立 RETFound 在 224×224 下完成 IDRiD 20/10/10 张的单卡验证。这些小样本结果仅验证流程。全量 RETFound 复现单独记录，暂未覆盖视觉语言模型。

如需开始 OCT 100 轮全量微调，单独执行以下命令。显存不足时可加 `--batch-size 8`，入口通过梯度累积保持有效 batch 为 16。

```bash
CUDA_VISIBLE_DEVICES=2 uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/run.py OCT --full
```

### 断开终端后继续复现论文表 3

2026-12-14 启动的会话为 `mmrdr-v1`，训练入口提交为 `77a7a0b`，评估子模块为 `5d223f4`。5 项任务各用一张 RTX 4090，分别对应 GPU 2 至 6 上的 OCT 分级、CFP 分级、UWF 分级、CFP 病灶、UWF 病灶。使用现有 uv 锁定环境、512×512 输入、batch 16、单种子 0、100 轮，按验证集宏 F1 选择最佳检查点。可直接读取结果文件，无需连接 tmux。

```bash
cat outputs/mmrdr/mmrdr-v1/REPORT.md
tmux list-windows -t mmrdr-v1
tail -n 3 outputs/mmrdr/mmrdr-v1/*/run.log
```

`report` 窗口每分钟更新一次 `REPORT.md` 和 `comparison.csv`，收到 5 个任务的退出状态后结束。训练子进程的 `run.log` 包含逐批次进度。上游验证输出也使用 Test Metrics 字样，报告只在成功完成 100 轮后读取独立的 `metrics_test.csv`。每个任务目录下有参数、三份划分 CSV 和按验证集保存的 `{grade,lesion}/task/checkpoint-best-f1.pth`。失败时查看根目录对应的 `.exit` 和 `.console.log`。关闭 SSH 不影响已分离的 tmux 会话。主机重启、会话终止或系统清理进程时不会自动重启。

依据 [MMRDR 论文表 3](https://www.nature.com/articles/s41597-026-07005-9/tables/3) 的 RETFound 行比较准确率与 F1。分级准确率为正确图像占比，病灶准确率为 7 个标签准确率的均值。差值以百分点报告。当前配置未复现其他模型。除了 v1 的清理和本地验证划分，另有一处差异。已核对 [Figshare v2](https://doi.org/10.6084/m9.figshare.29423747.v2) 本地压缩包中的 OCT.csv 与实验输入字节一致，等级 0、1、2 数量为 1006、220、1712，[论文表 2](https://www.nature.com/articles/s41597-026-07005-9/tables/2) 为 1017、280、1641。保留发布文件标签。

仅在另起一次实验时执行 `bash benchmarks/mmrdr/launch_paper.sh 新的英文会话名`。启动器会检查 GPU 2 至 6、清理版 CSV 和输出目录。需要重新生成报告时可单次运行 `benchmarks/mmrdr/.venv/bin/python benchmarks/mmrdr/paper_report.py outputs/mmrdr/mmrdr-v1`。

## 新增 benchmark 时如何维护

### 已有模型，新增分类数据集

1. 将原始图像和标注保留在数据盘，记录来源、版本、授权范围、患者分组、标签定义和划分规则。锁定测试集，检查重复、类别覆盖和标注异常。
2. 在 `data/<名称>/<版本>/` 建立 `train/`、`val/`、`test/` 三个目录，各自包含相同的类别子目录。可使用软链接。类别按名称排序，建议用 `00_normal` 等数字前缀固定顺序。
3. 对单标签 ImageFolder 任务，复用独立入口。先把 `--data` 指向每类都有样本的小型划分。指定 `--data` 会运行该目录全部样本。OCT 换成 `--modality OCT`。

```bash
CUDA_VISIBLE_DEVICES=2 uv run --project benchmarks/retfound --frozen python benchmarks/retfound/run.py \
  --data data/my_dataset/v1_smoke --modality CFP --epochs 1 --batch-size 2
```

4. CSV、多标签或分割任务另写数据读取和指标逻辑。将准备脚本、类别映射、划分种子、指标定义及命令放进 `benchmarks/<名称>/`。确保仅凭训练和验证信息选模型。核对预测数、类别顺序、指标和检查点重载后再全量运行。

### 新增外部评估仓库或算法

```bash
git submodule add "$UPSTREAM_URL" NewBenchmark
git -C NewBenchmark checkout --detach "$REVIEWED_COMMIT"
uv init --bare --python 3.10 benchmarks/new_benchmark
# 根据上游实际依赖调整 Python 版本及依赖清单
uv add --project benchmarks/new_benchmark -r NewBenchmark/requirements.txt
uv sync --project benchmarks/new_benchmark --locked
```

上例假设上游有 requirements.txt。先检查依赖内容，按环境适配。将本地入口、必要的补丁和运行说明放到 `benchmarks/new_benchmark/`，在本文首表登记版本与用途。运行小样本验证后检查待提交内容。

```bash
git add -- .gitmodules NewBenchmark benchmarks/new_benchmark benchmarks/README.md
git diff --cached --submodule=log --stat
git status --short
```

主仓库保存子模块指针、适配代码、配置、锁文件和校验清单。原始数据、模型、结果分别放在根目录已忽略的 `data/`、`weights/`、`outputs/`。子模块有独立的 Git 忽略规则，导入脚本已在当前 RETFound 的 Git 本地排除文件中登记两个链接。

### 更新或回退上游

先检查主仓库和子模块的工作区状态。记录旧提交，执行 `git -C RETFound fetch origin`，查看目标版本的差异，再用 `git -C RETFound checkout --detach "$REVIEWED_COMMIT"` 试用指定版本。重新验证补丁与训练入口。验证通过后一起记录子模块指针、补丁、锁文件及说明。如有问题，检出原提交并恢复对应版本的适配文件。避免通过批量跟随远端最新分支改变已有实验的版本。
