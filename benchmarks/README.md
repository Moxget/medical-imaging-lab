# Benchmark 运行与维护指南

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

每次创建独立的 `outputs/mmrdr/` 或 `outputs/retfound/` 子目录。查看 `run.json`、`run.log`、`metrics_test.csv` 和混淆矩阵。小样本流程重载最佳权重并测试后清理临时检查点。正式训练会保留检查点。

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

默认数据根目录是主仓库旁的 `multi-data/MMRDR/dataset`。可通过 `MMRDR_DATA` 指向包含三个 `MMRDR-*` 目录的绝对路径。保留官方 `ts` 测试集，按 grade 分层，从 `tr` 取 1/8 做验证，随机种子为 0。这是本地划分，作者未提供逐图验证名单。

```bash
uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/audit.py
```

2026-12-14 检查了 24,460 张图像，标注文件与图像路径一一对应。重复数按同一模态内字节相同的 SHA-256 分组统计。详情位于 `outputs/mmrdr/audit.json`。

| 模态 | 训练 | 验证 | 测试 | 跨原始 tr/ts 重复组 | 跨本地训练/验证重复组 |
| --- | ---: | ---: | ---: | ---: | ---: |
| OCT | 2079 | 297 | 562 | 0 | 0 |
| CFP | 7781 | 1112 | 2225 | 34 | 8 |
| UWF | 6831 | 976 | 2597 | 2 | 3 |

当前入口保留原始样本。CFP、UWF 正式报告须披露重复风险。若要做去重实验，另存划分版本，优先保留测试集，将与测试集重复的图像从开发集剔除，其余同组图像分到同一侧。缺少患者 ID，文件哈希无法验证患者独立性。UWF 的 `img/tr000215.jpg` 第三个 lesion 标记为 2，超出二值范围。分级只读 grade，病灶任务需先核实该项。

已在 RTX 4090 上用 512×512、batch 16 完成三项分级小样本验证，训练各 32 张，验证和测试每类各 2 张。独立 RETFound 在 224×224 下完成 IDRiD 20/10/10 张的单卡验证。这些结果仅验证流程。未运行全量训练、病灶识别或视觉语言模型。

如需开始 OCT 100 轮全量微调，单独执行以下命令。显存不足时可加 `--batch-size 8`，入口通过梯度累积保持有效 batch 为 16。

```bash
CUDA_VISIBLE_DEVICES=2 uv run --project benchmarks/mmrdr --frozen python benchmarks/mmrdr/run.py OCT --full
```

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
