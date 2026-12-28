# MMRDR 全量复现

在项目根目录查看结果。报告、训练记录和权重均保留在本机，Git 只记录代码、依赖与运行说明。

| 查看内容 | 文件 |
| --- | --- |
| 新增 20 项及原 RETFound 5 项，每分钟更新 | [视觉模型总表](../../outputs/mmrdr/baselines-v1/REPORT.md) · [详细 CSV](../../outputs/mmrdr/baselines-v1/comparison.csv) |
| RETFound 训练与验证记录 | [第一批结果](../../outputs/mmrdr/mmrdr-v1/REPORT.md) |
| 三个大模型下载和零样本推理进度 | [大模型总表](../../outputs/mmrdr/baselines-v1/vlm/REPORT.md) · [下载日志](../../weights/mmrdr/vlm/download.log) |

在 VS Code 中用 Markdown 预览打开报告。也可在终端查看。

```bash
cd /data/lr/medical-imaging-lab
tmux ls
cat outputs/mmrdr/baselines-v1/REPORT.md
cat outputs/mmrdr/baselines-v1/vlm/REPORT.md
tail -f outputs/mmrdr/baselines-v1/resnet/OCT_grade/run.log
```

断开 SSH 或关闭编辑器后 tmux 会话继续运行。服务器重启、用户会话被系统清理或进程异常退出可能中断任务。先检查队列与输出，避免重复启动。

## 运行入口

| 入口 | 任务和输出 |
| --- | --- |
| [launch_paper.sh](launch_paper.sh) | 已有 RETFound 五项，入口调用 [run.py](run.py)。复跑时传入新会话名。 |
| [launch_ft.sh](launch_ft.sh) | 会话 `mmrdr-ft`。GPU 2–6 依次对应 OCT 分级、CFP 分级、UWF 分级、CFP 病灶、UWF 病灶。每张卡先跑 ResNet-50 再跑 ViT，各 100 轮。 |
| [launch_probes.sh](launch_probes.sh) | 会话 `mmrdr-lp`。GPU 1 和 7 分别执行 KeepFIT、FLAIR。按 OCT、CFP、UWF 顺序线性探测，眼底病灶各做 7 次二分类。 |
| [suite_report.py](suite_report.py) | 会话 `mmrdr-report`。只在微调满 100 轮并测试成功，或取得完整的线性探测预测后报告测试指标。 |
| [launch_vlm.sh](launch_vlm.sh) | 会话 `mmrdr-vlm-download` 与 `mmrdr-vlm-queue`。逐文件断点续传，校验后等待空闲 GPU，再运行 [infer.py](vlm/infer.py)。 |

从项目根目录准备环境。各环境由 uv 独立锁定。ViT 的 timm 0.9.16 使用 huggingface-hub 0.36.2。KeepFIT 和 FLAIR 使用本地 MM-Retinal 的 Python 3.8 环境清单。

```bash
for project in benchmarks/mmrdr{,/vit,/lp,/vlm,/vlm/huatuo}; do
    uv sync --project "$project" --locked
done
```

以下为新实验的启动命令。视觉模型使用固定目录 `outputs/mmrdr/baselines-v1`，复跑前先归档旧结果并保留 RETFound 参考划分。已经运行的批次无需再次执行。

```bash
bash benchmarks/mmrdr/launch_ft.sh
bash benchmarks/mmrdr/launch_probes.sh
tmux new-session -d -s mmrdr-report -c "$PWD" 'UV_CACHE_DIR=/data/lr/cache/uv uv run --project benchmarks/mmrdr --frozen --offline python -B benchmarks/mmrdr/suite_report.py --watch >>outputs/mmrdr/baselines-v1/report.log 2>&1'
bash benchmarks/mmrdr/launch_vlm.sh
```

## 输入和判定方法

- [prepare_suite.py](prepare_suite.py) 校验 v1 标注，重建原 7∶1 本地划分，对照 RETFound 测试 CSV。训练侧移出重复的 104 张图，修正一条 UWF 病灶标记，测试数据保持不变。结果对照 [论文表 3](https://www.nature.com/articles/s41597-026-07005-9/tables/3)，本地划分和 OCT 等级分布差异见 RETFound 报告。
- [finetune_job.sh](finetune_job.sh) 直接运行 [RETFound/scripts](../../MMRDR_Evaluation/RETFound/scripts) 下对应的作者脚本。每个任务的 `run.log` 记录源码提交、命令、权重和环境校验结果。最终指标位于 `{resnet,vit}/任务/output_dir/实验名/task/metrics_test.csv`，重载验证宏 F1 最优检查点后生成。
- [probe_job.sh](probe_job.sh) 在独立工作目录执行 [KeepFIT/scripts](../../MMRDR_Evaluation/KeepFIT/scripts) 下的作者脚本，保留原参数。每个成功的子任务将结果重命名为 `grade.npy` 或对应病灶名，存放在 `{keepfit,flair}/模态/`。核对每个样本的标签和顺序后，分级计算整体准确率和宏 F1，病灶取 7 项准确率均值和七个阳性类别的宏 F1。
- [prepare_vlm.py](prepare_vlm.py) 在临时副本中替换作者模板的路径，生成 `vlm/data_lf`。`multi_modal.json` 包含训练和验证部分，5 个独立测试文件合计 10,206 个任务样本。推理只读取测试文件中的图片和问题作为模型输入。
- [下载器](vlm/download.py) 固定三个官方 Hugging Face 仓库提交，校验 LFS 文件的 SHA-256 和普通 Git 文件的对象哈希。分片以 `.partial` 暂存。`VERIFIED` 表示整套权重可用。网络中断重试期间以大模型报告中的已下载字节为准。单个模型目录中存在 `DOWNLOAD_PAUSED` 时，启动下载会跳过该模型。要恢复时将对应标记改名，再执行 `bash benchmarks/mmrdr/launch_vlm.sh`。
- [调度程序](vlm/schedule_vlm.py) 按 GPU 空闲情况串行运行三个模型。38B 和 34B 各需 4 卡，78B 需 8 卡。使用 BF16 单样本分层推理。InternVL3 使用 Transformers 原生处理器、贪心生成和 512 个新 token 上限。HuatuoGPT-Vision 复用本机 `/data/lr/inspiration/M3CoTBench/inference/models/medical_models/HuatuoGPT-Vision` 的代码，在临时副本中使用 SDPA 和主检查点的视觉权重，保留其生成设置。这里的多卡推理和原 WebUI、逐卡复制方式存在实现差异。未安排 InternVL3-38B 的 LoRA 微调。
- 大模型输出位于 `vlm/模型名/` 下的 JSONL、`run.log` 和 `scores.json`。使用作者的 [compute_from_jsonl.py](../../MMRDR_Evaluation/compute_from_jsonl.py)，病灶准确率要求全部标签完全匹配。若分级输出无法匹配类别则标明待核查。推理异常后先排查日志，归档失败的 `exit.code` 后可从已写入的完整样本继续。

### 病灶整图准确率

`acc_exact` 为 CFP、UWF 测试图像中七项病灶有无均预测正确的比例。漏报或误报任意一项均计整图错误，全阴性图也计入分母。保留原七项平均 ACC 和宏 F1，选模规则不变。

- [多标签微调](../../MMRDR_Evaluation/RETFound/engine_finetune.py#L204) 沿用 sigmoid 概率大于 0.5 的判定，验证和测试均计算，测试写入新运行的 `metrics_test.csv`。
- [独立二分类](suite_report.py#L31) 按测试集行序核对并合并七份预测，沿用最大概率类别。[RETFound 报告](paper_report.py) 和 [视觉模型总表](suite_report.py) 均在末列列出整图准确率。分级任务及缺少该字段的历史微调 CSV 留空，无法从逐标签汇总推算。历史补测见[跨日汇总](../../outputs/mmrdr/汇总/README.md)。

## 本机视觉权重

相对目录为 `weights/mmrdr/`。加载前核对以下 SHA-256。Bio_ClinicalBERT 来自 `/data/lr/inspiration/MM-Retinal/pretrain/Bio_ClinicalBERT`，校验记录为 `Bio_ClinicalBERT/SHA256SUMS`。

| 权重 | 位置 | SHA-256 |
| --- | --- | --- |
| [ResNet-50 V1](https://download.pytorch.org/models/resnet50-0676ba61.pth) | `hub/checkpoints/resnet50-0676ba61.pth` | `0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a` |
| [ViT-L/16](https://huggingface.co/timm/vit_large_patch16_224.augreg_in21k_ft_in1k/tree/0930ab3308b84cb2ae091a4a80703c459412a4c7) | `hf/hub/` 中对应快照的 `model.safetensors` | `109390825a5bada2864f1b74445a63d29c51ef079c349644bc98996c452f6cf1` |
| [KeepFIT](https://drive.google.com/file/d/1o4EDSifmcN7cKDP5w5qvS_wWiyfEZ6UN/view) | `KeepFIT (50%flair+MM).pth` | `12e7fd11f9572f63332c8a3c6e00786d670df02258ee9d5c50a8a311bb70345c` |
| [FLAIR](https://drive.google.com/file/d/1l24_2IzwQdnaa034I0zcyDLs_zMujsbR/view) | 解压得到的 `flair_resnet.pth` | `348db9295ee16c74a5831a41d91eecf18e42c4abebb818b0e5f982fd62feb579` |
