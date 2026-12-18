# 医学影像研究工作区

**本地实验入口**　[实验日志](实验管理/实验日志.md) · [视网膜血管分割](实验管理/结果汇总/视网膜血管分割.md) · [DR 分级与病灶识别](实验管理/结果汇总/DR分级与病灶识别.md) · [MMRDR 论文与复现实测对比](实验管理/结果汇总/DR分级与病灶识别.md#mmrdr-论文与复现实测对比) · [Excel 总表](outputs/mmrdr/汇总/实验总表.xlsx)

本仓库用 Git 子模块锁定各项目的版本。主分支 `main` 管理工作区说明、VS Code 配置、子模块指针和本地评估入口。

- **本地实验管理**　所有项目共用 `实验管理/`。打开其中的 `实验日志.md` 看每日项目摘要和关键结果，按日期进入记录查单次运行与复盘，使用说明见 `实验管理/README.md`。Git 忽略整个目录，换机时需单独恢复。
- [血管分割 SOTA 项目索引](血管分割sota/README.md) 列出 Ultra 论文对比方法、公开原版与私有研究版，并提供仅获取公开子模块的命令。
- [Benchmark 运行与维护指南](benchmarks/README.md) 介绍 MMRDR 与 RETFound 的本地评估。

| 目录 | 用途 | 日常开发分支 | 原始来源 |
| --- | --- | --- | --- |
| [血管分割sota/DSCNet](https://github.com/Moxget/DSCNet) | 2D 血管分割、滑窗推理和回归测试 | `research` | [YaoleiQi/DSCNet](https://github.com/YaoleiQi/DSCNet) · `main` |
| [血管分割sota/Ultra](https://github.com/Moxget/Ultra) | 视网膜动静脉分割、LES-AV 预处理和小规模验证 | `research` | [iMED-Lab/Ultra](https://github.com/iMED-Lab/Ultra) · `master` |
| [MMRDR_Evaluation](https://github.com/Vladimirovich2019/MMRDR_Evaluation) | 多模态眼底评估代码 | 只读引用 | 原作者的公开仓库 |
| [RETFound](https://github.com/rmaphoh/RETFound) | 视网膜基础模型及独立分类基线 | 只读引用 | 原作者的公开仓库 |

表中的 DSCNet 和 Ultra 是保留上游提交历史的私有独立仓库。保留原作者的 LICENSE 和引用信息。小规模验证仅检查流程能否运行，尚不能用来报告论文复现指标。

## 日常提交

以下命令都在主仓库根目录执行。以修改 Ultra 为例，先检查实际改动，按需替换文件名和提交说明。每一步成功后再继续。

```bash
git status
git -C 血管分割sota/Ultra status -sb
git -C 血管分割sota/Ultra diff
```

在 `research` 分支上提交代码。若看到 `HEAD (no branch)`，先看下方的分支说明。

```bash
git -C 血管分割sota/Ultra add -- scripts/smoke_test.py
git -C 血管分割sota/Ultra diff --cached
git -C 血管分割sota/Ultra commit -m "调整 Ultra 小规模验证脚本"
git -C 血管分割sota/Ultra push -u origin research
```

子仓库推送成功后，在主仓库记录新版本。

```bash
git add -- 血管分割sota/Ultra
git diff --cached --submodule=log
git commit -m "更新 Ultra 实验版本"
git push --recurse-submodules=check origin main
```

- 改 DSCNet 时将目录换成 `血管分割sota/DSCNet`，例如 `git -C 血管分割sota/DSCNet add -- scripts/debug_2d.py`。
- 同时改两个项目时，分别提交和推送后，主仓库可一次执行 `git add -- 血管分割sota/DSCNet 血管分割sota/Ultra`。
- 只改主仓库说明时，在根目录提交 `README.md` 并推送即可。
- 主仓库显示 `modified content` 或 `untracked content` 时，进子仓库检查文件。显示 `new commits` 时，说明子仓库版本和主仓库记录的版本不同。

## 换电脑与同步

完整工作区需要主仓库和两个私有子仓库的读取权限。先配置 Git 的 GitHub 登录，例如用 GitHub CLI 执行 `gh auth login` 并选择 HTTPS，按提示允许 Git 使用凭据。然后在一个没有同名目录的位置执行以下命令。

```bash
git clone --recurse-submodules https://github.com/Moxget/medical-imaging-lab.git src
cd src
git submodule status
```

已有工作区先用 `git status` 和 `git submodule foreach 'git status -sb'` 检查。先保存本地工作，包括尚未记录到主仓库的子模块提交。确认工作区干净、主仓库在 main 分支后再同步。

```bash
git pull --ff-only origin main
git submodule update --init --recursive
git submodule status
```

子模块默认检出主仓库指定的提交，可能显示 detached HEAD。只运行或复现实验时保持原样即可。要继续改 Ultra，先切回开发分支并快进到远端最新版本。

```bash
git -C 血管分割sota/Ultra fetch origin
git -C 血管分割sota/Ultra switch research
git -C 血管分割sota/Ultra pull --ff-only origin research
```

如果已经在 detached HEAD 下提交过代码，先用 `git -C 血管分割sota/Ultra switch -c rescue-ultra` 给当前提交建分支，保存后再合并到 research。遇到分支分叉时先检查历史，避免强推。

## 环境与数据

DSCNet 和 Ultra 分别维护 `pyproject.toml`、`uv.lock` 和独立的 Python 环境。安装 uv 后可以从根目录执行以下命令。

```bash
(cd 血管分割sota/DSCNet && uv sync --locked && uv run --no-sync python -m unittest discover -s tests -v)
(cd 血管分割sota/Ultra && uv sync --locked && uv pip check --python .venv/bin/python)
```

- VS Code 可直接打开根目录，也可以分别打开 `DSCNet.code-workspace` 和 `Ultra.code-workspace`。调试配置按 macOS/Linux 的虚拟环境路径编写。
- DSCNet 的小规模验证默认使用 `血管分割sota/Ultra/data/LES-AV`。Ultra 需另备数据并完成预处理。下载代码后不会自动恢复这些本地数据、运行结果和训练权重。
- 数据、检查点、缓存、环境变量、SFTP 配置留在本机。每个仓库独立应用自己的忽略规则。用 `git -C 血管分割sota/Ultra check-ignore -v data/example.png` 检查具体路径。
- DSCNet 上游已经跟踪部分 DRIVE 图像和 TensorBoard 文件。不要用本地数据覆盖这些文件。提交前检查 `git diff --cached --stat`，避免提交实验样本、凭据与绝对路径。

## 查看上游更新

建议将两个修改版的原作者仓库命名为 `upstream`，并禁用向上游推送。新克隆不会继承该本地配置。仅当 `git -C 血管分割sota/Ultra remote -v` 中还没有 upstream 时，执行以下命令。

```bash
git -C 血管分割sota/Ultra remote add upstream https://github.com/iMED-Lab/Ultra.git
git -C 血管分割sota/Ultra remote set-url --push upstream DISABLED
git -C 血管分割sota/DSCNet remote add upstream https://github.com/YaoleiQi/DSCNet.git
git -C 血管分割sota/DSCNet remote set-url --push upstream DISABLED
```

分别确认各仓库尚未添加同名远端。用下列命令查看变更，按实验需要决定何时合并。

```bash
git -C 血管分割sota/Ultra fetch upstream
git -C 血管分割sota/Ultra log --oneline research..upstream/master
git -C 血管分割sota/DSCNet fetch upstream
git -C 血管分割sota/DSCNet log --oneline research..upstream/main
```

需要改 MMRDR_Evaluation 时，先确认代码使用条件并准备自己的远端，再更新主仓库中的子模块地址。需要新增独立项目时，在根目录执行 `git submodule add 仓库地址 目录名`，检查并一起提交 `.gitmodules` 和新目录指针。
