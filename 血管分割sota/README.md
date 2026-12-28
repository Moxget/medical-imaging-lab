# 血管分割 SOTA

**实验入口**　计划、记录及复盘统一放在主仓库的本地目录 `实验管理/`，详见 `实验管理/SOP.md`。本目录维护方法与源码索引，实验产物放在主仓库的 `outputs/血管分割sota/YYYYMMDD/YYYYMMDD-N/`。

本目录按 [Ultra 论文第 6–7 页、表 II](https://research.edgehill.ac.uk/ws/files/105405686/TIP26_multi.pdf#page=7) 收录 Ultra 和 13 个对比方法中的 12 个公开项目。每个仓库都由主仓库直接管理，通过 Git 子模块锁定提交。这里记录的是可获取的上游代码，论文中用于动静脉分割的具体改动和训练版本仍需另行核对。

## 公开源码

| 任务 | 本地路径 | 作者仓库 | 代码说明 |
| --- | --- | --- | --- |
| 动静脉分割 | [公开原版/Ultra](公开原版/Ultra) | [iMED-Lab/Ultra](https://github.com/iMED-Lab/Ultra) | 论文提出的方法，模型见 `ultra/core/models/ultra_network.py` |
| 血管分割 | [公开原版/DSCNet](公开原版/DSCNet) | [YaoleiQi/DSCNet](https://github.com/YaoleiQi/DSCNet) | 动态蛇形卷积，眼底任务可查看 `DSCNet_2D_opensource/` |
| 血管分割 | [CS2-Net](CS2-Net) | [iMED-Lab/CS-Net](https://github.com/iMED-Lab/CS-Net) | 共用仓库，二维入口见 `train.py`，三维扩展见 `cs2net.md` |
| 血管分割 | [FR-UNet](FR-UNet) | [lseventeen/FR-UNet](https://github.com/lseventeen/FR-UNet) | 全分辨率网络，见 `models/fr_unet.py` |
| 血管分割 | [MDAE-Net](MDAE-Net) | [gegao310/VesselSeg-Pytorch-master](https://github.com/gegao310/VesselSeg-Pytorch-master) | [原论文](https://pubmed.ncbi.nlm.nih.gov/38503093/) 指向该仓库，模块对应关系见 `models/EDAE_Net.py` |
| 动静脉分割 | [LWNet](LWNet) | [agaldran/lwnet](https://github.com/agaldran/lwnet) | 动静脉任务见 README 第 8–10 节 |
| 动静脉分割 | [Learning-AV](Learning-AV) | [rmaphoh/Learning-AVSegmentation](https://github.com/rmaphoh/Learning-AVSegmentation) | 血管段内分类一致性 |
| 动静脉分割 | [MIAV](MIAV) | [TwistedW/MIAV](https://github.com/TwistedW/MIAV) | 多尺度交互与动静脉判别，锁定下述历史版本 |
| 动静脉分割 | [RRWNet](RRWNet) | [j-morano/rrwnet](https://github.com/j-morano/rrwnet) | 递归细化动静脉预测 |
| 通用分割 | [nnUNet](nnUNet) | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) | 自配置医学图像分割 |
| 通用分割 | [DconnNet](DconnNet) | [Zyun-Y/DconnNet](https://github.com/Zyun-Y/DconnNet) | 方向连通性建模 |
| 通用分割 | [ConDSeg](ConDSeg) | [Mengqi-Lei/ConDSeg](https://github.com/Mengqi-Lei/ConDSeg) | 对比驱动的特征增强 |
| 通用分割 | [nnWNet](nnWNet) | [Yanfeng-Zhou/nnWNet](https://github.com/Yanfeng-Zhou/nnWNet) | 提供 nnU-Net 训练器，二维入口见 `nnUNetTrainer_WNet2D.py` |

MIAV 固定在 [00a220d3e](https://github.com/TwistedW/MIAV/tree/00a220d3e6828b23b72739d1cb34186b4640028e)。作者随后删除了 `network/`、`module/`、`utils/` 和 `backbone/`。更新前请确认 `network/PCNet_ISE.py`、`network/Discriminator.py` 和 `utils/solver.py` 仍在。

**未收录 UWF-CKDS**。[原论文的数据可用性声明](https://www.nature.com/articles/s41746-024-01271-w#data-availability) 说明作者当时无法公开代码。其分割模块采用 UNet++ 和 EfficientNet-B5，目前未核实到对应的官方仓库。

## 私有研究版

[DSCNet](DSCNet) 和 [Ultra](Ultra) 对应 Moxget 的私有仓库，保留 `research` 分支和各自的实验提交。根目录的 VS Code 任务和工作区使用这两个版本。没有私有库权限时，可直接阅读上表的公开原版。研究版的环境和调试脚本见[主仓库说明](../README.md)。

## 获取与核对版本

在主仓库根目录执行。以下命令只初始化本目录的公开项目，跳过两个私有研究版。

```bash
git submodule update --init --depth 1 -- 血管分割sota \
  ':(exclude)血管分割sota/DSCNet' ':(exclude)血管分割sota/Ultra'
```

已有私有仓库权限时，可以获取整个目录并检查各项目版本。

```bash
git submodule update --init -- 血管分割sota
git submodule status -- 血管分割sota
```

状态行以空格开头表示提交与主仓库一致，`-` 表示尚未初始化，`+` 表示本地检出的提交与主仓库记录不同。更新单个项目后，用 `git diff --submodule=log` 核对版本变化。各项目的环境、数据、权重与使用许可请分别查阅上游说明。
