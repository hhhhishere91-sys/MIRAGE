# MIRAGE · 旋律的扰动与重建

**Melody Inpainting and Reconstruction via Adaptive Generative Exploration**

《音乐与数学》 · 第 3 题 · 第 22 组 · 刘欣宇、王天润

[阅读论文 PDF](paper/MIRAGE.pdf) · [Word 公开版](paper/MIRAGE.docx) · [下载 Windows 离线版](downloads/MIRAGE-Windows.zip?raw=1) · [下载研究附件](downloads/MIRAGE-Research.zip?raw=1) · [校验码](SHA256SUMS.txt)

> 一段旋律只剩三个已知音高，补对更多音符，能否让它更接近原曲？我们在 124 首测试民歌上发现，音高命中率和旋律走向可能给出相反的排序。

论文电子附件均在本页提供。点击 ZIP 可下载，若进入文件页请点 Download raw file。无需登录 GitHub。

## 一分钟试听

下载 Windows 压缩包，完整解压后双击 **MIRAGE.exe**。程序内置九份权重，无需安装 Python。仅试听可直接打开下表里的 WAV。

| 片段 | 试听顺序 | 留意什么 |
|---|---|---|
| 小星星 | [原谱](MIRAGE_v2/release/乐谱与音频/A00.wav) → [缺音](MIRAGE_v2/release/乐谱与音频/A01.wav) → [CNN](MIRAGE_v2/release/乐谱与音频/A02.wav) → [Transformer](MIRAGE_v2/release/乐谱与音频/A03.wav) | 第 5、6 音补成 6、6 或 5、5，短句的起伏有何变化？ |
| 手捧美酒敬先生 | [原谱](MIRAGE_v2/release/乐谱与音频/B00.wav) → [仅留三音](MIRAGE_v2/release/乐谱与音频/B21_gap.wav) → [分轮](MIRAGE_v2/release/乐谱与音频/B21_R3b_best.wav) → [整块](MIRAGE_v2/release/乐谱与音频/B21_R4b_best.wav) | 前八音中，哪个版本保住了连续五个 E？ |

用问号标记缺音，或用“随机遮盖”扰动完整简谱。切换到“仅留节奏”可以生成新旋律。A/B 选择只更新本地候选排序。详见[程序说明](MIRAGE_v2/desktop/README.md)和[30 组试听与乐谱索引](MIRAGE_v2/release/乐谱与音频/00-试听索引.txt)。

## 方法与结果

![从掩码扩散到分块策略与偏好排序](论文插图/Fig1-MIRAGE.png)

从江苏民歌中取得 1,249 段各含 24 个起音的单声部样本。固定时值和休止，逐步遮住音高，用 CNN 或双向 Transformer 预测缺音。下表比较随机缺 21 音时两种八音分块策略。差值为分轮减整块，区间按曲配对重采样。

| 指标 | R3b 分轮 | R4b 整块 | 差值及 95% 区间（百分点） |
|---|---:|---:|---:|
| 音高命中率 | 24.98% | 25.75% | −0.77 [−1.39, −0.12] |
| 走向正确率 | 38.17% | 33.22% | +4.95 [3.91, 5.93] |

分轮更常保住起伏，也更容易打断同音反复。微调前已观察到走向差异，强化学习没有带来一致收益。不同缺口的选择建议见论文表 9。

![音高与走向的经验帕累托前沿](论文插图/Fig8-Pareto.png)

## 复核与源码

- [样本编码与划分](MelodyLab/prepare.py) · [掩码与计分](MIRAGE_v2/protocol.py) · [监督训练](MIRAGE_v2/train_sup.py)
- [PPO](MIRAGE_v2/ppo_train.py) · [DPPO 式分块变体](MIRAGE_v2/dppo_train.py) · [偏好排序](MIRAGE_v2/desktop/ranking.py)
- [训练记录](MIRAGE_v2/RUNS.md) · [评测结果](MIRAGE_v2/results/) · [图 8 数据](论文插图/Fig8-Pareto.csv) · [复核说明](论文复核说明.txt)

在仓库或研究附件根目录使用 Python 3.11 和 NumPy 复核表 6。首次运行数据脚本需联网，从原作者发布页下载江苏卷并校验，再生成 1,249 条样本。试听、运行 Windows 版和查阅统计表无需下载数据集。

```shell
python -m pip install numpy
python MelodyLab/prepare.py
python 工作底稿/study.py
```

桌面端按从左到右的顺序填音，论文用预存顺序做配对比较。复核论文数值请用保存的预测结果。训练版本与实际参数见附录 C。

## 来源与分工

数据来自[《中国民间歌曲集成》江苏卷](https://github.com/m-july/Anthology-of-Chinese-Folk-Songs/releases/tag/v261104)。本仓库提供论文分析所用的短谱例及合成试听，不附原曲集或完整样本库。原始出版物的权利归原权利人所有，第三方材料请遵循原来源的使用条件。

刘欣宇负责算法设计、实验设计、实验工作和论文撰写。王天润负责实验工作、论文撰写和产品测试。
