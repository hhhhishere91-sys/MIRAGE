# MIRAGE_v2 修正后实验报告（P0 修复与新增实验）

日期：2026-12-20  
范围：修复 DPPO padding 泄漏、PPO/DPPO history 与 RNG、统一每 token 熵；重训 R1b/R2full/R3b/R4b；补 R2 奖励消融、CNN-Diffusion-PPO、R2full/R2Cnn 三种子、R3/R4 完整七档噪声评测；增加本地 Tkinter 权重与 A/B 偏好程序。

> 本报告替代修复前的 `REPORT.md` 中与 R1/R2/R3/R4 有关的数值。旧 `REPORT.md`、旧 Word/PDF、旧 RL 检查点均保留作历史；它们不再作为修复后的主结果。本文数字来自 `results/`、`logs/` 的本地运行产物。

## 1　P0 修复

1. **DPPO padding 泄漏（已确认并修复）**：`dppo_train.py::block_update` 原先对 8 个位置求 KL/熵后才除 `ntok`；R3 实际最多 3 音、R4 最多 8 音，padding 重复进入正则。现在 `masked_kl_entropy()` 乘 `a_mask`，只对有效 token 求 KL/熵；最终 loss 只对有效 token 熵归一化一次。`tests/test_padding.py` 验证：3 个有效动作在 5/7 个 padding、不同位置下，KL、熵、loss、有效动作梯度一致，padding 梯度为 0。
2. **续训 history（已确认并修复）**：旧代码先写 `last.pt` 再 `history.append(record)`，所以旧 R1/R2 缺第 5 次、旧 R3/R4 缺第 20 次。现在先 append，再保存含当前迭代的 last，最后写 JSON；last 同时保存 Python/NumPy/PyTorch CPU/CUDA RNG。`tests/test_resume.py`、`tests/test_resume_dppo.py` 验证历史连续和 RNG。
3. **每 token 与每 decision**：策略 ratio/clip 仍按 decision 的 joint logprob；参考 KL、熵按有效 token 平均。R1b/R2full 的每 token 熵约 1.60；旧 R2 的每 decision 熵约 4.8，不能与新值混用。R3/R4 的 padding 不再影响 KL/熵。

新 run：`R1b_seed2026`、`R2full_seed2026`、`R2A_seed2026`、`R2Pc_seed2026`、`R2Cnn_seed2026`、`R3b_seed2026`、`R4b_seed2026`，以及 `R2full_seed2027/2028`、`R2Cnn_seed2027/2028`。所有新 run 的 history 为 0–50 连续。旧 R1/R2/R3/R4 保留，不与新结果混表。`R2b`/`R2B` 曾发生 Windows 大小写覆盖，P+C 产物已改名 `R2Pc`，完整奖励改跑 `R2full`。

## 2　修正后的 RL 主结果

验证集选择用十个随机遮盖档位的贪心 full R；测试 k=12/21、10 次随机缺口，按曲配对 bootstrap 5000 次。

| 策略 | 验证 R（最佳） | 最佳迭代 | k=12 hit | k=12 走向 | k=21 hit | k=21 走向 |
|---|---:|---:|---:|---:|---:|---:|
| T1 逐音基线 | 0.42982 | — | 34.66% | 49.96% | 24.69% | 38.93% |
| R1b 逐音 PPO | 0.43558 | 50 | 35.19% | 49.93% | 24.92% | 39.30% |
| T1 三音基线 | 0.43292 | — | 35.04% | 50.05% | 24.88% | 38.44% |
| R2full 三音 PPO | 0.43622 | 40 | 35.22% | 50.15% | 24.86% | 38.43% |
| R2A 纯音高 | 0.43625 | 50 | 35.30% | 50.08% | 24.88% | 38.45% |
| R2Pc 音高+轮廓 | 0.43568 | 40 | 35.17% | 50.18% | 24.87% | 38.36% |
| C1 三音基线 | 0.47777 | — | 39.22% | 54.11% | 23.58% | 42.11% |
| R2Cnn CNN-PPO | 0.48064 | 30 | 39.31% | 54.15% | 23.59% | 41.73% |

配对区间（A−B，百分点，95% CI）：

- R1b−T1 逐音：k=12 hit +0.52 [0.13,0.93]、走向 −0.03 [−0.42,0.36]；k=21 hit +0.23 [−0.18,0.65]、走向 +0.37 [−0.11,0.83]。
- R2full−T1 三音：k=12 hit +0.18 [−0.11,0.43]、走向 +0.10 [−0.14,0.33]；k=21 hit −0.02 [−0.24,0.21]、走向 −0.02 [−0.25,0.22]。
- R2Cnn−C1 三音：k=12 hit +0.09 [−0.18,0.36]、走向 +0.05 [−0.24,0.33]；k=21 hit +0.01 [−0.20,0.22]、走向 −0.37 [−0.61,−0.13]。

**结论：** R1b 在 k=12 有小而显著的 hit 提升，但走向没有；R2full 在 k=12/21 都没有稳定提升；CNN-PPO 的验证 R 更高，但测试上没有一致收益，k=21 的走向反而略低。RL 的价值主要是验证目标与“可训练性”验证，不是已经获得了大的旋律质量提升。

## 3　奖励消融 A/B/C

三组都从同一 T1、同一 50 迭代、128 轨迹预算、相同 full-R 验证规则出发；训练奖励分别为 P、归一化 P+C、P+C+I。

- 验证最佳：R2A（P）0.43625、R2Pc（P+C）0.43568、R2full（P+C+I）0.43622。三者差异极小，P-only 略高。
- 测试（k=12/21）也几乎重合，配对区间全部跨 0：R2A−R2full 的 k=12 hit +0.09 [−0.11,0.29]、走向 −0.07 [−0.24,0.10]；k=21 hit +0.02 [−0.18,0.22]、走向 +0.02 [−0.22,0.26]。R2Pc−R2full 同样全部跨 0。
- 因此在本数据/预算下，C 与 I 的加入没有带来可证明的收益；P-only 并不差。这个结论限制了“更复杂音乐结构奖励一定更好”的叙事。

## 4　CNN-Diffusion-PPO

R2Cnn 从 C1 CNN 出发，使用同一三音 PPO 目标；C1 的验证 R 本身是 0.47777，R2Cnn 为 0.48064（+0.00286）。三种子验证：C1 基线均值 0.47854，R2Cnn 均值 0.48132，平均增益 +0.00279。三种子测试均值：

| 方案 | k=12 hit | k=12 走向 | k=21 hit | k=21 走向 |
|---|---:|---:|---:|---:|
| C1 基线（3 seeds） | 39.14±0.07 | 54.12±0.01 | 23.39±0.14 | 41.80±0.46 |
| R2Cnn（3 seeds） | 39.09±0.16 | 54.08±0.05 | 23.48±0.15 | 41.77±0.31 |

测试均值变化在 0.04 个百分点以内，没有稳定收益。**“CNN 短序列更好”这个前提在这批 24 音测试上成立，但 PPO 并没有把 CNN 的基线和验证优势转成测试提升。** 这是本版最重要的反面结果。

R2full 三种子验证均值 0.44710±0.01195（种子 2026/2027/2028 的绝对差异很大），测试 k=12 hit 36.13±0.85、走向 50.39±0.19；R2full 相对同种子 T1 基线的平均验证增益仅 +0.00158。R2Cnn 的验证增益 +0.00279。两个配置的验证提升都很小；不能只挑最好种子。

## 5　R3b/R4b 完整 DPPO 评测

R3b 最佳=最后=第 50 轮，验证 R 0.43491（初始 0.43304）；R4b 最佳第 30 轮，验证 R 0.42331（初始 0.42303）。R4 旧 run 的 best_iter=0 仍保留并明确标注；新 R4b 的 best 是 30，但增益也只有 +0.00027。

测试（k=12/21 随机，10 次）：

| 检查点 | k=12 hit | k=12 走向 | k=21 hit | k=21 走向 |
|---|---:|---:|---:|---:|
| R3b init | 34.83% | 49.42% | 24.86% | 38.26% |
| R3b best/last | 35.03% | 49.68% | 24.98% | 38.17% |
| R4b init | 35.01% | 48.79% | 25.68% | 33.18% |
| R4b best | 35.10% | 48.86% | 25.75% | 33.22% |
| R4b last | 35.15% | 48.92% | 25.77% | 33.26% |

- R3b best−init：k=12 hit +0.21 [−0.05,0.46]、走向 +0.26 [−0.02,0.55]；k=21 hit +0.12 [−0.10,0.34]、走向 −0.09 [−0.35,0.16]。都不显著。
- R4b best−init：k=12 hit +0.09 [−0.08,0.27]、走向 +0.07 [−0.11,0.24]；k=21 hit +0.07 [−0.07,0.22]、走向 +0.04 [−0.17,0.26]。都不显著。
- R3b best−R4b best：k=12 走向 +0.83 [0.36,1.29]、hit −0.07 [−0.47,0.34]；k=21 hit −0.77 [−1.39,−0.12]、走向 +4.95 [3.91,5.93]。R3 的走向/连续性更好，R4 的缺音命中率略高；两者都没有稳定的测试收益。
- 完整 7 档（best 检查点，10 次/档，hit / 走向）：

| k | 3 | 6 | 9 | 12 | 15 | 18 | 21 |
|---|---:|---:|---:|---:|---:|---:|---:|
| R3b best | 41.42 / 57.30 | 40.09 / 55.33 | 38.06 / 52.85 | 35.03 / 49.68 | 32.33 / 46.31 | 28.93 / 42.53 | 24.98 / 38.17 |
| R4b best | 41.75 / 57.52 | 40.44 / 55.53 | 37.75 / 52.56 | 35.10 / 48.86 | 32.62 / 44.84 | 29.53 / 39.57 | 25.75 / 33.22 |

连续 3 档（block）也已完成。R3b 在 block 上仍优于 R4b 的走向，但 R4b 的 hit 更高。完整结果在 `eval_dppo_full_summary.csv`。

## 6　本地程序与偏好

- `app/mirage_app.py`：Tkinter 本地程序；模型下拉可选 C1、T1、R1b、R2full、R2A、R2Pc、R2Cnn、R3b、R4b。
- 支持自定义简谱、显式 24 音长度限制、原谱/输入/当前/基础候选四行、BPM 45–200、试听、WAV/MIDI 导出。短于 24 音会报错，不静默截断；旧 `MelodyLab` 仍可处理《小星星》等短句。
- 本地 A/B：同一输入 8 候选、随机左右、A/B/无偏好/跳过/撤销/重置、个性化开关；特征按训练集均值/标准差标准化，L2 Bradley-Terry 权重保存到 `app/preference_weights.json`，记录在 `app/preference_log.jsonl`，不收集姓名。
- `app/models.json` 记录 9 个模型的真实 SHA-256、参数量、调度和归一化。
- 测试：`app/mirage_app.py --selftest`、`tests/test_app_preference.py` 通过；`.bat` 可双击启动。
- **没有重新构建新的 Windows EXE**：本环境没有 PyInstaller；旧 `MelodyLab.exe` 不含 MIRAGE 权重，不能当作新模型。程序目前是本地 Python 源码 + `.bat`，这是明确的交付阻塞/缺口。偏好功能是本地 A/B/权重保存，不是更新生成网络的 RLHF；没有真人实验。

## 7　图表与数据

- 图：`figures/training_val_loss.svg`、`figures/rl_validation_t1.svg`、`figures/rl_validation_cnn.svg`、`figures/noise_hit_pct.svg`、`figures/noise_contour_pct.svg`。
- 表：`results/reward_ablation.csv`、`results/model_cost.csv`、`results/seed_summary.csv`。
- 逐 trial/逐曲：`results/eval_base_full_*`、`eval_rl_full_*`、`eval_dppo_full_*`；主端点配对：`results/eval_new_paired.json`。
- 完整七档/连续缺口、每档 10 次的摘要：`eval_base_full_summary.csv`、`eval_rl_full_summary.csv`、`eval_dppo_full_summary.csv`、`eval_noise_full_summary.csv`。

## 8　限制

1. 没有长序列；新模型固定 24 个起音。没有做独立外层 actor 的完整 DPPO；R3 是外层价值/优势加权的内层 PPO 适配。
2. 没有新的 Windows EXE；旧 EXE 不包含新权重。
3. 没有真人偏好/听感实验；本地 A/B 是工具，合成工程测试不能当成听众数据。
4. R1/R2/R3/R4 的旧 run 受 P0 影响，保留但不作为修复后结论；`R2b`/`R2B` 大小写冲突已改名并重跑。
5. R2Cnn/R2full 的额外种子只测了 k=12/21 主端点，没有跑完整七档；主方法有完整七档和逐曲大表。R3/R4 只有一个训练种子。
6. C1 与 C0 的输入尺度不同；C1/C0 对比不能全归因于网络。T1 的 AdamW 学习率在验证集上从 0.0005 调到 0.005。
7. R3b 的 best 与 last 相同（第 50 轮）；R4b 的 last 在测试上略高于 best，但报告按验证集选择 best，没有用测试挑选检查点。

## 9　可继续运行

```powershell
$py = 'python'
Set-Location 'MIRAGE_v2'
& $py -X utf8 tests\test_padding.py
& $py -X utf8 tests\test_resume.py
& $py -X utf8 tests\test_resume_dppo.py
& $py -X utf8 desktop\studio.py --selftest status.txt
& $py -X utf8 ppo_train.py --method r2 --init checkpoints\T1_seed2027_lr5e-3_best.pt --tag R2full_seed2027 --iterations 50 --batch 128 --seed 2027 --device cuda --reward_mode full
& $py -X utf8 eval_new.py --scope full --models 'R3b_best,R4b_best' --tag rerun_dppo
```

公开包使用 desktop 版。首次复核请先按仓库首页说明生成样本。
