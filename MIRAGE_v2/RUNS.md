# 新 run_id / P0 修复后的实验

旧 `R1_seed2026`、`R2_seed2026`、`R3_seed2026`、`R4_seed2026` 的检查点、结果和日志保留。它们受 P0 padding 泄漏、history 丢失或熵归一化差异影响，不能与新 run 混表。

| run_id | 目的 | 初始化 | 训练奖励 / 调度 | 种子 | 迭代 | best_val / best_iter | 状态 |
|---|---|---|---|---:|---:|---|---|
| `R1b_seed2026` | 修正后的逐音 PPO | T1 lr5e-3 | full / steps1 | 2026 | 50 | 0.43558 / 50 | 完成 |
| `R2full_seed2026` | 修正后的三音 PPO（C 组） | T1 lr5e-3 | P+C+I / steps3 | 2026 | 50 | 0.43622 / 40 | 完成 |
| `R2A_seed2026` | 奖励消融 A | T1 lr5e-3 | P / steps3 | 2026 | 50 | 0.43625 / 50 | 完成 |
| `R2Pc_seed2026` | 奖励消融 B | T1 lr5e-3 | P+C / steps3 | 2026 | 50 | 0.43568 / 40 | 完成 |
| `R2Cnn_seed2026` | CNN-Diffusion-PPO | C1 2026 | P+C+I / steps3 | 2026 | 50 | 0.48064 / 30 | 完成 |
| `R3b_seed2026` | 修正后的两层 DPPO 适配 | T1 lr5e-3 | full / r3 | 2026 | 50 | 0.43491 / 50 | 完成 |
| `R4b_seed2026` | 修正后的分块 DPPO | T1 lr5e-3 | full / r4 | 2026 | 50 | 0.42331 / 30 | 完成 |
| `R2Cnn_seed2027` | CNN-PPO 补种子 | C1 2027 | P+C+I / steps3 | 2027 | 50 | 0.47738 / 10 | 完成 |
| `R2Cnn_seed2028` | CNN-PPO 补种子 | C1 2028 | P+C+I / steps3 | 2028 | 50 | 0.48596 / 30 | 完成 |
| `R2full_seed2027` | T1 三音 PPO 补种子 | T1 2027 | P+C+I / steps3 | 2027 | 50 | 0.46373 / 50 | 完成 |
| `R2full_seed2028` | T1 三音 PPO 补种子 | T1 2028 | P+C+I / steps3 | 2028 | 50 | 0.44134 / 50 | 完成 |

注意：

- 按绝对验证 R，`R2Cnn` 是本轮最高（0.48064）；但它的 C1 初始化基线本身为 0.47777，测试上相对 C1 没有稳定增益。不能把“绝对验证 R 最高”说成“RL 显著改进了旋律”。
- 按 T1 初始化，`R2full` 0.43622、`R2A` 0.43625，差距极小；P-only 不差。
- `R2b` 与 `R2B` 在 Windows 文件系统上大小写相同，曾发生覆盖，因此 P+C 的产物重命名为 `R2Pc`，完整奖励重新跑为 `R2full`。旧 `R2_seed2026` 仍保留。
- `R2full` 未采用旧 `R2` 的检查点，而是从同一 T1 重新训练。
- 所有新 run 的 history 连续覆盖 0–50；`tests/test_resume.py`、`tests/test_resume_dppo.py` 验证了续训与 RNG。
- 新 DPPO 的 `entropy` 大约 1.62（每 token），旧 R3 每 decision 的熵约 5.2；不是同一量纲。
