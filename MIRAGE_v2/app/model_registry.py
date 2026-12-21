"""Model registry and candidate generation for the local MIRAGE demo."""
from __future__ import annotations

import numpy as np
import torch

import mirage_core as mc
import ppo_train
import dppo_train
from ppo_train import disable_dropout

MODELS = {
    "C1": {"label": "C1 CNN（一次补音）", "path": "checkpoints/C1_seed2026_best.pt",
           "kind": "cnn", "schedule": "one"},
    "T1": {"label": "T1 Transformer（三音逐步）", "path": "checkpoints/T1_seed2026_lr5e-3_best.pt",
           "kind": "transformer", "schedule": "steps3"},
    "R1b": {"label": "R1b 逐音 PPO", "path": "checkpoints/R1b_seed2026_best.pt",
            "kind": "policy", "schedule": "steps1"},
    "R2full": {"label": "R2full 三音 PPO（完整奖励）",
               "path": "checkpoints/R2full_seed2026_best.pt",
               "kind": "policy", "schedule": "steps3"},
    "R2A": {"label": "R2A 纯音高奖励", "path": "checkpoints/R2A_seed2026_best.pt",
            "kind": "policy", "schedule": "steps3"},
    "R2Pc": {"label": "R2Pc 音高+轮廓奖励", "path": "checkpoints/R2Pc_seed2026_best.pt",
             "kind": "policy", "schedule": "steps3"},
    "R2Cnn": {"label": "CNN-Diffusion-PPO", "path": "checkpoints/R2Cnn_seed2026_best.pt",
              "kind": "policy", "schedule": "steps3"},
    "R3b": {"label": "R3b 两层 DPPO", "path": "checkpoints/R3b_seed2026_best.pt",
            "kind": "policy", "schedule": "r3"},
    "R4b": {"label": "R4b 分块 DPPO", "path": "checkpoints/R4b_seed2026_best.pt",
            "kind": "policy", "schedule": "r4"},
}


def load(key, device="cpu"):
    spec = MODELS[key]
    path = mc.ROOT / spec["path"]
    if not path.exists():
        raise FileNotFoundError(f"模型文件不存在：{path}")
    if spec["kind"] == "policy":
        return ppo_train.load_policy_checkpoint(path, device,
                                                kind="cnn" if key == "R2Cnn" else "transformer")
    model, _ = mc.model_from_checkpoint(spec["kind"], path, device)
    disable_dropout(model)
    model.eval()
    return model


def _orders(mask, seed, trial):
    positions = np.flatnonzero(mask)
    if trial == 0:
        return positions
    return np.random.default_rng(seed * 1000 + trial).permutation(positions)


def generate_candidates(key, p, d, g, n=8, temperature=1.0, seed=42, device="cpu"):
    """Return unique full pitch sequences; candidate 0 is the greedy default."""
    spec = MODELS[key]
    model = load(key, device)
    p = np.asarray(p, dtype=int)
    d = np.asarray(d, dtype=int)
    g = np.asarray(g, dtype=int)
    mask = p < 0
    if not mask.any():
        raise ValueError("输入中没有 ?（未知音），无法重建或生成。")
    if len(p) != 24:
        raise ValueError(f"新模型固定 24 个起音，当前输入 {len(p)} 个；不会截断或自动补音。")
    out, seen = [], set()
    for trial in range(max(16, n * 4)):
        if len(out) >= n:
            break
        order = _orders(mask, seed, trial)
        greedy = trial == 0
        q = np.where(mask, -1, p)
        if spec["schedule"] == "one":
            u = np.random.default_rng(seed * 1000 + trial + 1).random((1, 24))
            y = mc.one_shot(model, q[None, :], d[None, :], g[None, :], mask[None, :],
                            order[None, :], greedy=greedy, uniforms=u, temperature=temperature)
        elif spec["schedule"] in ("steps1", "steps3"):
            group = 1 if spec["schedule"] == "steps1" else 3
            denoiser = model.denoiser if spec["kind"] == "policy" else model
            u = np.random.default_rng(seed * 1000 + trial + 1).random((1, 24))
            y, _ = mc.stepwise(denoiser, q[None, :], d[None, :], g[None, :], mask[None, :],
                               order[None, :], group=group, greedy=greedy, uniforms=u,
                               temperature=temperature)
        else:
            torch.manual_seed(seed * 1000 + trial)
            y = dppo_train.generate_hierarchical_one(
                model, q, d, g, mask, order, spec["schedule"], device,
                greedy=greedy, temperature=temperature)[None, :]
        row = y[0]
        cand_key = tuple(int(x) for x in row)
        if cand_key not in seen:
            seen.add(cand_key)
            out.append(row)
    return out
