"""Synthetic preference-learning check on validation candidate pools.

The six features and Bradley-Terry reward are an exploratory addition, not part
of the main CNN/Transformer/PPO budget.  Preferences are generated from three
preset feature profiles and are explicitly synthetic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import protocol as pr
import mirage_core as mc
import ppo_train

FEATURES = ("step", "leap", "repeat", "range", "variety", "rough")
PROFILES = {
    "smooth": np.array([1.6, -1.2, 0.5, -0.5, -0.4, -1.0]),
    "lively": np.array([-0.5, 1.6, -1.0, 0.7, 0.8, 0.9]),
    "balanced": np.array([0.8, 0.0, 0.1, 0.1, 0.2, -0.2]),
}


def features(seq):
    x = np.asarray(seq, dtype=float)
    d = np.abs(np.diff(x))
    return np.array([np.mean(d <= 2), np.mean(d >= 5), np.mean(d == 0),
                     (x.max() - x.min()) / 12.0, len(set(x.astype(int))) / 12.0,
                     np.mean(np.abs(np.diff(d))) / 12.0], dtype=float)


def fit_weights(diffs, labels, l2=0.2):
    X = np.asarray(diffs, dtype=float)
    y = np.asarray(labels, dtype=float)
    w = np.zeros(X.shape[1])
    eye = np.eye(X.shape[1])
    for _ in range(80):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        grad = X.T @ (y - p) - l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * eye
        step = np.linalg.solve(H + 1e-8 * eye, grad)
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def choose_pairs(n, rng, count):
    pool = [(i, j) for i in range(n) for j in range(i + 1, n)]
    chosen = rng.choice(len(pool), size=min(count, len(pool)), replace=False)
    return [pool[int(i)] for i in chosen]


def main(device_pref="cuda"):
    device = mc.resolve_device(device_pref)
    model, _ = mc.model_from_checkpoint("transformer", mc.CKPT_DIR / "T1_seed2026_lr5e-3_best.pt", device)
    model.eval()
    meta, p, d, g = mc.split_rows("val")
    mask, _ = pr.plan("val", 0, 12)
    pools = []
    for i in range(len(p)):
        orders = []
        base = mask[i]
        k = int(base.sum())
        rng_o = np.random.default_rng(9000 + i * 97)
        base_order = np.flatnonzero(base)
        orders.append(base_order)
        for j in range(15):
            orders.append(rng_o.permutation(base_order)[:k])
        q = np.where(base, -1, p[i])
        Y, _ = mc.stepwise(model, np.repeat(q[None, :], 16, 0), np.repeat(d[i][None, :], 16, 0),
                           np.repeat(g[i][None, :], 16, 0), np.repeat(base[None, :], 16, 0),
                           np.asarray(orders), group=3, greedy=True)
        uniq = []
        seen = set()
        for row in Y:
            key = tuple(int(x) for x in row)
            if key not in seen:
                seen.add(key)
                uniq.append(row)
        pools.append(uniq)
    valid = [i for i, pool in enumerate(pools) if len(pool) >= 2]
    folds = np.array_split(np.asarray(valid), 5)
    result = {"note": "Synthetic pairwise choices from three preset feature profiles; not human listening data.",
              "candidate_pool": {"songs": len(valid), "mean_unique": float(np.mean([len(pools[i]) for i in valid])),
                                 "min_unique": int(min(len(pools[i]) for i in valid)),
                                 "max_unique": int(max(len(pools[i]) for i in valid))},
              "profiles": {}}
    result["reps"] = 3
    result["fit_pairs_per_song"] = 10
    result["eval_pairs_per_song"] = 10
    for name, w_true in PROFILES.items():
        reps_out = []
        for rep in range(3):
            accs, uplifts, tops, cosines, changed, shifts = [], [], [], [], [], []
            for fold in range(5):
                eval_idx = folds[fold]
                fit_idx = np.setdiff1d(valid, eval_idx)
                diffs, labels = [], []
                for i in fit_idx:
                    U = np.asarray([features(c) for c in pools[i]]) @ w_true
                    for a, b in choose_pairs(len(pools[i]), np.random.default_rng(10000 + rep * 100000 + int(i)), 10):
                        prob = 1.0 / (1.0 + np.exp(-2.5 * (U[a] - U[b])))
                        y = 1 if np.random.default_rng(11000 + rep * 100000 + int(i) * 31 + a * 7 + b).random() < prob else 0
                        diffs.append(features(pools[i][a]) - features(pools[i][b]))
                        labels.append(y)
                w = fit_weights(diffs, labels)
                cosines.append(float(np.dot(w, w_true) / (np.linalg.norm(w) * np.linalg.norm(w_true) + 1e-12)))
                for i in eval_idx:
                    F = np.asarray([features(c) for c in pools[i]])
                    U = F @ w_true
                    score = F @ w
                    top = int(np.argmax(score))
                    base = float(U.mean())
                    best = float(U.max())
                    if best > base + 1e-12:
                        uplifts.append(100 * (U[top] - base) / (best - base))
                    tops.append(bool(U[top] >= best - 1e-9))
                    # Candidate 0 is the fixed left-to-right default, i.e. the
                    # "personalization off" choice.  A nonzero top is a changed pick.
                    changed.append(top != 0)
                    shifts.append(F[top] - F[0])
                    for a, b in choose_pairs(len(pools[i]), np.random.default_rng(12000 + rep * 100000 + int(i)), 10):
                        true_j = a if U[a] >= U[b] else b
                        pred_j = a if score[a] >= score[b] else b
                        accs.append(true_j == pred_j)
            reps_out.append({
                "pairwise_accuracy": float(100 * np.mean(accs)),
                "best_of_n_uplift": float(np.mean(uplifts)),
                "top_1_true_best": float(100 * np.mean(tops)),
                "weight_cosine": float(np.mean(cosines)),
                "selection_change_pct": float(100 * np.mean(changed)),
                "mean_feature_shift": np.mean(np.asarray(shifts), axis=0).tolist(),
            })
        result["profiles"][name] = {
            "pairwise_accuracy": float(np.mean([r["pairwise_accuracy"] for r in reps_out])),
            "pairwise_accuracy_std": float(np.std([r["pairwise_accuracy"] for r in reps_out])),
            "best_of_n_uplift": float(np.mean([r["best_of_n_uplift"] for r in reps_out])),
            "best_of_n_uplift_std": float(np.std([r["best_of_n_uplift"] for r in reps_out])),
            "top_1_true_best": float(np.mean([r["top_1_true_best"] for r in reps_out])),
            "top_1_true_best_std": float(np.std([r["top_1_true_best"] for r in reps_out])),
            "weight_cosine": float(np.mean([r["weight_cosine"] for r in reps_out])),
            "selection_change_pct": float(np.mean([r["selection_change_pct"] for r in reps_out])),
            "mean_feature_shift": [float(x) for x in np.mean([r["mean_feature_shift"] for r in reps_out], axis=0)],
        }
    mc.write_json(mc.RESULT_DIR / "preference.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    main(args.device)
