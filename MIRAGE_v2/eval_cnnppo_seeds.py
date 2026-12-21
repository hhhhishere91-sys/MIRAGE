"""Evaluate CNN-Diffusion-PPO seeds 2027/2028 against the matching C1 seed."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import protocol as pr
import mirage_core as mc
import ppo_train
from eval_models import FIELDS


def main():
    meta, p, d, g = mc.split_rows("test")
    rows = []
    for seed in (2026, 2027, 2028):
        c1, _ = mc.model_from_checkpoint("cnn", mc.CKPT_DIR / f"C1_seed{seed}_best.pt", "cuda")
        c1.eval()
        policy = ppo_train.load_policy_checkpoint(
            mc.CKPT_DIR / f"R2Cnn_seed{seed}_best.pt", "cuda", kind="cnn")
        for name, model, is_policy in (("C1", c1, False), ("R2Cnn", policy, True)):
            for k in (12, 21):
                totals = {f: 0 for f in FIELDS}
                for trial in range(10):
                    mask, order = pr.plan("test", trial, k)
                    if is_policy:
                        y = mc.stepwise(model.denoiser, p, d, g, mask, order, group=3, greedy=True)[0]
                    else:
                        y = mc.stepwise(model, p, d, g, mask, order, group=3, greedy=True)[0]
                    c = pr.counts(p, y, mask)
                    for f in ("hit", "total", "right", "edges", "err"):
                        totals[f] += int(c[f].sum())
                rows.append({"model": name, "seed": seed, "k": k,
                             "hit_pct": 100 * totals["hit"] / totals["total"],
                             "contour_pct": 100 * totals["right"] / totals["edges"],
                             "err_avg": totals["err"] / totals["total"]})
                print(rows[-1], flush=True)
    with (mc.RESULT_DIR / "eval_cnnppo_seeds.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for k in (12, 21):
        for name in ("C1", "R2Cnn"):
            sub = [r for r in rows if r["model"] == name and r["k"] == k]
            print(name, k, "hit", np.mean([r["hit_pct"] for r in sub]), "sd", np.std([r["hit_pct"] for r in sub]),
                  "contour", np.mean([r["contour_pct"] for r in sub]), "sd", np.std([r["contour_pct"] for r in sub]))


if __name__ == "__main__":
    main()
