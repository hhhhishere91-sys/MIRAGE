"""Three-seed test for the two best corrected RL configurations."""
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
    for family, init_kind, init_tag, policy_tag in (
        ("R2full", "transformer", "T1_seed{seed}_lr5e-3_best.pt", "R2full_seed{seed}_best.pt"),
        ("R2Cnn", "cnn", "C1_seed{seed}_best.pt", "R2Cnn_seed{seed}_best.pt"),
    ):
        for seed in (2026, 2027, 2028):
            base, _ = mc.model_from_checkpoint(init_kind, mc.CKPT_DIR / init_tag.format(seed=seed), "cuda")
            base.eval()
            policy = ppo_train.load_policy_checkpoint(
                mc.CKPT_DIR / policy_tag.format(seed=seed), "cuda",
                kind="cnn" if family == "R2Cnn" else "transformer")
            for name, model, is_policy in (("init_" + family, base, False), (family, policy, True)):
                for k in (12, 21):
                    totals = {f: 0 for f in FIELDS}
                    for trial in range(10):
                        mask, order = pr.plan("test", trial, k)
                        y = (mc.stepwise(model.denoiser, p, d, g, mask, order, group=3, greedy=True)[0]
                             if is_policy else
                             mc.stepwise(model, p, d, g, mask, order, group=3, greedy=True)[0])
                        c = pr.counts(p, y, mask)
                        for f in ("hit", "total", "right", "edges", "err"):
                            totals[f] += int(c[f].sum())
                    rows.append({"family": family, "model": name, "seed": seed, "k": k,
                                 "hit_pct": 100 * totals["hit"] / totals["total"],
                                 "contour_pct": 100 * totals["right"] / totals["edges"],
                                 "err_avg": totals["err"] / totals["total"]})
                    print(rows[-1], flush=True)
    with (mc.RESULT_DIR / "eval_seed_rl.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for family in ("R2full", "R2Cnn"):
        for model in ("init_" + family, family):
            for k in (12, 21):
                sub = [r for r in rows if r["model"] == model and r["k"] == k]
                print(model, k, "hit", np.mean([r["hit_pct"] for r in sub]), "sd", np.std([r["hit_pct"] for r in sub]),
                      "contour", np.mean([r["contour_pct"] for r in sub]), "sd", np.std([r["contour_pct"] for r in sub]))


if __name__ == "__main__":
    main()
