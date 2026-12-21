"""Test the primary endpoints for the additional supervised seeds."""
from __future__ import annotations

import csv
import json

import numpy as np

import protocol as pr
import mirage_core as mc

SPECS = []
for seed in (2026, 2027, 2028):
    SPECS.append(("C1", seed, "cnn", f"checkpoints/C1_seed{seed}_best.pt"))
    note = "lr5e-3" if seed != 2026 else "lr5e-3"
    SPECS.append(("T1", seed, "transformer", f"checkpoints/T1_seed{seed}_{note}_best.pt"))


def main():
    device = mc.resolve_device("cuda")
    meta, p, d, g = mc.split_rows("test")
    rows, summary = [], []
    for family, seed, kind, path in SPECS:
        model, _ = mc.model_from_checkpoint(kind, mc.ROOT / path, device)
        model.eval()
        for method in ("one", "steps3"):
            for k in (12, 21):
                totals = {}
                for trial in range(10):
                    mask, order = pr.plan("test", trial, k)
                    if method == "one":
                        y = mc.one_shot(model, p, d, g, mask, order, greedy=True)
                    else:
                        y, _ = mc.stepwise(model, p, d, g, mask, order, group=3, greedy=True)
                    c = pr.counts(p, y, mask)
                    for key in ("hit", "total", "right", "edges", "err"):
                        totals[key] = totals.get(key, 0) + int(c[key].sum())
                row = {"family": family, "seed": seed, "method": method, "k": k, **totals,
                       "hit_pct": 100 * totals["hit"] / totals["total"],
                       "contour_pct": 100 * totals["right"] / totals["edges"],
                       "err_avg": totals["err"] / totals["total"]}
                rows.append(row)
                print(row, flush=True)
    for family in ("C1", "T1"):
        for method in ("one", "steps3"):
            for k in (12, 21):
                sub = [r for r in rows if r["family"] == family and r["method"] == method and r["k"] == k]
                summary.append({"family": family, "method": method, "k": k,
                                "hit_mean": float(np.mean([r["hit_pct"] for r in sub])),
                                "hit_sd": float(np.std([r["hit_pct"] for r in sub])),
                                "contour_mean": float(np.mean([r["contour_pct"] for r in sub])),
                                "contour_sd": float(np.std([r["contour_pct"] for r in sub]))})
    with (mc.RESULT_DIR / "eval_seeds.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mc.write_json(mc.RESULT_DIR / "eval_seeds_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
