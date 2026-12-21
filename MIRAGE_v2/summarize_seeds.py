"""Summarize three-seed validation and test results for R2full/R2Cnn."""
from __future__ import annotations

import csv
import json

import numpy as np

import mirage_core as mc


def main():
    rows = list(csv.DictReader((mc.RESULT_DIR / "eval_seed_rl.csv").open(encoding="utf-8-sig")))
    out = []
    for family in ("R2full", "R2Cnn"):
        for role in ("init", "policy"):
            name = ("init_" if role == "init" else "") + family
            model_name = family if role == "policy" else "init_" + family
            vals = []
            for seed in (2026, 2027, 2028):
                if role == "policy":
                    d = json.loads((mc.RESULT_DIR / f"{family}_seed{seed}_final.json").read_text(encoding="utf-8"))
                    vals.append(d["best_val"])
            for k in (12, 21):
                sub = [r for r in rows if r["model"] == model_name and int(r["k"]) == k]
                rec = {"family": family, "role": role, "k": k,
                       "hit_mean": float(np.mean([float(r["hit_pct"]) for r in sub])),
                       "hit_sd": float(np.std([float(r["hit_pct"]) for r in sub])),
                       "contour_mean": float(np.mean([float(r["contour_pct"]) for r in sub])),
                       "contour_sd": float(np.std([float(r["contour_pct"]) for r in sub]))}
                if vals:
                    rec["val_mean"] = float(np.mean(vals))
                    rec["val_sd"] = float(np.std(vals))
                out.append(rec)
    with (mc.RESULT_DIR / "seed_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        keys = sorted({k for r in out for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
