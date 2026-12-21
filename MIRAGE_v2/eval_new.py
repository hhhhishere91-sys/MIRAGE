"""Full-archive evaluation for corrected runs, reward ablations, CNN PPO and R3/R4 variants."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import protocol as pr
import mirage_core as mc
import ppo_train
import dppo_train
from eval_models import FIELDS

SPECS = {
    "T1_one": {"kind": "direct", "path": "checkpoints/T1_seed2026_lr5e-3_best.pt", "schedule": "one"},
    "T1_steps1": {"kind": "direct", "path": "checkpoints/T1_seed2026_lr5e-3_best.pt", "schedule": "steps1"},
    "T1_steps3": {"kind": "direct", "path": "checkpoints/T1_seed2026_lr5e-3_best.pt", "schedule": "steps3"},
    "C1_one": {"kind": "direct", "path": "checkpoints/C1_seed2026_best.pt", "schedule": "one"},
    "C1_steps3": {"kind": "direct", "path": "checkpoints/C1_seed2026_best.pt", "schedule": "steps3"},
    "R1b": {"kind": "policy", "path": "checkpoints/R1b_seed2026_best.pt", "schedule": "steps1"},
    "R2full": {"kind": "policy", "path": "checkpoints/R2full_seed2026_best.pt", "schedule": "steps3"},
    "R2A": {"kind": "policy", "path": "checkpoints/R2A_seed2026_best.pt", "schedule": "steps3"},
    "R2Pc": {"kind": "policy", "path": "checkpoints/R2Pc_seed2026_best.pt", "schedule": "steps3"},
    "R2Cnn": {"kind": "policy", "path": "checkpoints/R2Cnn_seed2026_best.pt", "schedule": "steps3", "cnn": True},
    "R3b_init": {"kind": "policy", "path": "checkpoints/R3b_seed2026_init.pt", "schedule": "r3"},
    "R3b_best": {"kind": "policy", "path": "checkpoints/R3b_seed2026_best.pt", "schedule": "r3"},
    "R3b_last": {"kind": "policy", "path": "checkpoints/R3b_seed2026_last.pt", "schedule": "r3"},
    "R4b_init": {"kind": "policy", "path": "checkpoints/R4b_seed2026_init.pt", "schedule": "r4"},
    "R4b_best": {"kind": "policy", "path": "checkpoints/R4b_seed2026_best.pt", "schedule": "r4"},
    "R4b_last": {"kind": "policy", "path": "checkpoints/R4b_seed2026_last.pt", "schedule": "r4"},
}
FIELDS = tuple(FIELDS)
TASKS_FULL = [(k, False) for k in (3, 6, 9, 12, 15, 18, 21)] + [(k, True) for k in (6, 12, 18)]
TASKS_QUICK = [(12, False), (21, False)]


def load(name):
    spec = SPECS[name]
    path = mc.ROOT / spec["path"]
    if spec["kind"] == "direct":
        model, _ = mc.model_from_checkpoint("cnn" if name.startswith("C1") else "transformer", path, "cuda")
        ppo_train.disable_dropout(model)
        model.eval()
        return model
    return ppo_train.load_policy_checkpoint(path, "cuda", kind="cnn" if spec.get("cnn") else "transformer")


def infer(model, schedule, name, p, d, g, mask, order):
    order = np.asarray(order, dtype=np.int64)
    if schedule == "one":
        return mc.one_shot(model, p, d, g, mask, order, greedy=True)
    if schedule in ("steps1", "steps3"):
        denoiser = model.denoiser if hasattr(model, "denoiser") else model
        return mc.stepwise(denoiser, p, d, g, mask, order,
                           group=1 if schedule == "steps1" else 3, greedy=True)[0]
    method = "r3" if schedule == "r3" else "r4"
    return np.asarray([dppo_train.generate_hierarchical_one(model, p[i], d[i], g[i], mask[i], order[i], method, "cuda")
                       for i in range(len(p))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("quick", "full"), default="quick")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--models", default=None, help="comma separated subset of SPECS")
    ap.add_argument("--save-raw", action="store_true")
    args = ap.parse_args()
    names = args.models.split(",") if args.models else list(SPECS)
    tasks = TASKS_QUICK if args.scope == "quick" else TASKS_FULL
    tag = args.tag or ("eval_new_quick" if args.scope == "quick" else "eval_new_full")
    meta, p, d, g = mc.split_rows("test")
    rows, summary = [], []
    per_song = {}
    masks_save, orders_save = {}, {}
    outputs_all = {}
    counts_all = {}
    report = {"tag": tag, "scope": args.scope, "models": names, "tasks": tasks, "fields": list(FIELDS),
              "specs": {k: SPECS[k] for k in names}}
    t0 = time.perf_counter()
    tasks_data = {}
    for k, block in tasks:
        masks, orders = [], []
        for trial in range(10):
            m, o = pr.plan("test", trial, k, block=block)
            masks.append(m); orders.append(o)
        masks = np.asarray(masks, dtype=bool)
        orders = np.asarray(orders, dtype=np.int16)
        tasks_data[(k, block)] = (masks, orders)
        key = f"{'block' if block else 'random'}|{k}"
        masks_save["mask|" + key] = masks
        orders_save["order|" + key] = orders
    for name in names:
        spec = SPECS[name]
        model = load(name)
        for k, block in tasks:
            masks, orders = tasks_data[(k, block)]
            per_trial = {f: np.zeros((10, len(p)), dtype=np.int64) for f in FIELDS}
            out_rows = []
            outs = np.zeros((10, len(p), 24), dtype=np.int8)
            for trial in range(10):
                t1 = time.perf_counter()
                y = infer(model, spec["schedule"], name, p, d, g, masks[trial], orders[trial])
                c = pr.counts(p, y, masks[trial])
                comp = mc.reward_components(p, y, masks[trial])
                leap = (np.abs(np.diff(y, axis=1)) >= 5).mean(1)
                outs[trial] = y.astype(np.int8)
                for f in FIELDS:
                    per_trial[f][trial] = c[f]
                row = {"model": name, "schedule": spec["schedule"], "task": "block" if block else "random",
                       "k": k, "block": bool(block), "trial": trial,
                       "hit_pct": float(100 * c["hit"].sum() / c["total"].sum()),
                       "contour_pct": float(100 * c["right"].sum() / c["edges"].sum()),
                       "err_avg": float(c["err"].sum() / c["total"].sum()),
                       "repeat_pct": float(100 * c["repeat"].sum() / c["pairs"].sum()) if c["pairs"].sum() else 0.0,
                       "leap_pct": float(100 * leap.mean()),
                       "P": float(comp["P"].mean()), "C": float(comp["C"].mean()),
                       "I": float(comp["I"].mean()), "R": float(comp["R"].mean()),
                       "seconds": time.perf_counter() - t1}
                rows.append(row); out_rows.append(row)
            # aggregate over the ten trials per song for paired contrasts
            for f in FIELDS:
                per_song[f"{name}|{spec['schedule']}|{'block' if block else 'random'}|{k}|{f}"] = per_trial[f]
            s = {f: int(per_trial[f].sum()) for f in FIELDS}
            summary.append({"model": name, "schedule": spec["schedule"], "task": "block" if block else "random",
                            "k": k,
                            "hit": s["hit"], "total": s["total"], "right": s["right"], "edges": s["edges"],
                            "err": s["err"], "pairs": s["pairs"], "repeat": s["repeat"],
                            "hit_pct": 100 * s["hit"] / s["total"],
                            "contour_pct": 100 * s["right"] / s["edges"],
                            "err_avg": s["err"] / s["total"],
                            "repeat_pct": 100 * s["repeat"] / s["pairs"] if s["pairs"] else 0.0,
                            "leap_pct": float(np.mean([r["leap_pct"] for r in out_rows])),
                            "R_mean": float(np.mean([r["R"] for r in out_rows])),
                            "P_mean": float(np.mean([r["P"] for r in out_rows])),
                            "C_mean": float(np.mean([r["C"] for r in out_rows])),
                            "I_mean": float(np.mean([r["I"] for r in out_rows]))})
            if args.save_raw:
                key = f"{name}|{'block' if block else 'random'}|{k}"
                outputs_all[key] = outs
                counts_all[key] = np.stack([per_trial[f] for f in FIELDS], axis=-1).astype(np.int16)
            print(json.dumps(summary[-1], ensure_ascii=False), flush=True)
    if args.save_raw:
        np.savez_compressed(mc.RESULT_DIR / f"{tag}_per_song_counts.npz", **per_song)
        np.savez_compressed(mc.RESULT_DIR / f"{tag}_outputs.npz", **outputs_all)
        np.savez_compressed(mc.RESULT_DIR / f"{tag}_counts.npz", **counts_all)
        np.savez_compressed(mc.RESULT_DIR / f"{tag}_tasks.npz", **masks_save, **orders_save)
    with (mc.RESULT_DIR / f"{tag}_trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (mc.RESULT_DIR / f"{tag}_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    mc.write_json(mc.RESULT_DIR / f"{tag}_meta.json", {**report, "seconds": time.perf_counter() - t0,
                  "rows": len(rows), "summary_rows": len(summary)})
    print("done", tag, "rows", len(rows), "seconds", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
