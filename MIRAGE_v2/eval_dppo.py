"""Test evaluation for R3/R4 hierarchical block policies."""
from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch

import protocol as pr
import mirage_core as mc
import ppo_train
from dppo_train import generate_hierarchical_one
from eval_models import FIELDS, EXTRA

TASKS = [(12, False, 10), (21, False, 10), (6, False, 1), (18, False, 1),
         (6, True, 1), (12, True, 1), (18, True, 1)]


def load_policy(path, device):
    ck = mc.load_checkpoint(path, "cpu")
    policy = ppo_train.PolicyValue(mc.TransformerDenoiser(dropout=0.0))
    policy.load_state_dict(ck["policy"])
    ppo_train.disable_dropout(policy.denoiser)
    policy.to(device).eval()
    return policy


def main():
    device = mc.resolve_device("cuda")
    meta, p, d, g = mc.split_rows("test")
    rows = []
    summary = []
    npz = {}
    for method, tag in (("R3", "R3_seed2026"), ("R4", "R4_seed2026")):
        policy = load_policy(mc.CKPT_DIR / f"{tag}_best.pt", device)
        for k, block, trials in TASKS:
            per_song = {f: np.zeros(len(p), dtype=np.int64) for f in FIELDS}
            per_song.update({f: np.zeros(len(p), dtype=float) for f in EXTRA})
            for trial in range(trials):
                mask, order = pr.plan("test", trial, k, block=block)
                Y = np.asarray([generate_hierarchical_one(policy, p[i], d[i], g[i], mask[i], order[i], method.lower(), device)
                                for i in range(len(p))])
                c = pr.counts(p, Y, mask)
                comp = mc.reward_components(p, Y, mask)
                leap = (np.abs(np.diff(Y, axis=1)) >= 5).mean(1)
                row = {"model": method, "method": "hier" if method == "R3" else "block", "task": "block" if block else "random",
                       "k": k, "block": block, "trial": trial}
                for f in FIELDS:
                    row[f] = int(c[f].sum())
                    per_song[f] += c[f]
                for f in ("P", "C", "I", "R"):
                    row[f + "_mean"] = float(np.mean(comp[f]))
                    per_song[f] += comp[f]
                row["leap_pct"] = float(100 * leap.mean())
                per_song["leap"] += leap
                row["hit_pct"] = 100 * row["hit"] / row["total"]
                row["contour_pct"] = 100 * row["right"] / row["edges"]
                row["err_avg"] = row["err"] / row["total"]
                rows.append(row)
            s = {f: int(per_song[f].sum()) for f in FIELDS}
            denom = trials * len(p)
            summary.append({"model": method, "method": "hier" if method == "R3" else "block",
                            "task": "block" if block else "random", "k": k,
                            "hit": s["hit"], "total": s["total"], "right": s["right"], "edges": s["edges"],
                            "err": s["err"], "pairs": s["pairs"], "repeat": s["repeat"], "ref_repeat": s["ref_repeat"],
                            "hit_pct": 100 * s["hit"] / s["total"], "contour_pct": 100 * s["right"] / s["edges"],
                            "err_avg": s["err"] / s["total"],
                            "P_mean": float(np.sum(per_song["P"]) / denom),
                            "C_mean": float(np.sum(per_song["C"]) / denom),
                            "I_mean": float(np.sum(per_song["I"]) / denom),
                            "R_mean": float(np.sum(per_song["R"]) / denom),
                            "leap_pct": float(100 * np.sum(per_song["leap"]) / denom),
                            "repeat_pct": 100 * s["repeat"] / s["pairs"] if s["pairs"] else 0.0})
            for f in (*FIELDS, *EXTRA):
                npz[f"{method}|{method.lower()}|{'block' if block else 'random'}|{k}|{f}"] = per_song[f]
            print(json.dumps(summary[-1], ensure_ascii=False), flush=True)
    with (mc.RESULT_DIR / "eval_dppo.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with (mc.RESULT_DIR / "eval_dppo_trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(mc.RESULT_DIR / "eval_dppo_per_song.npz", **npz)
    print("done", flush=True)


if __name__ == "__main__":
    main()
