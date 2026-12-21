"""Paired test evaluation for interpolation, C0, C1 and T1."""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import protocol as pr
import mirage_core as mc

FIELDS = ("hit", "total", "err", "right", "edges", "pairs", "both_right", "repeat", "ref_repeat")
EXTRA = ("P", "C", "I", "R", "leap")
SPECS = {
    "B0": {"kind": "interp"},
    "C0": {"kind": "c0"},
    "C1": {"kind": "cnn", "path": "checkpoints/C1_seed2026_best.pt"},
    "T1": {"kind": "transformer", "path": "checkpoints/T1_seed2026_lr5e-3_best.pt", "selection_note": "AdamW lr=.005 chosen on val"},
    "T1_5e-4": {"kind": "transformer", "path": "checkpoints/T1_seed2026_best.pt", "selection_note": "prescribed AdamW lr=.0005"},
    "R1": {"kind": "ppo", "path": "checkpoints/R1_seed2026_best.pt", "group": 1},
    "R2": {"kind": "ppo", "path": "checkpoints/R2_seed2026_best.pt", "group": 3},
}


def interpolate(p, mask):
    y = p.copy()
    for row, m in zip(y, mask):
        ix = np.flatnonzero(~m)
        row[:] = np.rint(np.interp(np.arange(24), ix, row[ix])).astype(int)
    return y


def load_spec(name, spec, device):
    if spec["kind"] == "c0":
        from legacy_c0 import LegacyC0
        return LegacyC0().eval()
    if spec["kind"] == "interp":
        return None
    if spec["kind"] == "ppo":
        import ppo_train
        ckpt = mc.load_checkpoint(mc.ROOT / spec["path"], "cpu")
        policy = ppo_train.PolicyValue(mc.TransformerDenoiser(dropout=0.0))
        policy.load_state_dict(ckpt["policy"])
        ppo_train.disable_dropout(policy.denoiser)
        policy.to(device).eval()
        return policy.denoiser
    if spec["kind"] == "cnn":
        m, _ = mc.model_from_checkpoint("cnn", mc.ROOT / spec["path"], device)
    else:
        m, _ = mc.model_from_checkpoint("transformer", mc.ROOT / spec["path"], device)
    m.to(device).eval()
    return m


def run_one(model, p, d, g, mask, order, method):
    if method == "line":
        return interpolate(p, mask)
    if method == "one":
        return mc.one_shot(model, p, d, g, mask, order, greedy=True)
    if method == "steps3":
        y, _ = mc.stepwise(model, p, d, g, mask, order, group=3, greedy=True)
        return y
    if method == "steps1":
        y, _ = mc.stepwise(model, p, d, g, mask, order, group=1, greedy=True)
        return y
    raise ValueError(method)


def evaluate():
    device = mc.resolve_device("cuda")
    meta, p, d, g = mc.split_rows("test")
    per_song = {}
    rows = []
    specs = {}
    for name, spec in SPECS.items():
        specs[name] = load_spec(name, spec, device)
    tasks = []
    for name in SPECS:
        if name == "B0":
            for k in mc.KS:
                tasks.append((name, ("line",), "random", k, False))
        elif name in ("R1", "R2"):
            methods = ("steps1",) if name == "R1" else ("steps3",)
            for k in mc.KS:
                tasks.append((name, methods, "random", k, False))
            for k in (6, 12, 18):
                tasks.append((name, methods, "block", k, True))
        else:
            methods = ("one", "steps3")
            for k in mc.KS:
                tasks.append((name, methods, "random", k, False))
            for k in (6, 12, 18):
                tasks.append((name, methods, "block", k, True))
            if name == "T1":
                for k in mc.KS:
                    tasks.append((name, ("steps1",), "random", k, False))
                for k in (6, 12, 18):
                    tasks.append((name, ("steps1",), "block", k, True))
    for name, methods, task, k, block in tasks:
        model = specs[name]
        for method in methods:
            key = (name, method, task, k)
            per_song[key] = {f: np.zeros(len(p), dtype=np.int64) for f in FIELDS}
            per_song[key].update({f: np.zeros(len(p), dtype=float) for f in EXTRA})
            t0 = time.perf_counter()
            for trial in range(10):
                mask, order = pr.plan("test", trial, k, block=block)
                y = run_one(model, p, d, g, mask, order, method)
                c = pr.counts(p, y, mask)
                comp = mc.reward_components(p, y, mask)
                leap = (np.abs(np.diff(y, axis=1)) >= 5).mean(1)
                row = {"model": name, "method": method, "task": task, "k": k, "block": block, "trial": trial}
                for f in FIELDS:
                    row[f] = int(c[f].sum())
                    per_song[key][f] += c[f]
                for f in ("P", "C", "I", "R"):
                    row[f + "_mean"] = float(np.mean(comp[f]))
                    per_song[key][f] += comp[f]
                row["leap_pct"] = float(100 * leap.mean())
                per_song[key]["leap"] += leap
                row["hit_pct"] = 100 * row["hit"] / row["total"]
                row["contour_pct"] = 100 * row["right"] / row["edges"]
                row["err_avg"] = row["err"] / row["total"]
                rows.append(row)
            elapsed = time.perf_counter() - t0
            print(f"{name} {method} {task} k={k}: {elapsed:.2f}s", flush=True)
    with (mc.RESULT_DIR / "eval_trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # per-song totals across the ten trials
    npz = {}
    for (name, method, task, k), val in per_song.items():
        for f in (*FIELDS, *EXTRA):
            npz[f"{name}|{method}|{task}|{k}|{f}"] = val[f]
    np.savez_compressed(mc.RESULT_DIR / "eval_per_song.npz", **npz)
    summary = []
    for (name, method, task, k), val in per_song.items():
        s = {f: int(val[f].sum()) for f in FIELDS}
        denom = 10 * len(p)
        summary.append({"model": name, "method": method, "task": task, "k": k,
                        "hit": s["hit"], "total": s["total"], "right": s["right"], "edges": s["edges"],
                        "err": s["err"], "pairs": s["pairs"], "repeat": s["repeat"], "ref_repeat": s["ref_repeat"],
                        "hit_pct": 100 * s["hit"] / s["total"], "contour_pct": 100 * s["right"] / s["edges"],
                        "err_avg": s["err"] / s["total"],
                        "P_mean": float(np.sum(val["P"]) / denom),
                        "C_mean": float(np.sum(val["C"]) / denom),
                        "I_mean": float(np.sum(val["I"]) / denom),
                        "R_mean": float(np.sum(val["R"]) / denom),
                        "leap_pct": float(100 * np.sum(val["leap"]) / denom),
                        "repeat_pct": 100 * s["repeat"] / s["pairs"] if s["pairs"] else 0.0})
    with (mc.RESULT_DIR / "eval_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    # paired contrasts, primary endpoints k=12 and k=21
    comparisons = [
        ("C1", "one", "T1", "one"), ("C1", "steps3", "T1", "steps3"),
        ("C0", "one", "T1", "one"), ("C0", "steps3", "T1", "steps3"),
        ("T1", "steps3", "T1", "one"), ("C1", "steps3", "C1", "one"),
        ("C1", "one", "C0", "one"), ("T1_5e-4", "one", "T1", "one"),
        ("R1", "steps1", "T1", "steps1"), ("R2", "steps3", "T1", "steps3"),
        ("R2", "steps3", "R1", "steps1"),
    ]
    paired = {}
    for a, am, b, bm in comparisons:
        for k in (12, 21):
            ka, kb = (a, am, "random", k), (b, bm, "random", k)
            if ka not in per_song or kb not in per_song:
                continue
            for endpoint, num, den in (("hit", "hit", "total"), ("contour", "right", "edges")):
                res = pr.paired(per_song[ka][num], per_song[kb][num], per_song[ka][den])
                paired[f"{a}:{am}-{b}:{bm}|random|k={k}|{endpoint}"] = {"diff_pp": res[0], "ci95": res[1:]}
            res = pr.paired(per_song[ka]["R"], per_song[kb]["R"], np.full(len(p), 10, dtype=float))
            paired[f"{a}:{am}-{b}:{bm}|random|k={k}|R"] = {"diff_pp": res[0], "ci95": res[1:]}
    mc.write_json(mc.RESULT_DIR / "eval_paired.json", paired)
    # old-reference agreement, B0 line and C0 one
    with (mc.V1 / "results/trials.csv").open(encoding="utf-8") as f:
        old = list(csv.DictReader(f))
    check = {}
    for model, method, old_method in (("B0", "line", "line"), ("C0", "one", "one"), ("C0", "steps3", "steps")):
        for k in (12, 21):
            ours = [r for r in rows if r["model"] == model and r["method"] == method and r["task"] == "random" and r["k"] == k]
            theirs = [r for r in old if r["method"] == old_method and int(r["k"]) == k]
            fields = ("hit", "total", "right", "edges", "err")
            equal = all(int(sum(r[f] for r in ours)) == int(sum(int(r[f]) for r in theirs)) for f in fields)
            detail = {f: [int(sum(r[f] for r in ours)), int(sum(int(r[f]) for r in theirs))] for f in fields}
            check[f"{model}:{method}|k={k}"] = {"same_as_old": equal, "ours_vs_old": detail}
    mc.write_json(mc.RESULT_DIR / "old_reference_check.json", check)
    print(json.dumps(check, ensure_ascii=False, indent=1), flush=True)
    return summary, paired, check


if __name__ == "__main__":
    evaluate()
