"""Paired R3/R4 test contrasts for the two primary noise levels."""
from __future__ import annotations

import json

import numpy as np

import protocol as pr
import mirage_core as mc

z = np.load(mc.RESULT_DIR / "eval_dppo_per_song.npz")
out = {}
for k in (12, 21):
    for endpoint, num, den in (("hit", "hit", "total"), ("contour", "right", "edges")):
        a = z[f"R3|r3|random|{k}|{num}"]
        b = z[f"R4|r4|random|{k}|{num}"]
        d = z[f"R3|r3|random|{k}|{den}"]
        res = pr.paired(a, b, d)
        out[f"R3-R4|random|k={k}|{endpoint}"] = {"diff_pp": res[0], "ci95": res[1:]}
    a = z[f"R3|r3|random|{k}|R"]
    b = z[f"R4|r4|random|{k}|R"]
    res = pr.paired(a, b, np.full(len(a), 10, dtype=float))
    out[f"R3-R4|random|k={k}|R"] = {"diff_pp": res[0], "ci95": res[1:]}
# compare each block policy with the matched 3-note T1 baseline from the main eval
z2 = np.load(mc.RESULT_DIR / "eval_per_song.npz")
for name, method in (("R3", "r3"), ("R4", "r4")):
    for k in (12, 21):
        for endpoint, num, den in (("hit", "hit", "total"), ("contour", "right", "edges")):
            a = z[f"{name}|{method}|random|{k}|{num}"]
            b = z2[f"T1|steps3|random|{k}|{num}"]
            d = z2[f"T1|steps3|random|{k}|{den}"]
            res = pr.paired(a, b, d)
            out[f"{name}-T1steps3|random|k={k}|{endpoint}"] = {"diff_pp": res[0], "ci95": res[1:]}
mc.write_json(mc.RESULT_DIR / "eval_dppo_paired.json", out)
print(json.dumps(out, ensure_ascii=False, indent=1))
