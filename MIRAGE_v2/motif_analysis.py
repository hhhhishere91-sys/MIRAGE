"""Transposition-invariant four-note motif analysis.

A motif is two non-overlapping four-attack windows with the same three directed
intervals, not all zero.  The first window must be fully visible and the second
must contain at least one masked position.  Each later-window start is unique.
"""
from __future__ import annotations

import csv
import json

import numpy as np

import protocol as pr
import mirage_core as mc
import eval_models


def motif_pairs(p):
    """Return a list of (first_start, later_start) for one original melody."""
    pairs = []
    seen = set()
    n = len(p)
    for i in range(n - 3):
        a = np.diff(p[i:i + 4]).astype(int)
        if np.all(a == 0):
            continue
        for j in range(i + 4, n - 3):
            if j in seen:
                continue
            if np.array_equal(np.diff(p[j:j + 4]).astype(int), a):
                pairs.append((i, j))
                seen.add(j)
    return pairs


def main():
    device = mc.resolve_device("cuda")
    meta, p, d, g = mc.split_rows("test")
    motifs = [motif_pairs(row) for row in p]
    specs = ("C0", "C1", "T1", "R1", "R2")
    methods = {"C0": "one", "C1": "steps3", "T1": "steps3", "R1": "steps1", "R2": "steps3"}
    also = {"C1": ("one",), "T1": ("one",)}  # useful one-shot controls
    rows = []
    for name in specs:
        model = eval_models.load_spec(name, eval_models.SPECS[name], device)
        for method in (methods[name],) + also.get(name, ()):
            for k in (6, 12, 21):
                valid_songs = set()
                unique_windows = set()
                windows, successes = 0, 0
                for trial in range(10):
                    mask, order = pr.plan("test", trial, k)
                    y = eval_models.run_one(model, p, d, g, mask, order, method)
                    for si in range(len(p)):
                        for i, j in motifs[si]:
                            if not mask[si, i:i + 4].any() and mask[si, j:j + 4].any():
                                valid_songs.add(si)
                                unique_windows.add((si, j))
                                windows += 1
                                a = np.diff(p[si, i:i + 4])
                                b = np.diff(y[si, j:j + 4])
                                successes += int(np.array_equal(a, b))
                rows.append({"model": name, "method": method, "k": k,
                             "valid_songs": len(valid_songs), "windows": windows,
                             "unique_windows": len(unique_windows), "successes": successes,
                             "success_pct": 100 * successes / windows if windows else 0.0})
                print(rows[-1], flush=True)
    mc.write_json(mc.RESULT_DIR / "motif_analysis.json", rows)
    with (mc.RESULT_DIR / "motif_analysis.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
