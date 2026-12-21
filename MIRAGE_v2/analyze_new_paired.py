"""Paired bootstrap contrasts for the corrected RL / ablation / DPPO runs."""
from __future__ import annotations

import json

import numpy as np

import protocol as pr
import mirage_core as mc


def load_arrays():
    out = {}
    for name in ("eval_new_quick_per_song_counts.npz", "eval_dppo_full_per_song_counts.npz"):
        p = mc.RESULT_DIR / name
        if p.exists():
            z = np.load(p)
            out.update({k: z[k] for k in z.files})
    return out


def main():
    z = load_arrays()
    pairs = [
        ("R1b", "T1_steps1"), ("R2full", "T1_steps3"),
        ("R2A", "R2full"), ("R2Pc", "R2full"), ("R2Cnn", "C1_steps3"),
        ("R3b_best", "R3b_init"), ("R3b_last", "R3b_init"),
        ("R4b_best", "R4b_init"), ("R4b_last", "R4b_init"),
        ("R3b_best", "R4b_best"),
    ]
    out = {}
    for a, b in pairs:
        for k in (12, 21):
            for endpoint, num, den in (("hit", "hit", "total"), ("contour", "right", "edges")):
                ka = f"{a}|{'r3' if a.startswith('R3') else 'r4' if a.startswith('R4') else 'steps1' if a in ('R1b', 'T1_steps1') else 'steps3'}|random|{k}|{num}"
                kb = f"{b}|{'r3' if b.startswith('R3') else 'r4' if b.startswith('R4') else 'steps1' if b in ('R1b', 'T1_steps1') else 'steps3'}|random|{k}|{num}"
                da = f"{a}|{'r3' if a.startswith('R3') else 'r4' if a.startswith('R4') else 'steps1' if a in ('R1b', 'T1_steps1') else 'steps3'}|random|{k}|{den}"
                db = f"{b}|{'r3' if b.startswith('R3') else 'r4' if b.startswith('R4') else 'steps1' if b in ('R1b', 'T1_steps1') else 'steps3'}|random|{k}|{den}"
                if ka not in z or kb not in z or da not in z or db not in z:
                    continue
                res = pr.paired(z[ka].sum(0), z[kb].sum(0), z[da].sum(0), iters=5000)
                out[f"{a}-{b}|random|k={k}|{endpoint}"] = {"diff_pp": res[0], "ci95": res[1:]}
    mc.write_json(mc.RESULT_DIR / "eval_new_paired.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
