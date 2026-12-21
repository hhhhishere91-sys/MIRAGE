"""Rhythm-only generation statistics for T1 at three sampling temperatures."""
from __future__ import annotations

import json

import numpy as np

import protocol as pr
import mirage_core as mc


def stats(arr):
    out = []
    for y in arr:
        d = np.abs(np.diff(y))
        out.append({
            "repeat": float(np.mean(d == 0)),
            "step": float(np.mean(d <= 2)),
            "leap": float(np.mean(d >= 5)),
            "distinct": float(len(set(y))),
            "range": float(y.max() - y.min()),
        })
    return {k: float(100 * np.mean([x[k] for x in out])) if k in ("repeat", "step", "leap") else float(np.mean([x[k] for x in out]))
            for k in out[0]}


def main():
    device = mc.resolve_device("cuda")
    model, _ = mc.model_from_checkpoint("transformer", mc.CKPT_DIR / "T1_seed2026_lr5e-3_best.pt", device)
    model.eval()
    meta, p, d, g = mc.split_rows("test")
    mask, order = pr.plan("test", 0, 24)
    mask = np.ones_like(mask, dtype=bool)
    result = {"source": stats(p), "temperatures": {}}
    for temp in (0.7, 1.0, 1.3):
        u = mc.task_uniforms("test", 0, 24)
        y, _ = mc.stepwise(model, np.full_like(p, -1), d, g, mask, order, group=3,
                           greedy=False, uniforms=u, temperature=temp)
        result["temperatures"][str(temp)] = stats(y)
        np.savetxt(mc.RESULT_DIR / f"generation_v2_{temp}.csv", y, fmt="%d", delimiter=",")
    mc.write_json(mc.RESULT_DIR / "generation.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
