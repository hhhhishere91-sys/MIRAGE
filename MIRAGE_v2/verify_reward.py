"""Boundary checks for the terminal reward and masks."""
from __future__ import annotations

import json

import numpy as np

import protocol as pr
import mirage_core as mc

meta, p, d, g = mc.split_rows("test")
rows = {}
for k in (12, 21):
    mask, _ = pr.plan("test", 0, k)
    comp = mc.reward_components(p, p, mask)
    rows[str(k)] = {key: [float(comp[key].min()), float(comp[key].max())] for key in ("P", "C", "I", "R")}
    assert all(abs(float(comp[key].min()) - 1.0) < 1e-12 for key in ("P", "C", "I", "R"))
    assert all(abs(float(comp[key].max()) - 1.0) < 1e-12 for key in ("P", "C", "I", "R"))
# all-masked generation still has 23 evaluable edges and 24 unknown positions
mask, order = pr.plan("test", 0, 24)
assert mask.all() and order.shape == (124, 24)
rows["all_masked"] = {"unknown_per_song": int(mask.sum(1).min()), "edges": 23,
                      "order_shape": list(order.shape)}
report = {"pass": True, "note": "Perfect reconstruction gives P=C=I=R=1. All-masked generation has 24 unknown positions and 23 evaluable edges.",
          "details": rows}
mc.write_json(mc.RESULT_DIR / "reward_boundary.json", report)
print(json.dumps(report, ensure_ascii=False, indent=1))
