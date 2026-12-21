"""C0 equivalence: V1 engine.predict vs the MIRAGE CNN with V1 scaling."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

import mirage_core as mc

sys.path.insert(0, str(mc.V1))
import engine  # read-only use; no training/evidence side effects

meta, p, d, g = mc.split_rows("test")
model = mc.load_c0("cpu")
report = {"ks": [3, 12, 21], "trial": 0, "n": len(p)}
max_all = 0.0
top1_all = True
for k in report["ks"]:
    mask, _ = mc.eval_task("test", 0, k)
    q = np.where(mask, -1, p)
    with torch.no_grad():
        ours = model(torch.as_tensor(q), torch.as_tensor(d), torch.as_tensor(g)).numpy()
    theirs = engine.predict(q, d, g)
    err = float(np.max(np.abs(ours - theirs)))
    top1 = bool(np.array_equal(ours.argmax(-1), theirs.argmax(-1)))
    max_all = max(max_all, err)
    top1_all = top1_all and top1
    report[str(k)] = {"max_abs_logit_error": err, "top1_equal": top1}
report["max_abs_logit_error"] = max_all
report["top1_all_equal"] = top1_all
report["cpu_float32"] = True
report["max_abs_target"] = 1e-4
report["pass"] = max_all <= 1e-4 and top1_all
mc.write_json(mc.RESULT_DIR / "c0_equivalence.json", report)
print(json.dumps(report, ensure_ascii=False, indent=1))
