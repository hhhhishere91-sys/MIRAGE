"""Summarize supervised training histories into one JSON/CSV."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import mirage_core as mc

rows = []
for path in sorted(mc.RESULT_DIR.glob("*_history.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    if "model_name" not in data:
        continue
    hist = data["history"]
    best = min(hist, key=lambda x: x["val_loss"])
    rows.append({
        "tag": data["tag"], "model": data["model_name"], "seed": data["seed"],
        "params": data["params"], "epochs": len(hist), "best_epoch": best["epoch"],
        "best_val_loss": best["val_loss"], "best_val_acc": best["val_acc"],
        "total_seconds": sum(x["seconds"] for x in hist),
        "last_train_loss": hist[-1]["train_loss"], "last_val_loss": hist[-1]["val_loss"],
        "lr": hist[-1].get("lr"), "dropout": data.get("dropout"),
        "grad_clip": data.get("grad_clip"),
        "optimizer": "Adam" if data["model_name"] == "cnn" else "AdamW",
        "cuda_peak_gb": max((x.get("cuda_peak_gb") or 0) for x in hist),
    })
mc.write_json(mc.RESULT_DIR / "training_summary.json", rows)
with (mc.RESULT_DIR / "training_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(json.dumps(rows, ensure_ascii=False, indent=1))
