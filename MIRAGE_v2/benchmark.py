"""Measure 20 training batches on CPU and CUDA and pick the faster device."""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

import mirage_core as mc


def benchmark(device, batches=20, batch_size=64, seed=2026):
    mc.seed_everything(seed)
    meta, p, d, g = mc.split_rows("train")
    model = mc.TransformerDenoiser(dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    p_t, d_t, g_t = mc.as_tensors(p[:batch_size], d[:batch_size], g[:batch_size], device)
    mask = mc.epoch_masks(batch_size, 0)[0]
    mask_t = torch.as_tensor(mask, device=device)
    p_in = torch.where(mask_t, torch.full_like(p_t, -1), p_t)
    model.train()
    times = []
    for i in range(batches + 3):
        if i == 3:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        logits = model(p_in, d_t, g_t)
        loss = mc.masked_ce(logits, p_t - 48, mask_t)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return elapsed, float(loss.item()), model


def main():
    results = {}
    for device in (torch.device("cpu"), torch.device("cuda")):
        if device.type == "cuda" and not torch.cuda.is_available():
            results["cuda"] = {"available": False}
            continue
        if device.type == "cpu":
            torch.set_num_threads(4)
        elapsed, loss, model = benchmark(device)
        results[device.type] = {
            "batches": 20, "batch_size": 64, "seconds": elapsed,
            "seconds_per_batch": elapsed / 20, "last_loss": loss,
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        }
        if device.type == "cuda":
            results[device.type]["max_memory_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    if "cuda" in results and results["cuda"].get("available", True):
        results["chosen"] = "cuda" if results["cuda"]["seconds"] < results["cpu"]["seconds"] else "cpu"
    else:
        results["chosen"] = "cpu"
    mc.write_json(mc.RESULT_DIR / "benchmark.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
