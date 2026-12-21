"""End-to-end smoke test on 32 train / 8 validation songs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import protocol as pr
import mirage_core as mc
import train_sup
import ppo_train


def main():
    smoke = mc.SMOKE_DIR
    smoke.mkdir(exist_ok=True)
    # 1) data + network + loss + checkpoint
    payload = train_sup.train("transformer", seed=2026, epochs=2, batch_size=8,
                              n_train=32, n_val=8, tag="smoke_T1", device="cuda",
                              out_dir=str(smoke))
    # 2) sampling + reward + one PPO update
    ppo = ppo_train.run_ppo("r2", str(smoke / "checkpoints" / "smoke_T1_best.pt"),
                            tag="smoke_R2", iterations=1, batch=8, ks=(6, 12),
                            seed=2026, device="cuda", eval_every=1, smoke=True,
                            n_val=8, out_dir=str(smoke))
    # 3) save/reload equivalence
    model, ckpt = mc.model_from_checkpoint("transformer", smoke / "checkpoints" / "smoke_T1_best.pt", "cpu")
    model2, _ = mc.model_from_checkpoint("transformer", smoke / "checkpoints" / "smoke_T1_best.pt", "cpu")
    model.eval()
    model2.eval()
    meta, p, d, g = mc.split_rows("val")
    mask, _ = pr.plan("val", 0, 12)
    q = np.where(mask[:8], -1, p[:8])
    with torch.no_grad():
        a = model(torch.as_tensor(q), torch.as_tensor(d[:8]), torch.as_tensor(g[:8]))
        b = model2(torch.as_tensor(q), torch.as_tensor(d[:8]), torch.as_tensor(g[:8]))
    reload_max = float((a - b).abs().max().item())
    # 4) greedy sampling and reward on eight validation songs
    vals = []
    for k in (12, 21):
        m, order = pr.plan("val", 0, k)
        y, _ = mc.stepwise(model, p[:8], d[:8], g[:8], m[:8], order[:8], group=3, greedy=True)
        comp = mc.reward_components(p[:8], y, m[:8])
        vals.append({"k": k, **{key: float(np.mean(comp[key])) for key in ("P", "C", "I", "R")}})
    # 5) one WAV
    m, order = pr.plan("val", 0, 12)
    y, _ = mc.stepwise(model, p[:8], d[:8], g[:8], m[:8], order[:8], group=3, greedy=True)
    wavs = {}
    for name, seq in (("val_source", p[0]), ("val_gap", np.where(m[0], -1, p[0])), ("val_recon", y[0])):
        path = smoke / f"smoke_{name}.wav"
        mc.write_wav(path, seq, d[0], g[0])
        wavs[name] = str(path)
    summary = {
        "status": "PASS",
        "n_train": 32, "n_val": 8, "epochs": 2, "ppo_iterations": 1,
        "params": mc.count_parameters(model),
        "train_history": payload["history"],
        "ppo_history": ppo["history"],
        "reload_logit_max_abs_diff": reload_max,
        "validation_rewards": vals,
        "audio": wavs,
    }
    mc.write_json(smoke / "smoke_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
