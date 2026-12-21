"""P0 regression: PPO history is continuous across resume and RNG state round-trips."""
from __future__ import annotations

import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mirage_core as mc
import ppo_train


def main():
    # RNG state round trip
    mc.seed_everything(123)
    state = mc.rng_state()
    a = (random.random(), float(np.random.rand()), torch.rand(4).numpy())
    mc.set_rng_state(state)
    b = (random.random(), float(np.random.rand()), torch.rand(4).numpy())
    assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])

    # Use the already-writable smoke/checkpoints and smoke/results directories;
    # the sandbox did not allow creating a fresh nested directory here.
    tmp = Path(__file__).resolve().parents[1] / "smoke"
    tag = "resume_test"
    try:
        init = mc.CKPT_DIR / "T1_seed2026_lr5e-3_best.pt"
        ppo_train.run_ppo("r2", init, tag=tag, iterations=2, batch=8,
                          device="cpu", eval_every=1, n_val=8, out_dir=tmp)
        final = ppo_train.run_ppo("r2", init, tag=tag, iterations=4, batch=8,
                                  device="cpu", eval_every=1, n_val=8, out_dir=tmp,
                                  resume=True)
        iterations = [row["iteration"] for row in final["history"]]
        assert iterations == [0, 1, 2, 3, 4], iterations
        last = mc.load_checkpoint(tmp / "checkpoints" / f"{tag}_last.pt", "cpu")
        assert last["iteration"] == 4 and last["history"][-1]["iteration"] == 4
        assert {"python", "numpy", "torch", "cuda"} <= set(last["rng"].keys())
        print("PASS: resume history [0..4], last contains current iteration, RNG state present")
    finally:
        for sub in ("checkpoints", "results"):
            for path in (tmp / sub).glob(tag + "*"):
                path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
