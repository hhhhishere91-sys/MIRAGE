"""P0 regression: R4 history is continuous across resume and carries RNG state."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mirage_core as mc
import dppo_train


def main():
    tmp = Path(__file__).resolve().parents[1] / "smoke"
    tag = "resume_test_r4"
    try:
        init = mc.CKPT_DIR / "T1_seed2026_lr5e-3_best.pt"
        dppo_train.run("r4", init, tag, iterations=1, batch=4, device="cpu",
                       eval_every=1, n_val=4, out_dir=tmp)
        final = dppo_train.run("r4", init, tag, iterations=2, batch=4, device="cpu",
                               eval_every=1, n_val=4, out_dir=tmp, resume=True)
        iterations = [row["iteration"] for row in final["history"]]
        assert iterations == [0, 1, 2], iterations
        last = mc.load_checkpoint(tmp / "checkpoints" / f"{tag}_last.pt", "cpu")
        assert last["iteration"] == 2 and last["history"][-1]["iteration"] == 2
        assert {"python", "numpy", "torch", "cuda"} <= set(last["rng"].keys())
        print("PASS: DPPO resume history [0..2], last contains current iteration, RNG state present")
    finally:
        for sub in ("checkpoints", "results"):
            for path in (tmp / sub).glob(tag + "*"):
                path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
