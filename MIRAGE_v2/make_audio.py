"""Generate main audio examples for the first test melody."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import protocol as pr
import mirage_core as mc
import ppo_train


def load_ppo(path, device):
    ck = mc.load_checkpoint(path, "cpu")
    policy = ppo_train.PolicyValue(mc.TransformerDenoiser(dropout=0.0))
    policy.load_state_dict(ck["policy"])
    ppo_train.disable_dropout(policy.denoiser)
    policy.to(device).eval()
    return policy.denoiser


def main():
    device = mc.resolve_device("cuda")
    meta, p, d, g = mc.split_rows("test")
    example = 0
    source = p[example]
    seqs = {"source": source}
    paths = {}
    m12, o12 = pr.plan("test", 0, 12)
    m21, o21 = pr.plan("test", 0, 21)
    seqs["gap12"] = np.where(m12[example], -1, source)
    seqs["gap21"] = np.where(m21[example], -1, source)
    models = {
        "C1": mc.model_from_checkpoint("cnn", mc.CKPT_DIR / "C1_seed2026_best.pt", device)[0].eval(),
        "T1": mc.model_from_checkpoint("transformer", mc.CKPT_DIR / "T1_seed2026_lr5e-3_best.pt", device)[0].eval(),
        "R2": load_ppo(mc.CKPT_DIR / "R2_seed2026_best.pt", device),
    }
    for k, mask, order in ((12, m12, o12), (21, m21, o21)):
        for name, model in models.items():
            y, _ = mc.stepwise(model, p[:1], d[:1], g[:1], mask[:1], order[:1], group=3, greedy=True)
            seqs[f"{name}_steps3_k{k}"] = y[0]
    # one-shot C1/T1 at k=12
    for name in ("C1", "T1"):
        y = mc.one_shot(models[name], p[:1], d[:1], g[:1], m12[:1], o12[:1], greedy=True)
        seqs[f"{name}_one_k12"] = y[0]
    # rhythm-only temperature-1 generation
    m24, o24 = pr.plan("test", 0, 24)
    u = mc.task_uniforms("test", 0, 24, n=1)
    y, trace = mc.stepwise(models["T1"], p[:1], d[:1], g[:1], m24[:1], o24[:1], group=3,
                           greedy=False, uniforms=u, temperature=1.0)
    seqs["generated_T1"] = y[0]
    for key, seq in seqs.items():
        wav = mc.AUDIO_DIR / f"{key}.wav"
        mid = mc.AUDIO_DIR / f"{key}.mid"
        mc.write_wav(wav, seq, d[example], g[example])
        mc.write_midi(mid, seq, d[example], g[example])
        paths[key] = {"wav": str(wav), "mid": str(mid)}
    mc.write_json(mc.AUDIO_DIR / "manifest.json", {
        "example": meta[example], "k12_order": o12[example].tolist(), "k21_order": o21[example].tolist(),
        "note": "WAV/MIDI use fixed tempo 108 BPM; missing MIDI/WAV entries are silence. R2 uses its best validation checkpoint.",
        "audio": paths, "sequences": {k: [int(x) for x in v] for k, v in seqs.items()},
    })
    print(json.dumps({"example": meta[example], "files": sorted(paths)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
