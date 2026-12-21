"""Shared data, models, decoding, reward and audio code for MIRAGE_v2.

Only reads the V1 data and, for the explicit C0 equivalence check, the frozen
V1 model.  It never imports V1 training or evidence scripts.
"""
from __future__ import annotations

import io
import json
import math
import random
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import protocol as pr

ROOT = Path(__file__).resolve().parent
V1 = ROOT.parent / "MelodyLab"
LOG_DIR = ROOT / "logs"
RESULT_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"
SMOKE_DIR = ROOT / "smoke"
AUDIO_DIR = ROOT / "audio"
KS = pr.KS
KS_SMOKE = (3, 12, 21)

for _d in (LOG_DIR, RESULT_DIR, CKPT_DIR, SMOKE_DIR, AUDIO_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    """Complete RNG state for exact resume of Python/NumPy/PyTorch sampling."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def resolve_device(preference: str = "auto"):
    if preference == "cpu":
        return torch.device("cpu")
    if preference in ("cuda", "auto") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_rows():
    rows = [json.loads(line) for line in (V1 / "data/samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def split_rows(split: str):
    assert split in ("train", "val", "test")
    rows = load_rows()
    selected = [(line_no, row) for line_no, row in enumerate(rows, 1) if row["split"] == split]
    ids, p, d, g = pr.dataset(split)
    assert len(selected) == len(ids)
    meta = []
    for (line_no, row), expected_id in zip(selected, ids):
        assert row["id"] == expected_id
        meta.append({"line": line_no, "id": row["id"], "name": row["name"], "split": split})
    return meta, p, d, g


def as_tensors(p, d, g, device):
    return (torch.as_tensor(np.asarray(p, dtype=np.int64), device=device),
            torch.as_tensor(np.asarray(d, dtype=np.int64), device=device),
            torch.as_tensor(np.asarray(g, dtype=np.int64), device=device))


def pitch_class_index(p):
    """0..35 for MIDI 48..83 and 36 for an unknown note."""
    mask = p < 0
    return torch.where(mask, torch.full_like(p, 36), p - 48).long()


def scalar_features(p, d, g, scaling="v2"):
    mask = (p < 0).float()
    if scaling == "v1":
        dq = d.clamp(max=8).float() / 8.0
        gq = g.clamp(max=8).float() / 8.0
    elif scaling == "v2":
        # Preserve the original duration/rest range.  The empirical maxima are
        # 31 and 36 sixteenth notes in this corpus.
        dq = d.float() / 36.0
        gq = g.float() / 36.0
    else:
        raise ValueError(scaling)
    ratio = mask.mean(1, keepdim=True).expand(-1, d.shape[1]).unsqueeze(-1)
    return dq.unsqueeze(-1), gq.unsqueeze(-1), ratio


class CNN(nn.Module):
    """40-input, 64-hidden, kernels 5/5/3.  ``scaling`` selects V1 or V2 inputs."""

    def __init__(self, scaling="v2"):
        super().__init__()
        self.scaling = scaling
        self.value_dim = 64
        self.net = nn.Sequential(
            nn.Conv1d(40, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 36, 3, padding=1),
        )

    def encode(self, p, d, g):
        idx = pitch_class_index(p)
        x = F.one_hot(idx, 37).float()
        dq, gq, ratio = scalar_features(p, d, g, self.scaling)
        x = torch.cat([x, dq, gq, ratio], dim=-1).transpose(1, 2)
        h = self.net[:4](x).transpose(1, 2)
        return h

    def forward_with_features(self, p, d, g):
        idx = pitch_class_index(p)
        x = F.one_hot(idx, 37).float()
        dq, gq, ratio = scalar_features(p, d, g, self.scaling)
        x = torch.cat([x, dq, gq, ratio], dim=-1).transpose(1, 2)
        feat = self.net[:4](x)
        logits = self.net[4:](feat).transpose(1, 2)
        return logits, feat.transpose(1, 2)

    def forward(self, p, d, g):
        return self.forward_with_features(p, d, g)[0]


class TransformerDenoiser(nn.Module):
    """Bidirectional encoder, d_model=48, 4 heads, 2 layers, FFN=96."""

    def __init__(self, d_model=48, nhead=4, layers=2, ffn=96, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.value_dim = d_model
        self.pitch = nn.Embedding(37, d_model)
        self.position = nn.Embedding(24, d_model)
        self.duration = nn.Linear(1, d_model)
        self.gap = nn.Linear(1, d_model)
        self.ratio = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, 36)

    def encode(self, p, d, g):
        idx = pitch_class_index(p)
        dq, gq, ratio = scalar_features(p, d, g, "v2")
        pos = torch.arange(p.shape[1], device=p.device).unsqueeze(0).expand(p.shape[0], -1)
        x = (self.pitch(idx) + self.position(pos) +
             self.duration(dq) + self.gap(gq) + self.ratio(ratio))
        x = self.encoder(self.drop(x))
        return x

    def forward_with_features(self, p, d, g):
        h = self.encode(p, d, g)
        return self.out(h), h

    def forward(self, p, d, g):
        return self.forward_with_features(p, d, g)[0]


class ValueHead(nn.Module):
    """State value over public context, computed from detached encoder features."""

    def __init__(self, d_model=48):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(d_model, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, hidden):
        return self.head(hidden.mean(dim=1)).squeeze(-1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_c0(device):
    model = CNN(scaling="v1")
    z = np.load(V1 / "model.npz")
    state = {
        "net.0.weight": torch.from_numpy(z["w0"]), "net.0.bias": torch.from_numpy(z["w1"]),
        "net.2.weight": torch.from_numpy(z["w2"]), "net.2.bias": torch.from_numpy(z["w3"]),
        "net.4.weight": torch.from_numpy(z["w4"]), "net.4.bias": torch.from_numpy(z["w5"]),
    }
    model.load_state_dict(state)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def save_checkpoint(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def model_from_checkpoint(name: str, path: Path, device):
    ckpt = load_checkpoint(path, "cpu")
    if name == "cnn":
        model = CNN(scaling=ckpt.get("scaling", "v2"))
    elif name == "transformer":
        model = TransformerDenoiser(dropout=ckpt.get("dropout", 0.1))
    else:
        raise ValueError(name)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    return model, ckpt


def epoch_masks(n: int, epoch: int, base_seed: int = 2026):
    """Shared training masks for every architecture and seed."""
    rng = np.random.default_rng(base_seed + epoch * 997)
    t = rng.integers(1, 9, size=n)
    rank = rng.random((n, 24)).argsort(1).argsort(1)
    mask = rank < (3 * t)[:, None]
    return mask, t


def epoch_order(n: int, epoch: int, base_seed: int = 2026):
    return np.random.default_rng(base_seed + 100_000 + epoch).permutation(n)


def eval_task(split: str, trial: int, k: int, block: bool = False):
    mask, order = pr.plan(split, trial, k, block=block)
    return mask, order


def task_uniforms(split: str, trial: int, k: int, block: bool = False, n: int | None = None):
    seed = 50_000 + (0 if split == "test" else 10_000) + trial * 100 + k + (50 if block else 0)
    shape = (124 if n is None else n, 24)
    return np.random.default_rng(seed).random(shape)


def noise_prefix(seed: int, iteration: int, n: int, ks=(6, 12, 18, 21)):
    """Sampling task stream for PPO, shared by algorithms but not trajectories."""
    rng = np.random.default_rng(seed + iteration * 1009)
    idx = rng.choice(1001, size=n, replace=False)
    k = rng.choice(list(ks), size=n)
    max_k = int(max(ks))
    mask = np.zeros((n, 24), dtype=bool)
    order = np.zeros((n, max_k), dtype=np.int64)
    for i in range(n):
        perm = rng.permutation(24)
        order[i, :k[i]] = perm[:k[i]]
        order[i, k[i]:] = perm[:1]
        mask[i, order[i, :k[i]]] = True
    return idx, mask, k, order


def completion_to_tensor(mask, p, d, g, device):
    return as_tensors(np.where(mask, -1, p), d, g, device)


def masked_ce(logits, target, mask):
    mask = mask.bool()
    if not mask.any():
        return logits.sum() * 0
    return F.cross_entropy(logits[mask], target[mask].long())


def gather_logits(logits, positions):
    """logits [B,24,36], positions [B,G] -> [B,G,36]."""
    return logits.gather(1, positions.unsqueeze(-1).expand(-1, -1, 36))


def logprob_of_actions(logits, positions, actions):
    selected = gather_logits(logits, positions)
    logp = F.log_softmax(selected, dim=-1)
    gather = actions.unsqueeze(-1)
    return selected, logp.gather(-1, gather).squeeze(-1)


def sample_from_logits(logits, positions, uniforms=None, temperature=1.0):
    selected = gather_logits(logits, positions)
    probs = F.softmax(selected / temperature, dim=-1)
    if uniforms is None:
        return torch.multinomial(probs.reshape(-1, 36), 1).reshape(positions.shape)
    u = torch.as_tensor(uniforms, device=logits.device, dtype=probs.dtype)
    u = u.gather(1, positions)
    cdf = probs.cumsum(-1)
    return (cdf <= u.unsqueeze(-1)).sum(-1).clamp(0, 35)


def fill_positions(p, positions, actions, active=None):
    filled = p.clone()
    filled.scatter_(1, positions, actions)
    if active is None:
        return filled
    return torch.where(active[:, None], filled, p)


def one_shot(model, p, d, g, mask, order, greedy=True, uniforms=None, temperature=1.0):
    p = p.copy()
    p[mask] = -1
    p_t, d_t, g_t = as_tensors(p, d, g, next(model.parameters()).device)
    order_t = torch.as_tensor(order, device=p_t.device)
    with torch.no_grad():
        logits = model(p_t, d_t, g_t)
        if greedy:
            actions = gather_logits(logits, order_t).argmax(-1)
        else:
            actions = sample_from_logits(logits, order_t, uniforms=uniforms, temperature=temperature)
        y = fill_positions(p_t, order_t, actions + 48)
    return y.cpu().numpy()


def stepwise(model, p, d, g, mask, order, group=3, greedy=True, uniforms=None, temperature=1.0, trace=None):
    p = p.copy()
    p[mask] = -1
    p_t, d_t, g_t = as_tensors(p, d, g, next(model.parameters()).device)
    k = order.shape[1]
    for start in range(0, k, group):
        positions = order[:, start:start + group]
        with torch.no_grad():
            logits = model(p_t, d_t, g_t)
            if greedy:
                actions = gather_logits(logits, torch.as_tensor(positions, device=p_t.device)).argmax(-1)
            else:
                actions = sample_from_logits(logits, torch.as_tensor(positions, device=p_t.device),
                                             uniforms=uniforms, temperature=temperature)
            p_t = p_t.scatter(1, torch.as_tensor(positions, device=p_t.device), actions + 48)
            if trace is not None:
                trace.append({"positions": positions.copy(), "actions": (actions.cpu().numpy() + 48).astype(int)})
    return p_t.cpu().numpy(), trace


def generate(model, d, g, mask, order, greedy=False, uniforms=None, temperature=1.0, group=3, trace=None):
    p = np.where(mask, -1, 0)
    return stepwise(model, p, d, g, mask, order, group=group, greedy=greedy,
                    uniforms=uniforms, temperature=temperature, trace=trace)


def reward_components(p, y, mask):
    """Per-song P, C, I and the scalar terminal reward."""
    c = pr.counts(p, y, mask)
    P = np.divide(c["hit"], c["total"], out=np.zeros(len(p), dtype=float), where=c["total"] > 0)
    C = np.divide(c["right"], c["edges"], out=np.zeros(len(p), dtype=float), where=c["edges"] > 0)
    I = np.zeros(len(p), dtype=float)
    for i in range(len(p)):
        edge = mask[i, 1:] | mask[i, :-1]
        if not edge.any():
            I[i] = 1.0
            continue
        a = np.clip(np.diff(p[i].astype(int)), -12, 12)[edge]
        b = np.clip(np.diff(y[i].astype(int)), -12, 12)[edge]
        ha = np.bincount(a + 12, minlength=25).astype(float)
        hb = np.bincount(b + 12, minlength=25).astype(float)
        ha /= ha.sum()
        hb /= hb.sum()
        I[i] = 1.0 - 0.5 * np.abs(ha - hb).sum()
    R = 0.45 * P + 0.40 * C + 0.15 * I
    return {"P": P, "C": C, "I": I, "R": R}


def masked_metrics(p, y, mask):
    c = pr.counts(p, y, mask)
    return {
        "hit": int(c["hit"].sum()), "total": int(c["total"].sum()),
        "right": int(c["right"].sum()), "edges": int(c["edges"].sum()),
        "err": int(c["err"].sum()),
        "pairs": int(c["pairs"].sum()), "both_right": int(c["both_right"].sum()),
        "repeat": int(c["repeat"].sum()), "ref_repeat": int(c["ref_repeat"].sum()),
    }


def synthesize_audio(p, d, g, bpm=108, rate=22050):
    unit = rate * 60 / bpm / 4
    parts = []
    for x, n, r in zip(p, d, g):
        if r:
            parts.append(np.zeros(round(unit * r)))
        t = np.arange(round(unit * n)) / rate
        if x < 0:
            parts.append(np.zeros_like(t))
            continue
        a = 2 * np.pi * 440 * 2 ** ((float(x) - 69) / 12) * t
        env = np.minimum(1, t / .008) * np.minimum(1, (t[-1] - t) / .045) * np.exp(-1.25 * t)
        parts.append(env * (np.sin(a) + .30 * np.sin(2 * a) + .11 * np.sin(3 * a)))
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes((np.concatenate(parts) * 17000).astype("<i2").tobytes())
    return f.getvalue()


def write_wav(path: Path, p, d, g, bpm=108):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(synthesize_audio(p, d, g, bpm=bpm))


def write_midi(path: Path, p, d, g, bpm=108):
    import struct
    def vl(n):
        z = [int(n) & 127]
        n = int(n) >> 7
        while n:
            z.insert(0, (n & 127) | 128)
            n >>= 7
        return bytes(z)
    tr = b"\x00\xff\x51\x03" + round(60000000 / bpm).to_bytes(3, "big")
    rest = 0
    for x, n, r in zip(p, d, g):
        rest += int(r) * 120
        if x < 0:
            rest += int(n) * 120
            continue
        tr += vl(rest) + bytes([144, int(x), 80]) + vl(int(n) * 120) + bytes([128, int(x), 0])
        rest = 0
    tr += vl(rest) + b"\xff\x2f\x00"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(tr)) + tr)


def load_or_none(path: Path):
    if Path(path).exists():
        return load_checkpoint(Path(path), "cpu")
    return None
