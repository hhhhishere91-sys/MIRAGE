"""PPO finetuning for MIRAGE: R1 single-note and R2 three-note denoising."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import protocol as pr
import mirage_core as mc


class PolicyValue(nn.Module):
    def __init__(self, denoiser: nn.Module):
        super().__init__()
        self.denoiser = denoiser
        self.value = mc.ValueHead(getattr(denoiser, "value_dim", getattr(denoiser, "d_model", 48)))

    def actor(self, p, d, g):
        if hasattr(self.denoiser, "forward_with_features"):
            return self.denoiser.forward_with_features(p, d, g)
        h = self.denoiser.encode(p, d, g)
        return self.denoiser.out(h), h

    def critic(self, h):
        return self.value(h.detach())


def disable_dropout(module):
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if isinstance(m, nn.TransformerEncoderLayer):
            for name in ("dropout", "activation_dropout"):
                value = getattr(m, name, None)
                if isinstance(value, nn.Dropout):
                    value.p = 0.0
                elif isinstance(value, (int, float)):
                    setattr(m, name, 0.0)


def make_policy(init_ckpt, device):
    raw = mc.load_checkpoint(Path(init_ckpt), "cpu")
    kind = raw.get("model_name", "transformer")
    denoiser, ckpt = mc.model_from_checkpoint(kind, Path(init_ckpt), device)
    disable_dropout(denoiser)
    policy = PolicyValue(denoiser).to(device)
    return policy, ckpt


def load_policy_checkpoint(path, device, kind="transformer"):
    """Load either a supervised checkpoint (model) or a PPO checkpoint (policy)."""
    raw = mc.load_checkpoint(Path(path), "cpu")
    if "policy" in raw:
        if kind == "cnn":
            denoiser = mc.CNN(scaling="v2")
        else:
            denoiser = mc.TransformerDenoiser(dropout=0.0)
        policy = PolicyValue(denoiser)
        policy.load_state_dict(raw["policy"])
    else:
        denoiser, _ = mc.model_from_checkpoint(kind, Path(path), device)
        policy = PolicyValue(denoiser)
    disable_dropout(policy.denoiser)
    return policy.to(device).eval()


def make_reference(policy, device):
    ref = copy.deepcopy(policy.denoiser).to(device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def training_reward(comp, mode):
    """Reward used for PPO training.  Validation always uses the full R."""
    if mode == "p":
        return comp["P"]
    if mode == "pc":
        return (0.45 * comp["P"] + 0.40 * comp["C"]) / 0.85
    if mode == "full":
        return comp["R"]
    raise ValueError(mode)


def rollout(policy, p_np, d_np, g_np, masks, ks, orders, group, device,
            gamma=1.0, gae_lambda=0.95, temperature=1.0, reward_mode="full"):
    """One on-policy rollout.  Returns flattened decisions and GAE targets."""
    B = len(p_np)
    policy.eval()
    p_orig = torch.as_tensor(p_np, dtype=torch.long, device=device)
    d_t = torch.as_tensor(d_np, dtype=torch.long, device=device)
    g_t = torch.as_tensor(g_np, dtype=torch.long, device=device)
    mask_t = torch.as_tensor(masks, dtype=torch.bool, device=device)
    ks = np.asarray(ks, dtype=int)
    group = int(group)
    steps = max(math.ceil(int(k) / group) for k in ks)
    p_t = torch.where(mask_t, torch.full_like(p_orig, -1), p_orig)
    orders_t = torch.as_tensor(orders, dtype=torch.long, device=device)

    p_before, pos_all, act_all, logp_all, val_all, active_all = [], [], [], [], [], []
    d_all, g_all = [], []
    forward_calls = 0
    for s in range(steps):
        active = torch.as_tensor(ks > s * group, device=device)
        before = int((p_t < 0).sum().item())
        with torch.no_grad():
            logits, h = policy.actor(p_t, d_t, g_t)
            logits = logits / temperature
            positions = orders_t[:, s * group:(s + 1) * group]
            selected = mc.gather_logits(logits, positions)
            probs = F.softmax(selected, dim=-1)
            actions = torch.multinomial(probs.reshape(-1, 36), 1).reshape(positions.shape)
            logp = F.log_softmax(selected, dim=-1).gather(
                -1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
            value = policy.critic(h)
            forward_calls += 1
        p_before.append(p_t.detach().cpu())
        pos_all.append(positions.detach().cpu())
        act_all.append(actions.detach().cpu())
        logp_all.append(logp.detach().cpu())
        val_all.append(value.detach().cpu())
        active_all.append(active.detach().cpu())
        d_all.append(d_t.detach().cpu())
        g_all.append(g_t.detach().cpu())
        p_t = mc.fill_positions(p_t, positions, actions + 48, active)
        after = int((p_t < 0).sum().item())
        assert after == before - int(active.sum().item()) * group, "mask is not monotone"

    y_np = p_t.detach().cpu().numpy()
    assert (y_np >= 48).all(), "not all masked notes were filled"
    assert np.array_equal(y_np[~masks], p_np[~masks]), "visible note changed"
    comp = mc.reward_components(p_np, y_np, masks)
    train_r = training_reward(comp, reward_mode)

    p_before = torch.stack(p_before)  # [S,B,24]
    pos_all = torch.stack(pos_all)    # [S,B,G]
    act_all = torch.stack(act_all)
    logp_all = torch.stack(logp_all)  # [S,B]
    val_all = torch.stack(val_all)
    active_all = torch.stack(active_all)
    d_all = torch.stack(d_all)
    g_all = torch.stack(g_all)
    S = p_before.shape[0]

    adv_all = torch.zeros((S, B), dtype=torch.float32)
    ret_all = torch.zeros((S, B), dtype=torch.float32)
    for i in range(B):
        T = int(active_all[:, i].sum().item())
        vals = val_all[:T, i].numpy()
        adv = np.zeros(T, dtype=np.float32)
        last = 0.0
        for t in range(T - 1, -1, -1):
            r = float(train_r[i]) if t == T - 1 else 0.0
            next_v = float(vals[t + 1]) if t + 1 < T else 0.0
            delta = r + gamma * next_v - float(vals[t])
            last = delta + gamma * gae_lambda * last
            adv[t] = last
        adv_all[:T, i] = torch.from_numpy(adv)
        ret_all[:T, i] = torch.from_numpy(adv + vals)

    active_flat = active_all.bool()
    flat = {
        "states": p_before[active_flat].long(),
        "positions": pos_all[active_flat].long(),
        "actions": act_all[active_flat].long(),
        "old_logp": logp_all[active_flat].float(),
        "values": val_all[active_flat].float(),
        "advantages": adv_all[active_flat].float(),
        "returns": ret_all[active_flat].float(),
        "d": d_all[active_flat].long(),
        "g": g_all[active_flat].long(),
    }
    return flat, comp, {"forward_calls": forward_calls, "steps": steps,
                        "decisions": int(active_flat.sum()), "trajectories": B,
                        "train_reward_mean": float(train_r.mean())}


def policy_logp(policy, states, positions, d, g):
    logits, h = policy.actor(states, d, g)
    selected = mc.gather_logits(logits, positions)
    return selected, h


def ppo_update(policy, reference, old_denoiser, flat, opt, cfg, device,
               tag="PPO", iteration=0):
    states = flat["states"].to(device)
    positions = flat["positions"].to(device)
    actions = flat["actions"].to(device)
    old_logp = flat["old_logp"].to(device)
    returns = flat["returns"].to(device)
    adv = flat["advantages"].to(device)
    d = flat["d"].to(device)
    g = flat["g"].to(device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    # Recompute the old-policy log probability before any parameter update.
    with torch.no_grad():
        old_selected = mc.gather_logits(old_denoiser(states, d, g), positions)
        old_replay = F.log_softmax(old_selected, -1).gather(
            -1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
    ratio_replay = float((old_replay - old_logp).abs().max().item())

    actor_before = next(policy.denoiser.parameters()).detach().clone()
    forward_calls = 0
    stats = []
    for epoch in range(cfg["epochs"]):
        order = torch.randperm(len(states))
        for start in range(0, len(states), cfg["minibatch"]):
            ix = order[start:start + cfg["minibatch"]]
            logits, h = policy.actor(states[ix], d[ix], g[ix])
            selected = mc.gather_logits(logits, positions[ix])
            logp = F.log_softmax(selected, -1).gather(
                -1, actions[ix].unsqueeze(-1)).squeeze(-1).sum(-1)
            value = policy.critic(h)
            with torch.no_grad():
                ref_logits = reference(states[ix], d[ix], g[ix])
                ref_selected = mc.gather_logits(ref_logits, positions[ix])
                ref_logp = F.log_softmax(ref_selected, -1)
            current_logp = F.log_softmax(selected, -1)
            current_prob = current_logp.exp()
            # Policy ratio/clip is per decision (joint log-prob sum above).
            # Reference KL and entropy are per token; otherwise R2's 3-token
            # decisions would be regularized three times as strongly as R1's.
            ref_kl = (current_prob * (current_logp - ref_logp)).sum(-1).mean()
            entropy = -(current_prob * current_logp).sum(-1)
            ratio = torch.exp(logp - old_logp[ix])
            surr = torch.min(
                ratio * adv[ix],
                torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv[ix],
            ).mean()
            policy_loss = -surr
            value_loss = 0.5 * ((value - returns[ix]) ** 2).mean()
            loss = (policy_loss + cfg["value_coef"] * value_loss
                    - cfg["entropy_coef"] * entropy.mean()
                    + cfg["kl_coef"] * ref_kl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])
            opt.step()
            forward_calls += 1
            stats.append({
                "policy_loss": float(policy_loss.item()),
                "value_loss": float(value_loss.item()),
                "entropy": float(entropy.mean().item()),
                "approx_kl": float((old_logp[ix] - logp).mean().item()),
                "ref_kl": float(ref_kl.item()),
                "clip_fraction": float(((ratio - 1).abs() > cfg["clip"]).float().mean().item()),
                "grad_norm": float(grad.detach().item() if torch.is_tensor(grad) else grad),
                "ratio_max": float(ratio.max().item()),
            })
    actor_after = next(policy.denoiser.parameters()).detach().clone()
    changed = float((actor_after - actor_before).abs().max().item())
    agg = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    agg.update({
        "ratio_replay_max_abs_diff": ratio_replay,
        "actor_param_max_change": changed,
        "update_steps": len(stats),
        "forward_calls": forward_calls,
        "param_nonzero_gradient": bool(torch.isfinite(actor_after).all()),
        "advantage_mean": float(adv.mean().item()),
        "advantage_std": float(adv.std(unbiased=False).item()),
    })
    return agg


def validate_policy(policy, group, device, ks=(6, 12, 18, 21), n=None):
    policy.eval()
    meta, p, d, g = mc.split_rows("val")
    if n is not None:
        p, d, g = p[:n], d[:n], g[:n]
    parts = []
    for k in ks:
        mask, order = pr.plan("val", 0, k)
        if n is not None:
            mask, order = mask[:n], order[:n]
        y, _ = mc.stepwise(policy.denoiser, p, d, g, mask, order, group=group, greedy=True)
        parts.append(mc.reward_components(p, y, mask))
    out = {}
    for key in ("P", "C", "I", "R"):
        out[key] = float(np.mean([np.mean(x[key]) for x in parts]))
    return out


def run_ppo(method, init_ckpt, tag=None, iterations=40, batch=128, group=None,
            seed=2026, device="cuda", ks=(6, 12, 18, 21), eval_every=5,
            resume=False, smoke=False, n_val=None, out_dir=None, reward_mode="full"):
    ckpt_dir = Path(out_dir) / "checkpoints" if out_dir else mc.CKPT_DIR
    result_dir = Path(out_dir) / "results" if out_dir else mc.RESULT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    cfg = mc.load_config()["ppo"]
    if smoke:
        cfg = dict(cfg)
        cfg["iterations"] = iterations
        cfg["rollout"] = batch
    group = int(group if group is not None else (1 if method == "r1" else 3))
    tag = tag or f"{method.upper()}_seed{seed}" + ("_smoke" if smoke else "")
    device = mc.resolve_device(device)
    mc.seed_everything(seed)
    policy, init = make_policy(init_ckpt, device)
    opt = torch.optim.AdamW([
        {"params": policy.denoiser.parameters(), "lr": cfg["actor_lr"]},
        {"params": policy.value.parameters(), "lr": cfg["critic_lr"]},
    ], weight_decay=0.0)
    reference = make_reference(policy, device)
    ref_path = ckpt_dir / f"{tag}_ref.pt"
    if resume and ref_path.exists():
        reference.load_state_dict(mc.load_checkpoint(ref_path, "cpu")["model"])
    else:
        torch.save({"model": reference.state_dict()}, ref_path)
    history = []
    best = float("-inf")
    best_iter = 0
    start_iter = 1
    first_run = True
    if resume:
        last = ckpt_dir / f"{tag}_last.pt"
        if last.exists():
            ck = mc.load_checkpoint(last, "cpu")
            policy.load_state_dict(ck["policy"])
            opt.load_state_dict(ck["optimizer"])
            history = ck.get("history", [])
            best = ck["best_val"]
            best_iter = ck["best_iter"]
            start_iter = ck["iteration"] + 1
            mc.set_rng_state(ck.get("rng"))
            first_run = False
            print(f"resumed {tag} at iteration {start_iter}", flush=True)
    if first_run:
        val0 = validate_policy(policy, group, device, n=n_val)
        history.append({"iteration": 0, "val": val0, "training": None})
        if val0["R"] > best:
            best, best_iter = val0["R"], 0
            torch.save({"policy": policy.state_dict(), "iteration": 0,
                        "best_val": best, "group": group}, ckpt_dir / f"{tag}_best.pt")
        torch.save({"policy": policy.state_dict(), "iteration": 0,
                    "best_val": best, "group": group}, ckpt_dir / f"{tag}_init.pt")
        print(json.dumps({"iteration": 0, "val": val0, "best_val": best}, ensure_ascii=False), flush=True)

    train_meta, p_train, d_train, g_train = mc.split_rows("train")
    for iteration in range(start_iter, iterations + 1):
        t0 = time.perf_counter()
        idx, masks, kk, orders = mc.noise_prefix(seed, iteration, batch, ks=ks)
        p_np, d_np, g_np = p_train[idx], d_train[idx], g_train[idx]
        # Keep the old-policy snapshot separate from the frozen reference.
        old_denoiser = copy.deepcopy(policy.denoiser).to(device).eval()
        for p in old_denoiser.parameters():
            p.requires_grad_(False)
        flat, comp, ro = rollout(policy, p_np, d_np, g_np, masks, kk, orders,
                                 group, device, gamma=cfg["gamma"],
                                 gae_lambda=cfg["gae_lambda"],
                                 temperature=cfg["temperature"], reward_mode=reward_mode)
        torch.save({"model": old_denoiser.state_dict(), "iteration": iteration},
                   ckpt_dir / f"{tag}_old.pt")
        upd = ppo_update(policy, reference, old_denoiser, flat, opt, cfg, device,
                         tag=tag, iteration=iteration)
        elapsed = time.perf_counter() - t0
        record = {
            "iteration": iteration, "reward_mode": reward_mode,
            "reward": {key: float(np.mean(comp[key])) for key in ("P", "C", "I", "R")},
            "rollout": ro, "update": upd, "seconds": elapsed,
            "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if device.type == "cuda" else None,
        }
        if iteration % eval_every == 0 or iteration == iterations:
            record["val"] = validate_policy(policy, group, device, n=n_val)
        if "val" in record and record["val"]["R"] > best:
            best, best_iter = record["val"]["R"], iteration
            torch.save({"policy": policy.state_dict(), "iteration": iteration,
                        "best_val": best, "group": group}, ckpt_dir / f"{tag}_best.pt")
        history.append(record)
        # Keep the last checkpoint and the run history in exactly the same
        # state: append first, then persist both (including RNG state).
        torch.save({"policy": policy.state_dict(), "optimizer": opt.state_dict(),
                    "iteration": iteration, "best_val": best, "best_iter": best_iter,
                    "group": group, "history": history, "rng": mc.rng_state()},
                   ckpt_dir / f"{tag}_last.pt")
        mc.write_json(result_dir / f"{tag}_history.json", {"history": history, "best_val": best, "best_iter": best_iter})
        print(json.dumps(record, ensure_ascii=False), flush=True)
    final = {"tag": tag, "method": method, "group": group, "iterations": iterations,
             "reward_mode": reward_mode, "best_val": best, "best_iter": best_iter, "history": history}
    mc.write_json(result_dir / f"{tag}_final.json", final)
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("r1", "r2"), required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--iterations", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--group", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--reward_mode", choices=("p", "pc", "full"), default="full")
    args = ap.parse_args()
    run_ppo(args.method, args.init, args.tag, args.iterations, args.batch, args.group,
            args.seed, args.device, eval_every=args.eval_every, resume=args.resume,
            smoke=args.smoke, n_val=args.n_val, out_dir=args.out_dir, reward_mode=args.reward_mode)


if __name__ == "__main__":
    main()
