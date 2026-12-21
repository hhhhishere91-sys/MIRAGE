"""Two-level block PPO (R3) and matched direct block PPO (R4).

R3 treats three fixed eight-note blocks as outer decisions.  Outer values are
computed at block starts; unknown notes in a block are revealed by inner groups
of at most three, conditioned on earlier groups.  The inner group PPO objective
uses the standardized outer block advantage.  R4 submits the whole unknown part
of a block in one parallel action and clips that block-level joint ratio.
Only the terminal sequence reward is used for both methods.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import protocol as pr
import mirage_core as mc
from ppo_train import PolicyValue, make_policy, make_reference, disable_dropout


def rank_order(order, k):
    rank = np.full(24, 999, dtype=int)
    for r, pos in enumerate(order[:k]):
        rank[int(pos)] = r
    return rank


def blocks_for(mask, order, k):
    rank = rank_order(order, k)
    out = []
    for b in range(3):
        positions = [b * 8 + j for j in range(8) if mask[b * 8 + j]]
        if positions:
            out.append((b, sorted(positions, key=lambda x: rank[x])))
    return out


def sample_group(policy, p_t, d_t, g_t, positions, device):
    pos = torch.as_tensor(positions, dtype=torch.long, device=device).unsqueeze(0)
    logits, h = policy.actor(p_t, d_t, g_t)
    selected = mc.gather_logits(logits, pos)
    probs = F.softmax(selected, dim=-1)
    actions = torch.multinomial(probs.reshape(-1, 36), 1).reshape(pos.shape)
    logp = F.log_softmax(selected, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
    value = policy.critic(h)
    return actions, logp, value, h


def set_gae(outer, rewards, gamma=1.0, lam=0.95):
    by_song = {}
    for idx, rec in enumerate(outer):
        by_song.setdefault(rec["song"], []).append(idx)
    for song, ids in by_song.items():
        vals = np.array([outer[i]["value"] for i in ids], dtype=float)
        adv = np.zeros(len(ids), dtype=float)
        last = 0.0
        for t in range(len(ids) - 1, -1, -1):
            r = float(rewards[song]) if t == len(ids) - 1 else 0.0
            nv = float(vals[t + 1]) if t + 1 < len(ids) else 0.0
            delta = r + gamma * nv - vals[t]
            last = delta + gamma * lam * last
            adv[t] = last
        for t, i in enumerate(ids):
            outer[i]["adv"] = float(adv[t])
            outer[i]["ret"] = float(adv[t] + vals[t])
    return outer


def standardize(records):
    a = np.array([r["adv"] for r in records], dtype=float)
    if len(a) > 1 and a.std() > 0:
        a = (a - a.mean()) / (a.std() + 1e-8)
    for r, v in zip(records, a):
        r["adv"] = float(v)


def rollout(policy, p_np, d_np, g_np, masks, ks, orders, method, device):
    policy.eval()
    d_t = torch.as_tensor(d_np, dtype=torch.long, device=device)
    g_t = torch.as_tensor(g_np, dtype=torch.long, device=device)
    outer, inner = [], []
    rewards = {}
    multi_block, multi_step = 0, 0
    for si in range(len(p_np)):
        k = int(ks[si])
        blocks = blocks_for(masks[si], orders[si], k)
        p_t = torch.as_tensor(np.where(masks[si], -1, p_np[si]), dtype=torch.long, device=device)[None, :]
        nonempty = 0
        has_multi = False
        for b, positions in blocks:
            nonempty += 1
            if method == "r4":
                pos = torch.as_tensor(positions, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits, h = policy.actor(p_t, d_t[si:si + 1], g_t[si:si + 1])
                    selected = mc.gather_logits(logits, pos)
                    probs = F.softmax(selected, dim=-1)
                    actions = torch.multinomial(probs.reshape(-1, 36), 1).reshape(pos.shape)
                    logp = F.log_softmax(selected, dim=-1).gather(
                        -1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
                    value = policy.critic(h)
                outer.append({
                    "song": si, "block": b, "state": p_t[0].detach().cpu(),
                    "positions": positions, "actions": actions[0].detach().cpu().tolist(),
                    "logp": float(logp.item()), "value": float(value.item()),
                    "block_len": len(positions), "inner_steps": 1,
                    "d": d_np[si], "g": g_np[si],
                })
                p_t = p_t.scatter(1, pos, actions + 48)
                continue
            # R3: outer state is the block-start state; first inner group uses it.
            outer_value = None
            outer_state = p_t[0].detach().cpu().clone()
            block_logp = 0.0
            inner_steps = 0
            for start in range(0, len(positions), 3):
                group = positions[start:start + 3]
                with torch.no_grad():
                    actions, logp, value, _ = sample_group(policy, p_t, d_t[si:si + 1], g_t[si:si + 1], group, device)
                if outer_value is None:
                    outer_value = float(value.item())
                block_logp += float(logp.item())
                inner_steps += 1
                inner.append({
                    "song": si, "block": b, "state": p_t[0].detach().cpu(),
                    "positions": group, "actions": actions[0].detach().cpu().tolist(),
                    "logp": float(logp.item()), "d": d_np[si], "g": g_np[si],
                })
                p_t = p_t.scatter(1, torch.as_tensor(group, device=device).unsqueeze(0), actions + 48)
            if inner_steps > 1:
                has_multi = True
            outer.append({
                "song": si, "block": b, "state": outer_state,
                "value": outer_value, "logp": block_logp,
                "block_len": len(positions), "inner_steps": inner_steps,
                "d": d_np[si], "g": g_np[si],
            })
        if nonempty >= 2:
            multi_block += 1
        if has_multi:
            multi_step += 1
        y = p_t[0].detach().cpu().numpy()
        assert (y >= 48).all() and np.array_equal(y[~masks[si]], p_np[si][~masks[si]])
        comp = mc.reward_components(p_np[si:si + 1], y[None, :], masks[si:si + 1])
        rewards[si] = float(comp["R"][0])
    set_gae(outer, rewards, gamma=1.0, lam=0.95)
    standardize(outer)
    if method == "r4":
        actor = outer
    else:
        by_outer = {(r["song"], r["block"]): r for r in outer}
        for rec in inner:
            rec["adv"] = by_outer[(rec["song"], rec["block"])]["adv"]
        actor = inner
    # Outer block joint logprob recording (R3): sum of inner logps was stored.
    return actor, outer, {"songs": len(p_np), "outer_blocks": len(outer), "inner_decisions": len(inner),
                          "songs_with_2plus_blocks": multi_block,
                          "songs_with_multistep_block": multi_step}


def pad_records(records, max_group, actor=True):
    states = torch.stack([r["state"] for r in records]).long()
    d = torch.as_tensor(np.asarray([r["d"] for r in records]), dtype=torch.long)
    g = torch.as_tensor(np.asarray([r["g"] for r in records]), dtype=torch.long)
    pos = torch.zeros((len(records), max_group), dtype=torch.long)
    act = torch.zeros_like(pos)
    mask = torch.zeros_like(pos, dtype=torch.bool)
    for i, r in enumerate(records):
        if actor:
            p = torch.as_tensor(r["positions"], dtype=torch.long)
            a = torch.as_tensor(r["actions"], dtype=torch.long)
            pos[i, :len(p)] = p
            act[i, :len(a)] = a
            mask[i, :len(p)] = True
    return states, d, g, pos, act, mask


def masked_kl_entropy(cur_logp, ref_logp, mask):
    """Reference KL and summed entropy over valid tokens only.

    ``cur_logp``/``ref_logp`` are [N, G, V], ``mask`` is [N, G].  Policy
    ratios stay per decision; these two auxiliary terms are per token so a
    decision with more tokens does not get a stronger regularizer.
    """
    cur_p = cur_logp.exp()
    token_kl = (cur_p * (cur_logp - ref_logp)).sum(-1)
    token_entropy = -(cur_p * cur_logp).sum(-1)
    ntok = mask.sum().clamp_min(1)
    ref_kl = (token_kl * mask).sum() / ntok
    entropy = (token_entropy * mask).sum()
    return ref_kl, entropy, ntok


def block_update(policy, reference, old_denoiser, actor, outer, opt, cfg, device):
    a_states, a_d, a_g, a_pos, a_act, a_mask = [x.to(device) for x in pad_records(actor, 8, actor=True)]
    a_old = torch.as_tensor([r["logp"] for r in actor], dtype=torch.float32, device=device)
    a_adv = torch.as_tensor([r["adv"] for r in actor], dtype=torch.float32, device=device)
    a_adv = (a_adv - a_adv.mean()) / (a_adv.std(unbiased=False) + 1e-8)
    v_states = torch.stack([r["state"] for r in outer]).long().to(device)
    v_d = torch.as_tensor(np.asarray([r["d"] for r in outer]), dtype=torch.long, device=device)
    v_g = torch.as_tensor(np.asarray([r["g"] for r in outer]), dtype=torch.long, device=device)
    v_ret = torch.as_tensor([r["ret"] for r in outer], dtype=torch.float32, device=device)
    with torch.no_grad():
        old_sel = mc.gather_logits(old_denoiser(a_states, a_d, a_g), a_pos)
        old_replay = F.log_softmax(old_sel, -1).gather(-1, a_act.unsqueeze(-1)).squeeze(-1)
        old_replay = (old_replay * a_mask).sum(-1)
    replay = float((old_replay - a_old).abs().max().item())
    actor_before = next(policy.denoiser.parameters()).detach().clone()
    stats = []
    for epoch in range(cfg["epochs"]):
        order = torch.randperm(len(a_states))
        for start in range(0, len(a_states), cfg["minibatch"]):
            ix = order[start:start + cfg["minibatch"]]
            logits, h = policy.actor(a_states[ix], a_d[ix], a_g[ix])
            sel = mc.gather_logits(logits, a_pos[ix])
            logp = F.log_softmax(sel, -1).gather(-1, a_act[ix].unsqueeze(-1)).squeeze(-1)
            logp = (logp * a_mask[ix]).sum(-1)
            with torch.no_grad():
                ref_sel = mc.gather_logits(reference(a_states[ix], a_d[ix], a_g[ix]), a_pos[ix])
                ref_logp = F.log_softmax(ref_sel, -1)
            ref_kl, entropy, ntok = masked_kl_entropy(
                F.log_softmax(sel, -1), ref_logp, a_mask[ix])
            ratio = torch.exp(logp - a_old[ix])
            surr = torch.min(ratio * a_adv[ix],
                             torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * a_adv[ix]).mean()
            policy_loss = -surr
            vh = policy.denoiser.encode(v_states, v_d, v_g)
            value = policy.value(vh.detach())
            value_loss = 0.5 * ((value - v_ret) ** 2).mean()
            loss = policy_loss + cfg["value_coef"] * value_loss - cfg["entropy_coef"] * entropy / ntok
            loss = loss + cfg["kl_coef"] * ref_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])
            opt.step()
            stats.append({"policy_loss": float(policy_loss.item()), "value_loss": float(value_loss.item()),
                          "entropy": float((entropy / ntok).item()), "approx_kl": float((a_old[ix] - logp).mean().item()),
                          "ref_kl": float(ref_kl.item()), "clip_fraction": float(((ratio - 1).abs() > cfg["clip"]).float().mean().item()),
                          "grad_norm": float(grad.detach().item())})
    changed = float((next(policy.denoiser.parameters()).detach() - actor_before).abs().max().item())
    agg = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    agg.update({"ratio_replay_max_abs_diff": replay, "actor_param_max_change": changed,
                "update_steps": len(stats), "actor_decisions": len(a_states),
                "outer_blocks": len(outer), "finite": bool(torch.isfinite(torch.tensor(list(agg.values()))).all())})
    return agg


def generate_hierarchical_one(policy, p, d, g, mask, order, method, device,
                               greedy=True, temperature=1.0):
    """Generate one song with the R3/R4 schedule; greedy for evaluation."""
    policy.eval()
    p_t = torch.as_tensor(np.where(mask, -1, p), dtype=torch.long, device=device)[None, :]
    d_t = torch.as_tensor(d, dtype=torch.long, device=device)[None, :]
    g_t = torch.as_tensor(g, dtype=torch.long, device=device)[None, :]
    k = int(mask.sum())
    for b, positions in blocks_for(mask, order, k):
        if method == "r4":
            with torch.no_grad():
                logits, _ = policy.actor(p_t, d_t, g_t)
                pos = torch.as_tensor(positions, device=device).unsqueeze(0)
                sel = mc.gather_logits(logits, pos)
                if greedy:
                    actions = sel.argmax(-1)
                else:
                    probs = F.softmax(sel / temperature, -1).reshape(-1, 36)
                    actions = torch.multinomial(probs, 1).reshape(sel.shape[:-1])
            p_t[0, pos[0]] = actions[0] + 48
        else:
            for start in range(0, len(positions), 3):
                group = positions[start:start + 3]
                with torch.no_grad():
                    logits, _ = policy.actor(p_t, d_t, g_t)
                    pos = torch.as_tensor(group, device=device).unsqueeze(0)
                    sel = mc.gather_logits(logits, pos)
                    if greedy:
                        actions = sel.argmax(-1)
                    else:
                        probs = F.softmax(sel / temperature, -1).reshape(-1, 36)
                        actions = torch.multinomial(probs, 1).reshape(sel.shape[:-1])
                p_t[0, pos[0]] = actions[0] + 48
    return p_t[0].cpu().numpy()


def validate(policy, method, device, n=None):
    meta, p, d, g = mc.split_rows("val")
    if n is not None:
        p, d, g = p[:n], d[:n], g[:n]
    out = []
    for k in (6, 12, 18, 21):
        mask, order = pr.plan("val", 0, k)
        if n is not None:
            mask, order = mask[:n], order[:n]
        Y = []
        for i in range(len(p)):
            Y.append(generate_hierarchical_one(policy, p[i], d[i], g[i], mask[i], order[i], method, device))
        Y = np.asarray(Y)
        comp = mc.reward_components(p, Y, mask)
        out.append({key: float(np.mean(comp[key])) for key in ("P", "C", "I", "R")})
    return {key: float(np.mean([x[key] for x in out])) for key in ("P", "C", "I", "R")}


def run(method, init_ckpt, tag, iterations=50, batch=128, seed=2026, device="cuda",
        eval_every=10, n_val=None, resume=False, out_dir=None):
    device = mc.resolve_device(device)
    cfg = mc.load_config()["ppo"]
    mc.seed_everything(seed)
    policy, init = make_policy(init_ckpt, device)
    opt = torch.optim.AdamW([
        {"params": policy.denoiser.parameters(), "lr": cfg["actor_lr"]},
        {"params": policy.value.parameters(), "lr": cfg["critic_lr"]},
    ], weight_decay=0.0)
    reference = make_reference(policy, device)
    ckpt_dir = Path(out_dir) / "checkpoints" if out_dir else mc.CKPT_DIR
    result_dir = Path(out_dir) / "results" if out_dir else mc.RESULT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    ref_path = ckpt_dir / f"{tag}_ref.pt"
    if resume and ref_path.exists():
        reference.load_state_dict(mc.load_checkpoint(ref_path, "cpu")["model"])
    else:
        torch.save({"model": reference.state_dict()}, ref_path)
    history = []
    best, best_iter = -1.0, 0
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
        val0 = validate(policy, method, device, n=n_val)
        history.append({"iteration": 0, "val": val0})
        if val0["R"] > best:
            best, best_iter = val0["R"], 0
            torch.save({"policy": policy.state_dict(), "iteration": 0, "best_val": best,
                        "method": method}, ckpt_dir / f"{tag}_best.pt")
        torch.save({"policy": policy.state_dict(), "iteration": 0, "best_val": best,
                    "method": method}, ckpt_dir / f"{tag}_init.pt")
        print(json.dumps({"iteration": 0, "val": val0, "best_val": best}, ensure_ascii=False), flush=True)
    meta_train, p_train, d_train, g_train = mc.split_rows("train")
    for iteration in range(start_iter, iterations + 1):
        t0 = time.perf_counter()
        idx, masks, kk, orders = mc.noise_prefix(seed, iteration, batch, ks=(6, 12, 18, 21))
        old = copy.deepcopy(policy.denoiser).to(device).eval()
        for p in old.parameters():
            p.requires_grad_(False)
        torch.save({"model": old.state_dict(), "iteration": iteration}, ckpt_dir / f"{tag}_old.pt")
        actor, outer, rollout_info = rollout(policy, p_train[idx], d_train[idx], g_train[idx],
                                             masks, kk, orders, method, device)
        upd = block_update(policy, reference, old, actor, outer, opt, cfg, device)
        record = {"iteration": iteration, "rollout": rollout_info, "update": upd,
                  "seconds": time.perf_counter() - t0,
                  "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if device.type == "cuda" else None}
        if iteration % eval_every == 0 or iteration == iterations:
            record["val"] = validate(policy, method, device, n=n_val)
            if record["val"]["R"] > best:
                best, best_iter = record["val"]["R"], iteration
                torch.save({"policy": policy.state_dict(), "iteration": iteration, "best_val": best,
                            "method": method}, ckpt_dir / f"{tag}_best.pt")
        history.append(record)
        torch.save({"policy": policy.state_dict(), "optimizer": opt.state_dict(), "iteration": iteration,
                    "best_val": best, "best_iter": best_iter, "method": method, "history": history,
                    "rng": mc.rng_state()}, ckpt_dir / f"{tag}_last.pt")
        mc.write_json(result_dir / f"{tag}_history.json", {"history": history, "best_val": best, "best_iter": best_iter})
        print(json.dumps(record, ensure_ascii=False), flush=True)
    final = {"tag": tag, "method": method, "iterations": iterations, "best_val": best,
             "best_iter": best_iter, "history": history}
    mc.write_json(result_dir / f"{tag}_final.json", final)
    return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("r3", "r4"), required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    run(args.method, args.init, args.tag or f"{args.method.upper()}_seed{args.seed}",
        args.iterations, args.batch, args.seed, args.device, args.eval_every, args.n_val,
        resume=args.resume, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
