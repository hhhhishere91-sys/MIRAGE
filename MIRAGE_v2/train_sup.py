"""Supervised diffusion denoiser training for C1 CNN and T1 Transformer."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import protocol as pr
import mirage_core as mc


def validation_table(n: int | None = None):
    meta, p, d, g = mc.split_rows("val")
    if n is not None:
        meta, p, d, g = meta[:n], p[:n], d[:n], g[:n]
    qs, ds, gs, targets, masks = [], [], [], [], []
    for trial in (0, 1):
        for k in mc.KS:
            mask, _ = pr.plan("val", trial, k)
            if n is not None:
                mask = mask[:n]
            qs.append(np.where(mask, -1, p))
            ds.append(d)
            gs.append(g)
            targets.append(p)
            masks.append(mask)
    return (np.concatenate(qs), np.concatenate(ds), np.concatenate(gs),
            np.concatenate(targets), np.concatenate(masks))


def val_metrics(model, table, device, batch=512):
    q, d, g, target, mask = table
    losses, correct, count = [], 0, 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(q), batch):
            sl = slice(start, start + batch)
            q_t, d_t, g_t = mc.as_tensors(q[sl], d[sl], g[sl], device)
            t_t = torch.as_tensor(target[sl], device=device)
            m_t = torch.as_tensor(mask[sl], device=device)
            logits = model(q_t, d_t, g_t)
            loss = mc.masked_ce(logits, t_t - 48, m_t)
            losses.append(float(loss.item()) * int(m_t.sum()))
            correct += int((logits.argmax(-1)[m_t] == (t_t - 48)[m_t]).sum())
            count += int(m_t.sum())
    return sum(losses) / max(count, 1), 100 * correct / max(count, 1)


def train(model_name, seed=2026, epochs=50, batch_size=64, n_train=None, n_val=None,
          tag=None, device="cuda", resume=False, grad_clip=1.0, dropout=0.1, out_dir=None,
          lr=None):
    mc.seed_everything(seed)
    device = mc.resolve_device(device)
    ckpt_dir = Path(out_dir) / "checkpoints" if out_dir else mc.CKPT_DIR
    result_dir = Path(out_dir) / "results" if out_dir else mc.RESULT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    meta, p, d, g = mc.split_rows("train")
    if n_train is not None:
        meta, p, d, g = meta[:n_train], p[:n_train], d[:n_train], g[:n_train]
    n = len(p)
    if tag is None:
        tag = f"{'T1' if model_name == 'transformer' else 'C1'}_seed{seed}" + ("_smoke" if n_train else "")
    if model_name == "cnn":
        model = mc.CNN(scaling="v2")
        if lr is None:
            lr = mc.load_config()["supervised"]["cnn_lr"]
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        dropout = 0.0
    elif model_name == "transformer":
        model = mc.TransformerDenoiser(dropout=dropout)
        if lr is None:
            lr = mc.load_config()["supervised"]["transformer_lr"]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        raise ValueError(model_name)
    model.to(device)
    table = validation_table(n_val)
    best = float("inf")
    history = []
    start_epoch = 1
    if resume:
        last = ckpt_dir / f"{tag}_last.pt"
        if last.exists():
            ckpt = mc.load_checkpoint(last, "cpu")
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            history = ckpt["history"]
            best = ckpt["best"]
            start_epoch = ckpt["epoch"] + 1
            print(f"resumed {tag} at epoch {start_epoch}", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        mask_all, t_all = mc.epoch_masks(n, epoch)
        order = mc.epoch_order(n, epoch)
        model.train()
        total_loss, total_tokens = 0.0, 0
        t0 = time.perf_counter()
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            p_t, d_t, g_t = mc.as_tensors(p[idx], d[idx], g[idx], device)
            mask_t = torch.as_tensor(mask_all[idx], device=device)
            q_t = torch.where(mask_t, torch.full_like(p_t, -1), p_t)
            opt.zero_grad(set_to_none=True)
            logits = model(q_t, d_t, g_t)
            loss = mc.masked_ce(logits, p_t - 48, mask_t)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            total_loss += float(loss.item()) * int(mask_t.sum())
            total_tokens += int(mask_t.sum())
        train_loss = total_loss / max(total_tokens, 1)
        val_loss, val_acc = val_metrics(model, table, device)
        elapsed = time.perf_counter() - t0
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               "val_acc": val_acc, "seconds": elapsed, "lr": lr,
               "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if device.type == "cuda" else None}
        history.append(row)
        improved = val_loss < best
        if improved:
            best = val_loss
            mc.save_checkpoint(ckpt_dir / f"{tag}_best.pt", {
                "model": model.state_dict(), "model_name": model_name, "scaling": "v2",
                "dropout": dropout, "epoch": epoch, "best": best, "history": history,
                "config": mc.load_config(), "seed": seed,
            })
        mc.save_checkpoint(ckpt_dir / f"{tag}_last.pt", {
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "epoch": epoch, "best": best, "history": history,
            "model_name": model_name, "scaling": "v2", "dropout": dropout, "seed": seed,
            "config": mc.load_config(),
        })
        print(json.dumps(row, ensure_ascii=False), flush=True)
    payload = {"tag": tag, "model_name": model_name, "seed": seed, "params": mc.count_parameters(model),
               "best_val_loss": best, "history": history, "grad_clip": grad_clip, "dropout": dropout}
    mc.write_json(result_dir / f"{tag}_history.json", payload)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("cnn", "transformer"), required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--lr", type=float, default=None)
    args = ap.parse_args()
    train(args.model, args.seed, args.epochs, args.batch_size, args.n_train, args.n_val,
          args.tag, args.device, args.resume, out_dir=args.out_dir, lr=args.lr)


if __name__ == "__main__":
    main()
