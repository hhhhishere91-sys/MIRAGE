"""Generate vector figures and CSV tables from real result files (no matplotlib)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import mirage_core as mc

FIG = mc.ROOT / "figures"
FIG.mkdir(exist_ok=True)
COLORS = ["#1B4F72", "#B03A2E", "#117864", "#7D6608", "#6C3483", "#2E4053"]


def _nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1.0
    step = (hi - lo) / n
    return [lo + step * i for i in range(n + 1)]


def svg_line(path, series, title, xlabel, ylabel, xrange=None, yrange=None,
             xticks=None, yticks=None, hline=None):
    W, H = 940, 540
    L, R, T, B = 92, 32, 70, 76
    xs = [x for s in series for x in s["x"]]
    ys = [y for s in series for y in s["y"]]
    if hline is not None:
        ys += [hline]
    xmin, xmax = xrange or (min(xs), max(xs))
    ymin, ymax = yrange or (min(ys), max(ys))
    if xmax <= xmin:
        xmax = xmin + 1
    if ymax <= ymin:
        ymax = ymin + 1
    xticks = xticks or _nice_ticks(xmin, xmax, 6)
    yticks = yticks or _nice_ticks(ymin, ymax, 5)

    def px(x):
        return L + (x - xmin) / (xmax - xmin) * (W - L - R)

    def py(y):
        return T + (ymax - y) / (ymax - ymin) * (H - T - B)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           f'<text x="{W/2}" y="34" text-anchor="middle" font-family="Microsoft YaHei,Arial" font-size="20" font-weight="bold" fill="#172C3D">{escape(title)}</text>']
    for y in yticks:
        yy = py(y)
        out.append(f'<line x1="{L}" y1="{yy:.2f}" x2="{W-R}" y2="{yy:.2f}" stroke="#E4EAED" stroke-width="1"/>')
        out.append(f'<text x="{L-8}" y="{yy+4:.2f}" text-anchor="end" font-family="Arial" font-size="11" fill="#526878">{y:.3f}</text>')
    for x in xticks:
        xx = px(x)
        out.append(f'<line x1="{xx:.2f}" y1="{T}" x2="{xx:.2f}" y2="{H-B}" stroke="#F0F3F5" stroke-width="1"/>')
        out.append(f'<text x="{xx:.2f}" y="{H-B+20}" text-anchor="middle" font-family="Arial" font-size="11" fill="#526878">{x:g}</text>')
    out += [f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#172C3D" stroke-width="1.4"/>',
            f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#172C3D" stroke-width="1.4"/>',
            f'<text x="{W/2}" y="{H-22}" text-anchor="middle" font-family="Microsoft YaHei,Arial" font-size="13" fill="#172C3D">{escape(xlabel)}</text>',
            f'<text x="22" y="{H/2}" text-anchor="middle" transform="rotate(-90 22 {H/2})" font-family="Microsoft YaHei,Arial" font-size="13" fill="#172C3D">{escape(ylabel)}</text>']
    if hline is not None:
        yy = py(hline)
        out.append(f'<line x1="{L}" y1="{yy:.2f}" x2="{W-R}" y2="{yy:.2f}" stroke="#7F8C8D" stroke-width="1.2" stroke-dasharray="6 5"/>')
    for i, s in enumerate(series):
        color = s.get("color", COLORS[i % len(COLORS)])
        pts = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in zip(s["x"], s["y"]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for x, y in zip(s["x"], s["y"]):
            out.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="3.2" fill="{color}"/>')
    # legend
    lx, ly = L + 14, T + 16
    out.append(f'<rect x="{lx-6}" y="{ly-14}" width="260" height="{22*len(series)+12}" fill="#ffffff" fill-opacity="0.88" stroke="#D5DDD8"/>')
    for i, s in enumerate(series):
        color = s.get("color", COLORS[i % len(COLORS)])
        yy = ly + i * 22
        out.append(f'<line x1="{lx}" y1="{yy}" x2="{lx+26}" y2="{yy}" stroke="{color}" stroke-width="2.4"/>')
        out.append(f'<text x="{lx+34}" y="{yy+4}" font-family="Microsoft YaHei,Arial" font-size="11" fill="#172C3D">{escape(s["name"])}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_curve():
    series = []
    specs = [("C1 2026", mc.RESULT_DIR / "C1_seed2026_history.json"),
             ("T1 2026", mc.RESULT_DIR / "T1_seed2026_lr5e-3_history.json"),
             ("T1 2027", mc.RESULT_DIR / "T1_seed2027_lr5e-3_history.json"),
             ("T1 2028", mc.RESULT_DIR / "T1_seed2028_lr5e-3_history.json")]
    for name, path in specs:
        data = load_json(path)
        series.append({"name": name, "x": [r["epoch"] for r in data["history"]],
                       "y": [r["val_loss"] for r in data["history"]]})
    svg_line(FIG / "training_val_loss.svg", series, "监督验证集遮盖交叉熵", "epoch", "val loss",
             yrange=(1.55, 1.92))


def rl_curve():
    for base, names, yrange in [
        ("rl_validation_t1.svg", [("R1b", "R1b 逐音"), ("R2full", "R2full 三音"), ("R3b", "R3b 分层"), ("R4b", "R4b 分块")], (0.418, 0.438)),
        ("rl_validation_cnn.svg", [("R2Cnn", "R2Cnn CNN-PPO")], (0.476, 0.482)),
    ]:
        series = []
        for tag, label in names:
            data = load_json(mc.RESULT_DIR / f"{tag}_seed2026_final.json")
            hist = [(r["iteration"], r["val"]["R"]) for r in data["history"] if "val" in r]
            series.append({"name": label, "x": [x for x, _ in hist], "y": [y for _, y in hist]})
        hline = 0.4777701863091658 if "cnn" in base else None
        svg_line(FIG / base, series, "强化学习验证 R（冻结 T1 起点）" if "cnn" not in base else "CNN-Diffusion-PPO 验证 R",
                 "PPO iteration", "validation R", yrange=yrange, hline=hline)


def noise_curves():
    rows = []
    for path in (mc.RESULT_DIR / "eval_noise_full_summary.csv",
                 mc.RESULT_DIR / "eval_dppo_full_summary.csv"):
        if path.exists():
            rows += list(csv.DictReader(path.open(encoding="utf-8-sig")))
    if not rows:
        return
    wanted = ["C1_steps3", "T1_steps3", "R2full", "R2Cnn", "R3b_best", "R4b_best"]
    for key, title, ylabel in [("hit_pct", "七档随机缺口：缺音命中率", "hit %"),
                               ("contour_pct", "七档随机缺口：走向命中率", "contour %")]:
        series = []
        for name in wanted:
            sub = [r for r in rows if r["model"] == name and r["task"] == "random"]
            sub.sort(key=lambda r: int(r["k"]))
            if sub:
                series.append({"name": name, "x": [int(r["k"]) for r in sub],
                               "y": [float(r[key]) for r in sub]})
        if series:
            svg_line(FIG / f"noise_{key}.svg", series, title, "masked notes k", ylabel)


def reward_ablation():
    path = mc.RESULT_DIR / "eval_new_quick_summary.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    out = []
    for name, mode in [("R2A", "P"), ("R2Pc", "P+C"), ("R2full", "P+C+I")]:
        vals = {int(r["k"]): r for r in rows if r["model"] == name and r["task"] == "random"}
        if not vals:
            continue
        best = load_json(mc.RESULT_DIR / f"{name}_seed2026_final.json")
        out.append({"model": name, "reward": mode, "best_val_R": best["best_val"],
                    "best_iter": best["best_iter"],
                    "k12_hit": vals[12]["hit_pct"], "k12_contour": vals[12]["contour_pct"],
                    "k12_R": vals[12]["R_mean"], "k21_hit": vals[21]["hit_pct"],
                    "k21_contour": vals[21]["contour_pct"], "k21_R": vals[21]["R_mean"]})
    if out:
        with (mc.RESULT_DIR / "reward_ablation.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


def model_cost():
    rows = []
    for tag, label, kind, path, peak in [
        ("C1_seed2026", "C1 CNN", "CNN", mc.RESULT_DIR / "C1_seed2026_history.json", "val_loss"),
        ("T1_seed2026_lr5e-3", "T1 Transformer", "Transformer", mc.RESULT_DIR / "T1_seed2026_lr5e-3_history.json", "val_loss"),
    ]:
        data = load_json(path)
        h = data["history"]
        rows.append({"run": tag, "architecture": kind, "params": data["params"],
                     "training_seconds": sum(r["seconds"] for r in h),
                     "gpu_peak_gb": max((r.get("cuda_peak_gb") or 0) for r in h),
                     "best_val": min(r["val_loss"] for r in h), "iterations_epochs": len(h)})
    for tag, label, kind, scheme in [
        ("R1b_seed2026", "R1b 逐音 PPO", "Transformer+value", "steps1"),
        ("R2full_seed2026", "R2full 三音 PPO", "Transformer+value", "steps3"),
        ("R2A_seed2026", "R2A 纯音高", "Transformer+value", "steps3"),
        ("R2Pc_seed2026", "R2Pc 音高+轮廓", "Transformer+value", "steps3"),
        ("R2Cnn_seed2026", "R2Cnn CNN-PPO", "CNN+value", "steps3"),
        ("R3b_seed2026", "R3b 分层 DPPO", "Transformer+value", "r3"),
        ("R4b_seed2026", "R4b 分块 DPPO", "Transformer+value", "r4"),
    ]:
        data = load_json(mc.RESULT_DIR / f"{tag}_final.json")
        h = data["history"]
        rows.append({"run": tag, "architecture": kind, "params": None,
                     "training_seconds": sum(r.get("seconds", 0.0) for r in h),
                     "gpu_peak_gb": max((r.get("cuda_peak_gb") or 0) for r in h),
                     "best_val": data["best_val"], "iterations_epochs": len(h)})
    # fill params from the manifest
    manifest = load_json(mc.ROOT / "app" / "models.json")
    by_name = {r["name"]: r.get("params") for r in manifest}
    for row in rows:
        if row["params"] is None:
            # match run tag prefix to manifest name
            for name in ("R1b", "R2full", "R2A", "R2Pc", "R2Cnn", "R3b", "R4b"):
                if row["run"].startswith(name):
                    row["params"] = by_name.get(name)
                    break
    with (mc.RESULT_DIR / "model_cost.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    training_curve()
    rl_curve()
    noise_curves()
    reward_ablation()
    model_cost()
    print("figures and tables written")


if __name__ == "__main__":
    main()
