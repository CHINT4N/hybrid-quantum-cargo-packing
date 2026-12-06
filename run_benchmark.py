"""Run the full benchmark and write results/ (CSV, JSON, plots).

    python run_benchmark.py            # ~5 min on a laptop
"""
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cargo import Boot, build_qubo, decode, is_feasible, model_objective, random_instance, solve
from cargo.pipeline import all_boxes, repair
from cargo.qaoa import run_qaoa
from cargo.solvers import brute_force

OUT = Path("results")
OUT.mkdir(exist_ok=True)

SIZES, SEEDS = [8, 12, 16, 20], range(5)
METHODS = ["greedy", "cpsat", "sa"]
LABELS = {"greedy": "Greedy heuristic", "cpsat": "CP-SAT (exact)", "sa": "Hybrid QUBO + SA"}
COLORS = {"greedy": "#257de0", "cpsat": "#f47230", "sa": "#00b894"}  # fixed categorical order

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "legend.frameon": False,
})


def main_benchmark():
    boot, rows = Boot(), []
    for n, seed in itertools.product(SIZES, SEEDS):
        items = random_instance(n, seed)
        for m in METHODS:
            s = solve(items, boot, m, seed=seed, time_limit=10.0)
            rows.append({"n_items": n, "seed": seed, "method": m, "runtime_s": s.runtime_s,
                         "model_obj": s.extra["model_obj"], **s.metrics})
            print(n, seed, m, round(s.metrics["score"], 1), f"{s.runtime_s:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benchmark.csv", index=False)
    return df


def true_optimum(items, boot):
    K, best = len(boot.zones()), np.inf
    for combo in itertools.product(range(K + 1), repeat=len(items)):
        X = np.zeros((len(items), K), int)
        for i, c in enumerate(combo):
            if c < K:
                X[i, c] = 1
        if is_feasible(X, items, boot):
            best = min(best, model_objective(X, items, boot))
    return best


def qaoa_benchmark():
    boot = Boot(L=60, W=90, H=45, payload=100, nx=1, ny=2)  # small 2-zone boot -> 2n qubits
    rows = []
    for n, seed in itertools.product([3, 4, 5], SEEDS):
        items = random_instance(n, seed)
        opt = true_optimum(items, boot)
        q = build_qubo(items, boot, method="unbalanced")
        x_ground, _ = brute_force(q)
        ground_ok = np.isclose(model_objective(repair(decode(x_ground, n, 2), items, boot), items, boot), opt)
        for reps in [1, 2, 3]:
            r = run_qaoa(q, reps=reps, seed=seed)
            X = repair(decode(r.x, n, 2), items, boot)
            rows.append({"n_items": n, "qubits": q.n, "seed": seed, "reps": reps,
                         "p_opt": r.p_opt, "approx_ratio": r.approx_ratio,
                         "sampled_qubo_opt": r.found_opt, "qubo_ground_is_true_opt": bool(ground_ok),
                         "hybrid_hits_true_opt": bool(np.isclose(model_objective(X, items, boot), opt)),
                         "random_guess_p_opt": 1 / 2 ** q.n})
            print("qaoa", n, seed, reps, round(r.p_opt, 3), round(r.approx_ratio, 3), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "qaoa.csv", index=False)
    return df


def plots(df, dq):
    g = df.groupby(["n_items", "method"]).agg(score=("score", "mean"), sd=("score", "std"),
                                               runtime=("runtime_s", "mean"),
                                               lat=("cog_lateral_cm", lambda s: s.abs().mean()),
                                               lon=("cog_longitudinal_cm", lambda s: s.abs().mean())).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for m in METHODS:
        d = g[g.method == m]
        axes[0].plot(d.n_items, d.score, "-o", lw=2, ms=6, color=COLORS[m], label=LABELS[m])
        axes[1].plot(d.n_items, d.runtime, "-o", lw=2, ms=6, color=COLORS[m], label=LABELS[m])
    axes[0].set(xlabel="Items offered", ylabel="Mean score (higher is better)", title="Solution quality")
    axes[1].set(xlabel="Items offered", ylabel="Mean runtime (s, log)", yscale="log", title="Runtime")
    for ax in axes:
        ax.set_xticks(SIZES)
        ax.title.set_color("#191919")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "quality_runtime.png", dpi=150)
    plt.close(fig)

    q = dq.groupby(["n_items", "reps"]).agg(p_opt=("p_opt", "mean"), ar=("approx_ratio", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for c, n in zip(["#257de0", "#f47230", "#00b894"], [3, 4, 5]):
        d = q[q.n_items == n]
        lbl = f"{n} items ({2 * n} qubits)"
        axes[0].plot(d.reps, d.ar, "-o", lw=2, ms=6, color=c, label=lbl)
        axes[1].plot(d.reps, d.p_opt, "-o", lw=2, ms=6, color=c, label=lbl)
    axes[0].set(xlabel="QAOA depth p", ylabel="Approximation ratio", title="QAOA: approximation ratio")
    axes[1].set(xlabel="QAOA depth p", ylabel="P(optimal bitstring)", title="QAOA: probability of optimum")
    for ax in axes:
        ax.set_xticks([1, 2, 3])
        ax.title.set_color("#191919")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "qaoa_depth.png", dpi=150)
    plt.close(fig)
    return g, q


def layout_figure():
    """3D view of one hybrid solution, for the README."""
    boot = Boot()
    items = random_instance(16, 0)
    s = solve(items, boot, "sa")
    fig = plt.figure(figsize=(7, 4.6))
    ax = fig.add_subplot(projection="3d")
    cmap = plt.get_cmap("Blues")
    for b in all_boxes(s.states):
        x, y, z, l, w, h = b.x, b.y, b.z, b.l, b.w, b.h
        p = items[b.item].priority
        ax.bar3d(x, y, z, l, w, h, color=cmap(0.2 + 0.07 * p), edgecolor="#ffffff", linewidth=0.6, alpha=0.95, shade=True)
    m = s.metrics
    cx, cy = boot.L / 2 + m["cog_longitudinal_cm"], boot.W / 2 + m["cog_lateral_cm"]
    ax.plot([cx, cx], [cy, cy], [0, boot.H + 8], color="#ec4647", lw=2, zorder=10)
    ax.scatter([cx], [cy], [boot.H + 8], color="#ec4647", s=40, depthshade=False, zorder=11,
               label=f"Centre of gravity ({m['cog_lateral_cm']:+.1f} cm lateral, {m['cog_longitudinal_cm']:+.1f} cm long.)")
    ax.set(xlim=(0, boot.L), ylim=(0, boot.W), zlim=(0, boot.H + 8), xlabel="depth (cm)", ylabel="width (cm)", zlabel="height (cm)")
    ax.set_box_aspect((boot.L, boot.W, boot.H + 8))
    ax.set_title(f"Hybrid QUBO + SA layout: {m['items_loaded']} of 16 items, value {m['value_pct']:.0f}%", color="#191919")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "layout_example.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = main_benchmark()
    dq = qaoa_benchmark()
    g, q = plots(df, dq)
    layout_figure()
    summary = {
        "main": g.round(3).to_dict(orient="records"),
        "qaoa": q.round(4).to_dict(orient="records"),
        "qaoa_ground_match_rate": float(dq.drop_duplicates(["n_items", "seed"]).qubo_ground_is_true_opt.mean()),
        "qaoa_hybrid_hit_rate": dq.groupby("reps").hybrid_hits_true_opt.mean().round(3).to_dict(),
        "score_ratio_vs_cpsat": (df.pivot_table(index=["n_items", "seed"], columns="method", values="score")
                                 .pipe(lambda t: (t.div(t["cpsat"], axis=0)).mean()).round(3).to_dict()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
