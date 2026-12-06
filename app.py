"""Streamlit demo: hybrid quantum-classical cargo packing.

    streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cargo import Boot, build_qubo, random_instance, solve
from cargo.pipeline import METHODS, all_boxes
from cargo.solvers import brute_force

st.set_page_config(page_title="Hybrid Quantum-Classical Cargo Packing", layout="wide")

COLORS = {"greedy": "#257de0", "cpsat": "#f47230", "sa": "#00b894", "qaoa": "#f2a600"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def cuboid(b, color, name):
    x0, y0, z0 = b.x, b.y, b.z
    x1, y1, z1 = x0 + b.l, y0 + b.w, z0 + b.h
    xs = [x0, x1, x1, x0, x0, x1, x1, x0]
    ys = [y0, y0, y1, y1, y0, y0, y1, y1]
    zs = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]
    return go.Mesh3d(x=xs, y=ys, z=zs, i=i, j=j, k=k, color=color, opacity=0.92, flatshading=True,
                     name=name, hovertemplate=name + "<extra></extra>")


def layout_figure(items, boot, sol):
    fig = go.Figure()
    for b in all_boxes(sol.states):
        it = items[b.item]
        label = f"{it.name}<br>{it.l:.0f}×{it.w:.0f}×{it.h:.0f} cm, {it.weight} kg, priority {it.priority}"
        fig.add_trace(cuboid(b, BLUES[min(6, (it.priority - 1) * 7 // 10)], label))
    # boot outline and zone split lines on the floor
    L, W, H = boot.L, boot.W, boot.H
    edges = [((0, 0, 0), (L, 0, 0)), ((L, 0, 0), (L, W, 0)), ((L, W, 0), (0, W, 0)), ((0, W, 0), (0, 0, 0)),
             ((0, 0, H), (L, 0, H)), ((L, 0, H), (L, W, H)), ((L, W, H), (0, W, H)), ((0, W, H), (0, 0, H)),
             ((0, 0, 0), (0, 0, H)), ((L, 0, 0), (L, 0, H)), ((L, W, 0), (L, W, H)), ((0, W, 0), (0, W, H))]
    for z in boot.zones():
        edges += [((z.x0, z.y0, 0), (z.x0 + z.L, z.y0, 0)), ((z.x0, z.y0, 0), (z.x0, z.y0 + z.W, 0))]
    for a, c in edges:
        fig.add_trace(go.Scatter3d(x=[a[0], c[0]], y=[a[1], c[1]], z=[a[2], c[2]], mode="lines",
                                   line=dict(color="#9c9c9c", width=2), hoverinfo="skip", showlegend=False))
    m = sol.metrics
    fig.add_trace(go.Scatter3d(x=[L / 2 + m["cog_longitudinal_cm"]], y=[W / 2 + m["cog_lateral_cm"]], z=[0],
                               mode="markers", marker=dict(size=7, color="#ec4647"), name="Centre of gravity",
                               hovertemplate="CoG offset: %{customdata}<extra></extra>",
                               customdata=[f"{m['cog_lateral_cm']:+.1f} cm lateral, {m['cog_longitudinal_cm']:+.1f} cm long."]))
    fig.update_layout(scene=dict(aspectmode="data", xaxis_title="depth (cm) → tailgate",
                                 yaxis_title="width (cm)", zaxis_title="height (cm)"),
                      height=520, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
    return fig


@st.cache_data(show_spinner=False)
def run_solvers(n, seed, bal, methods, time_limit, sweeps):
    boot = Boot()
    items = random_instance(n, seed)
    return items, boot, {m: solve(items, boot, m, bal=bal, seed=seed, time_limit=time_limit, sweeps=sweeps)
                         for m in methods}


@st.cache_data(show_spinner=False)
def run_small_qaoa(n, seed, reps):
    boot = Boot(L=60, W=90, H=45, payload=100, nx=1, ny=2)
    items = random_instance(n, seed)
    sol = solve(items, boot, "qaoa", seed=seed, reps=reps)
    ref = solve(items, boot, "cpsat", seed=seed)
    q = build_qubo(items, boot, method="unbalanced")
    _, e_opt = brute_force(q)
    return items, boot, sol, ref, e_opt


st.title("Hybrid Quantum-Classical Optimisation for Automotive Cargo Packing")
st.caption("Load luggage into a vehicle boot: maximise the priority of what gets packed while keeping the "
           "centre of gravity near the middle. Combinatorial core as a QUBO (quantum / quantum-inspired), "
           "3D placement and repair done classically.")

tab_main, tab_qaoa, tab_about = st.tabs(["Full-size boot", "QAOA on a small boot", "How it works"])

with tab_main:
    c1, c2, c3, c4 = st.columns(4)
    n = c1.slider("Items offered", 6, 20, 14)
    seed = c2.number_input("Instance seed", 0, 999, 0)
    bal = c3.slider("Balance weight", 0.0, 10.0, 4.0, 0.5, help="How much CoG offset is penalised")
    picked = c4.multiselect("Solvers", ["greedy", "cpsat", "sa"], ["greedy", "cpsat", "sa"],
                            format_func=lambda m: METHODS[m])
    with st.expander("Solver settings"):
        time_limit = st.slider("CP-SAT time limit (s)", 1, 20, 5)
        sweeps = st.slider("Simulated-annealing sweeps", 200, 3000, 1000, 100)

    if picked:
        with st.spinner("Solving..."):
            items, boot, sols = run_solvers(n, seed, bal, tuple(picked), time_limit, sweeps)
        rows = []
        for m, s in sols.items():
            r = s.metrics
            rows.append({"Solver": METHODS[m], "Score": round(r["score"], 1), "Value packed (%)": round(r["value_pct"], 1),
                         "Items loaded": f"{r['items_loaded']} / {n}", "Weight (kg)": r["weight_kg"],
                         "Volume used (%)": round(r["volume_util_pct"], 1),
                         "CoG lateral (cm)": round(r["cog_lateral_cm"], 1),
                         "CoG longitudinal (cm)": round(r["cog_longitudinal_cm"], 1),
                         "Runtime (s)": round(s.runtime_s, 2)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        left, right = st.columns([2, 1])
        with left:
            show = st.radio("Show layout for", list(sols), format_func=lambda m: METHODS[m], horizontal=True)
            st.plotly_chart(layout_figure(items, boot, sols[show]), width="stretch")
            st.caption("Darker boxes = higher priority. Red dot = centre of gravity projected on the floor.")
        with right:
            loaded = {b.item for b in all_boxes(sols[show].states)}
            st.dataframe(pd.DataFrame([{"Item": it.name, "Size (cm)": f"{it.l:.0f}×{it.w:.0f}×{it.h:.0f}",
                                        "kg": it.weight, "Priority": it.priority,
                                        "Loaded": "yes" if i in loaded else "no"} for i, it in enumerate(items)]),
                         hide_index=True, width="stretch", height=520)

with tab_qaoa:
    st.markdown("Statevector QAOA (Qiskit) on a 2-zone boot. Each item has two bits (left / right), "
                "so *n* items need *2n* qubits. Capacity uses slack-free *unbalanced penalisation*.")
    c1, c2, c3 = st.columns(3)
    nq = c1.slider("Items", 3, 5, 4)
    seed_q = c2.number_input("Seed", 0, 999, 1, key="qseed")
    reps = c3.slider("QAOA depth p", 1, 3, 2)
    with st.spinner("Optimising QAOA angles..."):
        items_q, boot_q, sol, ref, e_opt = run_small_qaoa(nq, seed_q, reps)
    res = sol.extra["qaoa"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Qubits", sol.extra["qubits"])
    k2.metric("P(optimal bitstring)", f"{res.p_opt:.3f}", f"{res.p_opt * 2 ** sol.extra['qubits']:.0f}× random guess")
    k3.metric("Approximation ratio", f"{res.approx_ratio:.3f}")
    k4.metric("Hybrid score vs CP-SAT", f"{sol.metrics['score']:.1f}", f"{sol.metrics['score'] - ref.metrics['score']:+.1f}")

    a, b = st.columns(2)
    top = np.argsort(res.probs)[::-1][:12]
    labels = [format(int(t), f"0{sol.extra['qubits']}b") for t in top]
    is_opt = np.isclose(res.energies[top], e_opt)
    fig = go.Figure(go.Bar(x=labels, y=res.probs[top], marker_color=["#f47230" if o else "#257de0" for o in is_opt],
                           hovertemplate="%{x}<br>p = %{y:.3f}<extra></extra>"))
    fig.update_layout(title="Most likely measurement outcomes (orange = QUBO optimum)", height=360,
                      xaxis_title="bitstring (qubit 0 on the right)", yaxis_title="probability", xaxis_type="category",
                      margin=dict(l=10, r=10, t=50, b=10))
    a.plotly_chart(fig, width="stretch")
    fig2 = go.Figure(go.Scatter(y=res.history, mode="lines", line=dict(color="#257de0", width=2),
                                hovertemplate="eval %{x}<br>⟨E⟩ = %{y:.2f}<extra></extra>"))
    fig2.add_hline(y=e_opt, line_dash="dot", line_color="#666666", annotation_text="QUBO optimum")
    fig2.update_layout(title="Classical optimiser loop (COBYLA, 3 starts)", height=360,
                       xaxis_title="circuit evaluation", yaxis_title="expected energy ⟨E⟩",
                       margin=dict(l=10, r=10, t=50, b=10))
    b.plotly_chart(fig2, width="stretch")

with tab_about:
    st.markdown(r"""
**Decision variables** $x_{ik}\in\{0,1\}$: item $i$ goes into load zone $k$ (front/rear × left/right).

$$\min\; -\sum_{i,k} p_i x_{ik} \;+\; \lambda\,\textstyle\sum_i p_i\,(m_x^2 + m_y^2)$$

subject to each item in at most one zone, zone volume $\le$ capacity, total weight $\le$ payload.
$m_x, m_y$ are the normalised centre-of-gravity offsets, so the balance term is **quadratic** — a natural QUBO.

**Pipeline**
1. *Assignment* — CP-SAT (exact), or QUBO solved by simulated annealing / QAOA.
2. *Repair* — fix broken one-hot and capacity constraints (drop lowest priority-per-litre items).
3. *3D placement* — extreme-point heuristic with 6 rotations and 70 % support rule.
4. *Fill* — greedily add leftover items wherever they fit, choosing the zone that keeps the CoG central.

**QUBO tricks used:** binary slack variables (exact) for the full-size model; slack-free unbalanced penalisation
for QAOA so 4 items fit in 8 qubits instead of ~18.

Source code: [github.com/CHINT4N/hybrid-quantum-cargo-packing](https://github.com/CHINT4N/hybrid-quantum-cargo-packing)
""")
