"""Hybrid pipeline: zone assignment (classical / quantum) -> repair -> 3D placement -> metrics."""
import time
from dataclasses import dataclass

import numpy as np

from .model import build_qubo, decode, model_objective
from .placement import ZoneState
from .qaoa import run_qaoa
from .solvers import simulated_annealing, solve_cpsat

METHODS = {
    "greedy": "Greedy heuristic",
    "cpsat": "CP-SAT (exact, classical)",
    "sa": "Hybrid: QUBO + simulated annealing",
    "qaoa": "Hybrid: QUBO + QAOA (Qiskit)",
}


def repair(X, items, boot):
    """Make a QUBO answer feasible: one zone per item, then drop low value-density items."""
    X = X.copy()
    zones = boot.zones()
    for i in np.where(X.sum(1) > 1)[0]:
        keep = np.flatnonzero(X[i])[0]
        X[i] = 0
        X[i, keep] = 1
    density = np.array([it.priority / it.volume for it in items])
    for k, z in enumerate(zones):
        while sum(items[i].vol_units for i in np.flatnonzero(X[:, k])) > boot.zone_cap_units(z):
            inside = np.flatnonzero(X[:, k])
            X[inside[np.argmin(density[inside])], k] = 0
    w = np.array([it.weight for it in items])
    while w @ X.sum(1) > boot.payload:
        loaded = np.flatnonzero(X.sum(1))
        X[loaded[np.argmin(density[loaded])]] = 0
    return X


def _cog(items, boxes):
    w = np.array([items[b.item].weight for b in boxes], float)
    c = np.array([b.centre for b in boxes])
    return (w @ c) / w.sum()


def build_layout(items, boot, assign):
    """Place assigned items zone by zone, then greedily fill any space left.

    assign[i] = zone index or -1. Items that do not fit geometrically in their zone
    are moved to the zone that keeps the CoG closest to the centre, else left out.
    """
    zones = boot.zones()
    states = [ZoneState(z) for z in zones]
    loaded_w = 0
    centre = np.array([boot.L / 2, boot.W / 2])

    def boxes():
        return [b for s in states for b in s.global_boxes()]

    def add_best_zone(i, preferred=None):
        nonlocal loaded_w
        if loaded_w + items[i].weight > boot.payload:
            return False
        order = list(range(len(zones)))
        current = boxes()
        if current:
            cog = _cog(items, current)[:2]
            W = sum(items[b.item].weight for b in current)
            zc = np.array([[z.x0 + z.L / 2, z.y0 + z.W / 2] for z in zones])
            new = (cog * W + zc * items[i].weight) / (W + items[i].weight)
            order = list(np.argsort(np.linalg.norm((new - centre) / [boot.L, boot.W], axis=1)))
        if preferred is not None:
            order.remove(preferred)
            order.insert(0, preferred)
        for k in order:
            if states[k].try_add(i, items[i]):
                loaded_w += items[i].weight
                return True
        return False

    assigned = [i for i in range(len(items)) if assign[i] >= 0]
    for i in sorted(assigned, key=lambda i: -items[i].volume):
        add_best_zone(i, preferred=int(assign[i]))
    placed = {b.item for b in boxes()}
    rest = [i for i in range(len(items)) if i not in placed]
    for i in sorted(rest, key=lambda i: -items[i].priority / items[i].volume):
        add_best_zone(i)
    return states


def all_boxes(states):
    return [b for s in states for b in s.global_boxes()]


def evaluate(items, boot, states, bal=4.0):
    boxes = all_boxes(states)
    p_all = sum(it.priority for it in items)
    loaded = [items[b.item] for b in boxes]
    value = sum(it.priority for it in loaded)
    if boxes:
        cx, cy, cz = _cog(items, boxes)
    else:
        cx, cy, cz = boot.L / 2, boot.W / 2, 0.0
    weight = sum(it.weight for it in loaded)
    mx = weight * (cx - boot.L / 2) / (boot.L / 2) / boot.payload
    my = weight * (cy - boot.W / 2) / (boot.W / 2) / boot.payload
    return {
        "items_loaded": len(boxes),
        "value": value,
        "value_pct": 100 * value / p_all,
        "weight_kg": weight,
        "volume_util_pct": 100 * sum(it.volume for it in loaded) / (boot.L * boot.W * boot.H / 1000),
        "cog_lateral_cm": cy - boot.W / 2,
        "cog_longitudinal_cm": cx - boot.L / 2,
        "cog_height_cm": cz,
        "score": value - bal * p_all * (mx ** 2 + my ** 2),
    }


@dataclass
class Solution:
    method: str
    states: list
    metrics: dict
    runtime_s: float
    extra: dict


def solve(items, boot, method="sa", bal=4.0, seed=0, **kw):
    t0 = time.perf_counter()
    n, K = len(items), len(boot.zones())
    extra = {}
    if method == "greedy":
        X = np.zeros((n, K), int)
    elif method == "cpsat":
        X, optimal, _ = solve_cpsat(items, boot, bal, time_limit=kw.get("time_limit", 10.0))
        extra["proved_optimal"] = optimal
    elif method == "sa":
        q = build_qubo(items, boot, bal)
        x, e = simulated_annealing(q, sweeps=kw.get("sweeps", 1500), seed=seed)
        X = repair(decode(x, n, K), items, boot)
        extra.update(qubo_vars=q.n, qubo_energy=e)
    elif method == "qaoa":
        q = build_qubo(items, boot, bal, method="unbalanced")
        res = run_qaoa(q, reps=kw.get("reps", 2), seed=seed)
        X = repair(decode(res.x, n, K), items, boot)
        extra.update(qubits=q.n, p_opt=res.p_opt, approx_ratio=res.approx_ratio, qaoa=res)
    else:
        raise ValueError(method)
    extra["model_obj"] = model_objective(X, items, boot, bal)
    assign = np.where(X.sum(1) > 0, X.argmax(1), -1)
    states = build_layout(items, boot, assign)
    runtime = time.perf_counter() - t0
    return Solution(method, states, evaluate(items, boot, states, bal), runtime, extra)
