"""Quick sanity checks:  python -m pytest -q"""
import numpy as np

from cargo import Boot, build_qubo, is_feasible, model_objective, random_instance, solve
from cargo.model import slack_coeffs
from cargo.pipeline import all_boxes
from cargo.qaoa import qubo_to_ising
from cargo.solvers import all_energies, brute_force, solve_cpsat


def test_slack_covers_range():
    for cap in [1, 7, 20, 28, 120]:
        c = slack_coeffs(cap)
        assert sum(c) == cap


def test_qubo_energy_matches_model():
    """With slack bits set to the exact remainder, QUBO energy == model objective."""
    boot, items = Boot(), random_instance(10, 3)
    X, _, obj = solve_cpsat(items, boot)
    q = build_qubo(items, boot)
    bits = list(X.ravel())
    v = np.array([it.vol_units for it in items])
    w = np.array([it.weight for it in items])
    loads = [v @ X[:, k] for k in range(4)] + [w @ X.sum(1)]
    caps = [boot.zone_cap_units(z) for z in boot.zones()] + [boot.payload]
    for load, cap, active in zip(loads, caps, [v.sum() > c for c in caps[:4]] + [w.sum() > boot.payload]):
        if not active:
            continue
        r, sb = cap - load, []
        for c in reversed(slack_coeffs(cap)):
            sb.append(int(r >= c))
            r -= c * (r >= c)
        bits += sb[::-1]
    assert np.isclose(q.energy(np.array(bits)), obj)


def test_ising_matches_qubo():
    boot = Boot(L=60, W=90, H=45, payload=100, nx=1, ny=2)
    q = build_qubo(random_instance(3, 0), boot, method="unbalanced")
    H, const = qubo_to_ising(q)
    diag = np.real(H.to_matrix().diagonal()) + const
    assert np.allclose(diag, all_energies(q))


def test_cpsat_matches_brute_force_on_small_case():
    boot = Boot(L=60, W=90, H=45, payload=100, nx=1, ny=2)
    items = random_instance(4, 1)
    X, optimal, obj = solve_cpsat(items, boot)
    assert optimal and is_feasible(X, items, boot)
    q = build_qubo(items, boot, method="slack", penalty=1e5)
    x, e = brute_force(q)
    assert np.isclose(e, obj)


def test_layouts_are_valid():
    boot, items = Boot(), random_instance(14, 0)
    for m in ["greedy", "cpsat", "sa"]:
        s = solve(items, boot, m, time_limit=3, sweeps=300)
        boxes = all_boxes(s.states)
        assert sum(items[b.item].weight for b in boxes) <= boot.payload
        for a in boxes:
            assert 0 <= a.x and a.x + a.l <= boot.L + 1e-6 and 0 <= a.y and a.y + a.w <= boot.W + 1e-6
            assert a.z + a.h <= boot.H + 1e-6
            for b in boxes:
                if a is not b:
                    ov = [min(a.x + a.l, b.x + b.l) - max(a.x, b.x), min(a.y + a.w, b.y + b.w) - max(a.y, b.y),
                          min(a.z + a.h, b.z + b.h) - max(a.z, b.z)]
                    assert min(ov) <= 1e-6, "boxes overlap"
