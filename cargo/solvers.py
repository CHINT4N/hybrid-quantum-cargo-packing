"""Classical and quantum-inspired solvers for the zone-assignment model."""
import numpy as np
from ortools.sat.python import cp_model

from .model import model_objective


# ---------- quantum-inspired: simulated annealing on the QUBO ----------
def simulated_annealing(qubo, sweeps=1500, chains=16, t_end=0.05, seed=0):
    """Single-bit-flip Metropolis annealing, many chains run in parallel (vectorised).

    Flip of bit i changes the energy by  dE = (1 - 2x_i) * (Q_ii + 2 * sum_{j!=i} Q_ij x_j).
    """
    rng = np.random.default_rng(seed)
    Q, n = qubo.Q, qubo.n
    d = np.diag(Q)
    x = rng.integers(0, 2, (chains, n)).astype(float)
    f = 2 * x @ Q  # local fields

    dE0 = np.abs((1 - 2 * x) * (d + f - 2 * d * x))
    t_start = max(np.percentile(dE0, 50), 10 * t_end)
    temps = np.geomspace(t_start, t_end, sweeps)

    energy = qubo.energy(x)
    best_x, best_e = x.copy(), energy.copy()
    rows = np.arange(chains)
    for T in temps:
        for i in rng.permutation(n):
            xi = x[:, i]
            delta = 1 - 2 * xi
            dE = delta * (d[i] + f[:, i] - 2 * d[i] * xi)
            accept = (dE <= 0) | (rng.random(chains) < np.exp(-np.clip(dE, 0, None) / T))
            if accept.any():
                step = delta * accept
                x[:, i] += step
                f += 2 * np.outer(step, Q[i])
                energy += dE * accept
        better = energy < best_e
        best_x[better], best_e[better] = x[better], energy[better]
    b = int(np.argmin(best_e))
    return best_x[b].astype(int), float(best_e[b])


# ---------- exact enumeration (small QUBOs, used to check QAOA) ----------
def all_energies(qubo):
    """Energy of every bitstring; index b <-> x_i = (b >> i) & 1 (Qiskit qubit order)."""
    n = qubo.n
    if n > 22:
        raise ValueError("too many variables for brute force")
    b = np.arange(2 ** n)
    X = ((b[:, None] >> np.arange(n)) & 1).astype(float)
    return qubo.energy(X)


def brute_force(qubo):
    E = all_energies(qubo)
    b = int(np.argmin(E))
    return np.array([(b >> i) & 1 for i in range(qubo.n)]), float(E[b])


# ---------- classical exact: CP-SAT on the constrained model ----------
def solve_cpsat(items, boot, bal=4.0, time_limit=10.0, workers=8):
    """Same objective as the QUBO, but with hard constraints and integer arithmetic."""
    zones = boot.zones()
    n, K = len(items), len(zones)
    p = [it.priority for it in items]
    w = [it.weight for it in items]
    v = [it.vol_units for it in items]

    m = cp_model.CpModel()
    x = [[m.new_bool_var(f"x{i}_{k}") for k in range(K)] for i in range(n)]
    for i in range(n):
        m.add(sum(x[i]) <= 1)
    for k, z in enumerate(zones):
        m.add(sum(v[i] * x[i][k] for i in range(n)) <= boot.zone_cap_units(z))
    m.add(sum(w[i] * x[i][k] for i in range(n) for k in range(K)) <= boot.payload)

    # integer moments; normalised offset m = M / (n_axis * payload)
    W = sum(w)
    obj_bal = []
    Dx, Dy = boot.nx * boot.payload, boot.ny * boot.payload
    for axis, D_other in (("dx", Dy), ("dy", Dx)):
        coeffs = [getattr(z, axis) for z in zones]
        if not any(coeffs):
            continue
        bound = W * max(abs(c) for c in coeffs)
        M = m.new_int_var(-bound, bound, f"M_{axis}")
        m.add(M == sum(w[i] * coeffs[k] * x[i][k] for i in range(n) for k in range(K)))
        sq = m.new_int_var(0, bound * bound, f"sq_{axis}")
        m.add_multiplication_equality(sq, [M, M])
        obj_bal.append(D_other ** 2 * sq)

    # objective scaled by 100 * Dx^2 * Dy^2 so that every coefficient is an integer
    scale = Dx ** 2 * Dy ** 2
    c_bal = int(round(100 * bal * sum(p)))
    m.minimize(sum(-100 * p[i] * scale * x[i][k] for i in range(n) for k in range(K))
               + c_bal * sum(obj_bal))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    status = solver.solve(m)
    X = np.array([[solver.value(x[i][k]) for k in range(K)] for i in range(n)], dtype=int)
    optimal = status == cp_model.OPTIMAL
    return X, optimal, model_objective(X, items, boot, bal)
