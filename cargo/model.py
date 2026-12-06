"""Zone-assignment model and its QUBO form.

x[i, k] = 1 if item i is loaded in zone k.

    minimise   -sum_ik p_i x_ik  +  bal * sum(p) * (m_x^2 + m_y^2)
    subject to sum_k x_ik <= 1               (each item at most once)
               sum_i v_i x_ik <= cap_k        (zone volume)
               sum_ik w_i x_ik <= payload     (payload)

m_x, m_y are the normalised centre-of-gravity offsets from the boot centre
(-0.5 .. 0.5 at zone level). The squared balance term is what makes this a
natural QUBO: it is quadratic in x by construction.
"""
import numpy as np


class QUBO:
    """E(x) = x^T Q x + offset, Q symmetric, x binary."""

    def __init__(self, n_vars):
        self.Q = np.zeros((n_vars, n_vars))
        self.offset = 0.0
        self.labels = [None] * n_vars

    @property
    def n(self):
        return len(self.Q)

    def add_linear(self, i, c):
        self.Q[i, i] += c

    def add_pair(self, i, j, c):
        self.Q[i, j] += c / 2
        self.Q[j, i] += c / 2

    def add_square(self, a, const, weight):
        """Add weight * (a.x + const)^2, with a a full-length coefficient vector."""
        self.Q += weight * np.outer(a, a)
        self.Q[np.diag_indices(self.n)] += weight * 2 * const * a
        self.offset += weight * const ** 2

    def add_linear_expr(self, a, const, weight):
        """Add weight * (a.x + const)."""
        self.Q[np.diag_indices(self.n)] += weight * a
        self.offset += weight * const

    def energy(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            return float(x @ self.Q @ x + self.offset)
        return np.einsum("bi,ij,bj->b", x, self.Q, x) + self.offset


def slack_coeffs(cap):
    """Binary-expansion coefficients that can represent every integer 0..cap."""
    coeffs, b = [], 1
    while sum(coeffs) + b <= cap:
        coeffs.append(b)
        b *= 2
    if cap - sum(coeffs) > 0:
        coeffs.append(cap - sum(coeffs))
    return coeffs


def build_qubo(items, boot, bal=4.0, penalty=None, method="slack", lam=(1.0, 0.5)):
    """Build the QUBO.

    method="slack":      exact inequality penalties with binary slack variables.
    method="unbalanced": slack-free 'unbalanced penalisation'
                         (Montanez-Barrera et al., 2023): -l1*h + l2*h^2 with h = (cap - load)/cap.
                         Fewer qubits, which is what makes QAOA runs feasible.
    """
    zones = boot.zones()
    n, K = len(items), len(zones)
    p = np.array([it.priority for it in items], float)
    w = np.array([it.weight for it in items], float)
    v = np.array([it.vol_units for it in items], float)
    caps = [boot.zone_cap_units(z) for z in zones]
    # penalty weights (tuned on small instances against brute force, see run_benchmark.py)
    pen = penalty if penalty is not None else (20 if method == "slack" else 1) * p.max()
    pen_onehot = 2 * p.max()

    # variable layout: item-zone bits first, then slack bits.
    # A constraint that cannot be violated even with every item loaded is dropped.
    constraints = [(k, caps[k]) for k in range(K) if v.sum() > caps[k]]
    if w.sum() > boot.payload:
        constraints.append(("payload", boot.payload))
    n_slack = sum(len(slack_coeffs(c)) for _, c in constraints) if method == "slack" else 0
    q = QUBO(n * K + n_slack)
    idx = lambda i, k: i * K + k
    for i in range(n):
        for k in range(K):
            q.labels[idx(i, k)] = f"x[{i},{zones[k].name}]"

    # 1) value
    for i in range(n):
        for k in range(K):
            q.add_linear(idx(i, k), -p[i])

    # 2) balance (normalised centre-of-gravity offsets, squared)
    for axis, n_axis in (("dx", boot.nx), ("dy", boot.ny)):
        a = np.zeros(q.n)
        for i in range(n):
            for k, z in enumerate(zones):
                a[idx(i, k)] = w[i] * getattr(z, axis) / (n_axis * boot.payload)
        if a.any():
            q.add_square(a, 0.0, bal * p.sum())

    # 3) each item in at most one zone (pairwise penalty, no slack needed)
    for i in range(n):
        for k in range(K):
            for l in range(k + 1, K):
                q.add_pair(idx(i, k), idx(i, l), pen_onehot)

    # 4) capacity constraints: zone volumes and payload
    s = n * K
    for key, cap in constraints:
        a = np.zeros(q.n)
        for i in range(n):
            if key == "payload":
                a[[idx(i, k) for k in range(K)]] = w[i]
            else:
                a[idx(i, key)] = v[i]
        if method == "slack":
            for c in slack_coeffs(cap):
                a[s] = c
                q.labels[s] = f"s[{key}]"
                s += 1
        # constraints are written in units of capacity: y = (load - cap) / cap
        a, const = a / cap, -1.0
        if method == "slack":
            q.add_square(a, const, pen)
        else:
            # h = -y >= 0 wanted:  -l1*h + l2*h^2 = l1*y + l2*y^2
            l1, l2 = lam
            q.add_linear_expr(a, const, pen * l1)
            q.add_square(a, const, pen * l2)
    return q


def decode(x, n_items, n_zones):
    """Bit vector -> n x K assignment matrix (slack bits dropped)."""
    return np.asarray(x[: n_items * n_zones]).reshape(n_items, n_zones).astype(int)


def is_feasible(X, items, boot):
    zones = boot.zones()
    if (X.sum(1) > 1).any():
        return False
    v = np.array([it.vol_units for it in items])
    w = np.array([it.weight for it in items])
    for k, z in enumerate(zones):
        if v @ X[:, k] > boot.zone_cap_units(z):
            return False
    return w @ X.sum(1) <= boot.payload


def model_objective(X, items, boot, bal=4.0):
    """True (constrained) objective at zone level; lower is better."""
    zones = boot.zones()
    p = np.array([it.priority for it in items], float)
    w = np.array([it.weight for it in items], float)
    dx = np.array([z.dx for z in zones]) / boot.nx
    dy = np.array([z.dy for z in zones]) / boot.ny
    mx = w @ X @ dx / boot.payload
    my = w @ X @ dy / boot.payload
    return -p @ X.sum(1) + bal * p.sum() * (mx ** 2 + my ** 2)
