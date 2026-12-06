"""QAOA for small instances of the zone-assignment QUBO (Qiskit, exact statevector)."""
from dataclasses import dataclass

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.optimize import minimize

from .solvers import all_energies


def qubo_to_ising(qubo):
    """x = (1 - z)/2  ->  H = sum h_i Z_i + sum J_ij Z_i Z_j + const."""
    Q, n = qubo.Q, qubo.n
    h = np.zeros(n)
    terms = []
    const = qubo.offset
    for i in range(n):
        const += Q[i, i] / 2
        h[i] -= Q[i, i] / 2
        for j in range(i + 1, n):
            J = Q[i, j] + Q[j, i]  # total coefficient of x_i x_j
            if abs(J) > 1e-12:
                const += J / 4
                h[i] -= J / 4
                h[j] -= J / 4
                terms.append(("ZZ", [i, j], J / 4))
    terms += [("Z", [i], h[i]) for i in range(n) if abs(h[i]) > 1e-12]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n), const


@dataclass
class QAOAResult:
    x: np.ndarray  # best sampled bitstring
    energy: float
    probs: np.ndarray  # probability of every bitstring
    energies: np.ndarray
    p_opt: float  # probability of measuring an optimal bitstring
    approx_ratio: float
    found_opt: bool
    history: list
    params: np.ndarray


def run_qaoa(qubo, reps=1, restarts=3, maxiter=200, shots=1024, seed=0):
    H, _ = qubo_to_ising(qubo)
    H = H / np.abs(H.coeffs).max()  # normalise so angles live in a sensible range
    ansatz = transpile(qaoa_ansatz(H, reps=reps), basis_gates=["h", "rx", "rz", "rzz"], optimization_level=1)

    E = all_energies(qubo)  # diagonal of the cost Hamiltonian (in QUBO units)
    rng = np.random.default_rng(seed)
    history, best = [], None

    def expected_energy(theta):
        probs = Statevector(ansatz.assign_parameters(theta)).probabilities()
        val = float(probs @ E)
        history.append(val)
        return val

    # first start: linear-ramp schedule (discretised annealing); others: random
    names = [p.name for p in ansatz.parameters]
    ramp = {f"γ[{k}]": 0.8 * (k + 0.5) / reps for k in range(reps)}
    ramp.update({f"β[{k}]": 0.8 * (1 - (k + 0.5) / reps) for k in range(reps)})
    starts = [np.array([ramp[nm] for nm in names])]
    starts += [rng.uniform(0, np.pi, len(names)) for _ in range(restarts - 1)]

    for theta0 in starts:
        res = minimize(expected_energy, theta0, method="COBYLA", options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res

    probs = Statevector(ansatz.assign_parameters(best.x)).probabilities()
    e_min, e_max = E.min(), E.max()
    opt = np.isclose(E, e_min)

    # measure: sample shots and keep the lowest-energy bitstring seen
    samples = rng.choice(len(probs), size=shots, p=probs / probs.sum())
    b = int(samples[np.argmin(E[samples])])
    x = np.array([(b >> i) & 1 for i in range(qubo.n)])

    return QAOAResult(
        x=x, energy=float(E[b]), probs=probs, energies=E,
        p_opt=float(probs[opt].sum()),
        approx_ratio=float((e_max - probs @ E) / (e_max - e_min)),
        found_opt=bool(opt[b]), history=history, params=best.x,
    )
