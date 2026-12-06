# Hybrid Quantum-Classical Optimisation for Automotive Cargo Packing

**Live demo:** https://hybrid-quantum-cargo-packing.streamlit.app &nbsp;·&nbsp; **Project page:** https://chint4n.github.io/hybrid-quantum-cargo-packing/

Which bags go into a car boot, and where, so that the most important luggage is carried and the
vehicle's centre of gravity (CoG) stays central? This repo benchmarks classical, quantum-inspired
and gate-based quantum solvers on that problem, using a **hybrid decomposition**: the combinatorial
core (item → load zone) is written as a QUBO, and the geometry (3D placement, rotations, support)
is handled classically.

![Example layout](results/layout_example.png)

## Problem

- Boot 100 × 120 × 55 cm (≈ 660 L), payload 120 kg, split into 4 load zones (front/rear × left/right).
- 8–20 realistic items (cabin/medium suitcases, duffels, crates, cooler box, toolbox …) with size,
  weight and a priority 1–10.
- Goal: maximise packed priority, penalise CoG offset, respect zone volume and payload.

## Formulation

Binary $x_{ik}=1$ if item $i$ goes in zone $k$:

$$
\min_x \; -\sum_{i,k} p_i x_{ik} \;+\; \lambda \Big(\sum_i p_i\Big)\,\big(m_x^2 + m_y^2\big),
\qquad m_y = \frac{1}{n_y P}\sum_{i,k} w_i\, d^{y}_{k}\, x_{ik}
$$

subject to $\sum_k x_{ik}\le 1$, $\sum_i v_i x_{ik}\le C_k$, $\sum_{i,k} w_i x_{ik}\le P$.

The balance term is already quadratic, so the model maps naturally to a **QUBO**:

| Constraint | QUBO encoding |
|---|---|
| one zone per item | pairwise penalty $x_{ik}x_{il}$ (no slack) |
| zone volume, payload | binary slack variables (exact) **or** slack-free *unbalanced penalisation* $-\ell_1 h + \ell_2 h^2$ (fewer qubits) |
| redundant constraints | dropped automatically (fewer variables) |

## Pipeline

```
items ─► zone assignment ─► repair ─► 3D placement ─► fill leftovers ─► metrics
          ├ Greedy (baseline)            extreme-point heuristic,
          ├ CP-SAT (exact, OR-Tools)     6 rotations, 70 % support
          ├ QUBO + simulated annealing   rule, right zones mirrored
          └ QUBO + QAOA (Qiskit)
```

Every solver goes through the same repair → placement → fill stage, so the comparison is fair.

## Results

20 instances (4 sizes × 5 seeds), CP-SAT limited to 10 s. Score = packed priority − balance penalty, measured on the **final 3D layout**.

| Items | Greedy score | CP-SAT score | Hybrid SA score | CP-SAT time | Hybrid SA time |
|---:|---:|---:|---:|---:|---:|
| 8  | 48.3 | 49.5 | **49.6** | 0.1 s | 0.7 s |
| 12 | 62.7 | 66.8 | **69.6** | 5.6 s | 1.0 s |
| 16 | 67.1 | 76.3 | **80.4** | 6.3 s | 1.4 s |
| 20 | 76.9 | **81.9** | 79.1 | 4.0 s | 1.6 s |

![Quality and runtime](results/quality_runtime.png)

**QAOA** (statevector, 2-zone boot, 2n qubits, COBYLA with a linear-ramp start):

| Items (qubits) | p = 1 | p = 2 | p = 3 | P(optimum) at p = 3 | random guess |
|---|---:|---:|---:|---:|---:|
| 3 (6)  | 0.919 | 0.964 | 0.966 | 0.282 | 0.016 |
| 4 (8)  | 0.897 | 0.959 | 0.965 | 0.156 | 0.004 |
| 5 (10) | 0.912 | 0.954 | 0.968 | 0.068 | 0.001 |

(first three columns = approximation ratio)

![QAOA depth](results/qaoa_depth.png)

### What I learned

- **Hybrid SA ≈ CP-SAT end to end** (1.03× CP-SAT's mean score, 2.5–5× faster at 12–20 items). CP-SAT is
  exact only for the *zone* model, and the final 3D packing loses some of that edge.
- **At model level, CP-SAT still wins** (e.g. −100.1 vs −91.6 objective at 20 items). Slack-based QUBOs
  are rugged for single-bit-flip annealing, so penalty tuning matters.
- **QAOA improves with depth** (approximation ratio 0.90 → 0.97, P(optimum) up to ~70× random), but
  is limited to toy sizes in simulation. Unbalanced penalisation saves the slack qubits (8 instead of ~18
  for 4 items), but its ground state matched the true optimum in 80 % of test cases, so the classical
  repair step is essential.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # interactive demo
python run_benchmark.py       # regenerate results/ (~5 min)
python -m pytest -q           # sanity checks (QUBO = model, Ising = QUBO, CP-SAT = brute force)
```

## Repo layout

```
cargo/
  instance.py    boot, zones, item catalogue, instance generator
  model.py       QUBO builder (slack / unbalanced), feasibility, objective
  solvers.py     simulated annealing (vectorised), brute force, CP-SAT
  qaoa.py        QUBO -> Ising, Qiskit QAOA ansatz, statevector optimisation
  placement.py   3D extreme-point placement with rotations and support check
  pipeline.py    repair, layout, fill, metrics, solve()
app.py           Streamlit demo
run_benchmark.py benchmark + plots -> results/
docs/            GitHub Pages project page
tests/           pytest checks
```

## Limitations / next steps

- Zone-level CoG model; height (vertical CoG) is only reported, not optimised.
- QAOA on a statevector simulator only; next: noisy simulation and IBM hardware runs, warm-start QAOA.
- Annealing could use multi-flip moves or parallel tempering; a D-Wave hybrid solver run would be a natural comparison.

---
Chintan Marodiya · M.E. Mechanical Engineering, BITS Pilani Hyderabad · MIT License
