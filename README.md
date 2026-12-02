# Unraveling-Gauge Control and Ensemble–Trajectory Inversion of the Quantum Mpemba Effect

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24718789.svg)](https://doi.org/10.5281/zenodo.24718789)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release: v1.0.1](https://img.shields.io/badge/Release-v1.0.1-brightgreen.svg)](https://github.com/0xVora/unraveling-quantum-mpemba/releases/tag/v1.0.1)

**Author:** 0xVora (Independent Researcher)  
**Permanent Archive (Zenodo):** [10.5281/zenodo.24718789](https://doi.org/10.5281/zenodo.24718789) (Version `v1.0.1`: [10.5281/zenodo.24741656](https://doi.org/10.5281/zenodo.24741656); `v1.0.0`: [10.5281/zenodo.24718790](https://doi.org/10.5281/zenodo.24718790))

This repository contains the symbolic computer-algebra proofs, high-performance C++20 quantum trajectory and stochastic master equation (SME) simulation engine, numerical datasets, publication figures, and REVTeX 4.2 manuscript establishing **unraveling-gauge control and ensemble–trajectory inversion of the quantum Mpemba effect (QME)**.

Korean research summary and derivation guide: [`docs/summary_ko.md`](docs/summary_ko.md)  
Compiled manuscript PDF: [`paper/main.pdf`](paper/main.pdf)

---

## Summary of Physical Discovery

In Markovian open quantum systems governed by the Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) master equation $\dot{\rho} = \mathcal{L}[\rho]$, interfering the emitted bath radiation with coherent local oscillators $\boldsymbol{\alpha} \in \mathbb{C}^M$ and linear-optical unitaries $U \in U(M)$ leaves the generator $\mathcal{L}[\rho]$—and therefore the unconditional ensemble density matrix $\rho(t)$ at every time $t \ge 0$—mathematically invariant. No feedback or Hamiltonian modification is applied to the system.

We prove analytically and demonstrate across both minimal solvable qubits and interacting $N$-spin XXZ chains that **quantum Mpemba relaxation is fundamentally non-unique at the trajectory level**:

1. **Theorem 1 (Gauge Invariance vs. Trajectory Non-Invariance & Absorbing Dark-State Lemma)**: Under any partially monitored unraveling $(U, \boldsymbol{\alpha}; \eta)$ with detection efficiency $\eta \in [0, 1]$, the ensemble Mpemba crossing time $t_M^{\mathrm{ens}}$ is strictly gauge-invariant, whereas conditional purity, trajectory trace distance $\overline{D}_{\mathrm{traj}}(t; U, \boldsymbol{\alpha})$, conditional entanglement asymmetry $\overline{\Delta S_Q}(t; U, \boldsymbol{\alpha})$, and stopping-time distributions $P(\tau_\varepsilon | \psi_0; U, \boldsymbol{\alpha})$ depend continuously on $(U, \boldsymbol{\alpha}; \eta)$. Moreover, all $L_\mu^\dagger$ terms cancel identically in $\tilde{H}_{\mathrm{eff}}(\boldsymbol{\alpha})$, preserving any pure dark steady state $|0\rangle$ ($H|0\rangle = L_\mu|0\rangle = 0$) as an exact absorbing fixed point of every individual trajectory across all gauges.
2. **Theorem 2 (Four-Regime Mpemba Phase Diagram & Kolmogorov Monotonicity Proof of Inversion)**:
   - Unconditional ensemble relaxation of pure initial states $|\psi(\theta_0, \phi_0)\rangle$ under amplitude damping exhibits a Mpemba crossing if and only if $\theta_A + \theta_B > \pi$ ($\theta_A > \theta_B$), at the exact closed-form time
     $$\gamma t_M^{\mathrm{ens}}(\theta_A, \theta_B) = \ln\!\left(\frac{\sin^2(\theta_A/2) + \sin^2(\theta_B/2)}{\sin^2(\theta_A/2) + \sin^2(\theta_B/2) - 1}\right).$$
   - Under direct photodetection ($\alpha = 0$), exact renewal integration yields $\gamma\langle\tau_\varepsilon\rangle_{|1\rangle}(0) = 1 < \gamma\langle\tau_\varepsilon\rangle_{|+\rangle}(0) = \frac{1}{2}\ln\frac{1-\varepsilon^2}{\varepsilon^2} + \frac{1-2\varepsilon^2}{2(1-\varepsilon^2)}$ for $\varepsilon < 0.4502$ (concordant first-passage QME).
   - Under diffusive $X$-homodyne monitoring ($|\alpha| \to \infty, \varphi = 0$), exact solution of Kolmogorov's backward equation yields strictly positive derivative $T'(p) > 0$ on $(0, 1]$, proving pathwise **Mpemba inversion** with universal $\varepsilon$-independent excess hitting time $\gamma(\langle\tau_\varepsilon\rangle_{|1\rangle} - \langle\tau_\varepsilon\rangle_{|+\rangle}) = 0.5781496676\dots > 0$ (**Regime III: Ensemble-Only / Trajectory-Inverted QME**).
   - Conversely, when $\theta_A + \theta_B \le \pi$ (where ensemble QME is strictly forbidden), constructive vs. destructive quantum-jump interference at finite $|\alpha|$ induces genuine trajectory and first-passage Mpemba overtaking (**Regime IV: Gauge-Induced Trajectory-Only QME**).
3. **Theorem 3 / Many-Body Spin Chains & Experimental Threshold $\eta_c$**:
   - In periodic $N$-spin dissipative XXZ chains ($N = 4, 6, 8$) initialized in tilted ferromagnets, photon counting ($\alpha = 0$) projects onto definite $U(1)$ charge sectors and preserves trajectory entanglement-asymmetry QME, whereas homodyne unraveling ($|\alpha| \to \infty$) injects inter-sector coherence at every click/diffusive increment and suppresses trajectory QME.
   - Under imperfect detection efficiency $\eta \in [0, 1]$, trajectory Mpemba suppression emerges above a critical efficiency $\eta_c \approx 0.38$, well within reach of standard Josephson parametric amplifier (JPA/TWPA) superconducting circuit-QED architectures ($\eta \approx 0.50\text{--}0.80$).

---

## Repository Structure

```text
.
├── Makefile                                # Cross-platform build, simulation, test, and PDF pipeline
├── requirements.txt                        # Python scientific computing & verification dependencies
├── CITATION.cff                            # CFF 1.2.0 machine-readable citation metadata
├── .zenodo.json                            # Zenodo archive metadata
├── LICENSE                                 # MIT License
├── src/
│   ├── symbolic/
│   │   └── gauge_invariance_and_fpt.py     # SymPy computer-algebra proofs & Kolmogorov quadrature
│   └── cpp/
│       └── trajectory_engine.cpp           # Multi-threaded C++20 Gillespie jump & Rouchon-Milstein SME engine
├── scripts/
│   ├── run_experiments.py                  # Generates exp1..exp5 JSON datasets in data/
│   ├── generate_figures.py                 # Produces publication vector PDFs in paper/figures/
│   ├── verify_bib.py                       # Verifies all BibTeX DOIs/arXiv IDs & titles via live APIs
│   └── build_arxiv_bundle.py               # Packages AutoTeX-ready arXiv source tarball in dist/
├── tests/
│   ├── test_symbolic_proofs.py             # Unit tests for exact theorems and closed-form identities
│   └── test_numerical_consistency.py       # Cross-validation of C++20 engine vs analytical & SciPy solvers
├── data/                                   # Deterministic simulation outputs & symbolic benchmarks
├── paper/
│   ├── main.tex                            # REVTeX 4.2 manuscript with complete mathematical appendices
│   ├── references.bib                      # 27 API-verified bibliographic references
│   ├── figures/                            # Vector PDF figures (Fig. 1 - Fig. 5)
│   └── main.pdf                            # Compiled Physical Review style manuscript
└── docs/
    └── summary_ko.md                       # Detailed Korean overview of theory, proofs, and results
```

---

## Reproducibility Instructions

### Prerequisites

- **C++20 compiler & LAPACK:** `clang++` with Apple `Accelerate` on macOS, or `g++` with `-llapack -lblas` on Linux
- **Python 3.11+:** create a virtual environment and install dependencies from `requirements.txt`:
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  ```
- **LaTeX:** `tectonic` (`brew install tectonic` on macOS) or a standard TeX Live distribution with `revtex4-2`

### Quick Verification (Tests, Figures, Bibliography Check, and PDF Compilation)

```bash
make engine
make symbolic
make test
make verify-bib
make figures
make paper
make arxiv
```

Running `make arxiv` produces an arXiv AutoTeX-ready source archive at `dist/unraveling-quantum-mpemba-arxiv.tar.gz` containing `main.tex` (with `\pdfoutput=1`), the precompiled `main.bbl`, and `figures/fig1..fig5.pdf`.

### Full Regeneration of All Monte Carlo Datasets from Scratch

```bash
make all
```

All stochastic simulations use deterministic per-trajectory `SplitMix64` / `Xoshiro256**` seeding (`seed ^ (traj_id * 0x9e3779b97f4a7c15ULL)`), guaranteeing bit-identical outputs regardless of CPU thread count.
