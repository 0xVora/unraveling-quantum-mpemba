"""
Cross-validation unit tests comparing the C++20 quantum trajectory engine against:
  1. Exact analytical closed-form Lindblad ensemble solutions (all gauges alpha, all eta).
  2. Exact photon-counting (alpha = 0) and Kolmogorov-ODE homodyne (alpha -> inf) MFPTs.
  3. Exact eta = 0 deterministic collapse onto unconditional Lindblad evolution.
  4. Independent Python/SciPy exact superoperator solver for the interacting N=4 XXZ chain.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.symbolic.gauge_invariance_and_fpt import (
    ensemble_trace_distance,
    homodyne_mfpt,
    photon_counting_mfpt,
)

ENGINE = ROOT / "bin" / "trajectory_engine"


def run_engine(args: list[str]) -> dict:
    proc = subprocess.run(
        [str(ENGINE), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def test_gauge_invariance_of_ensemble_across_unravelings():
    """Verify E[rho_c(t)] matches exact exp(L t)[rho_0] for alpha=0, finite complex alpha, and homodyne."""
    theta0 = 0.65 * math.pi
    configs = [
        ["--alpha", "0.0", "--varphi", "0.0", "--homodyne", "0"],
        ["--alpha", "0.9", "--varphi", "0.7", "--homodyne", "0"],
        ["--alpha", "0.0", "--varphi", "0.4", "--homodyne", "1", "--eta", "1.0"],
        ["--alpha", "0.0", "--varphi", "1.1", "--homodyne", "1", "--eta", "0.6"],
    ]
    for cfg in configs:
        res = run_engine(
            [
                "--mode", "qubit",
                "--theta0", str(theta0),
                "--phi0", "0.3",
                "--tmax", "4.0",
                "--dt", "0.001",
                "--stride", "50",
                "--ntraj", "25000",
                "--cdf", "0",
                *cfg,
            ]
        )
        times = np.array(res["times"])
        d_mc = np.array(res["d_ens_mc"])
        d_exact = ensemble_trace_distance(times, theta0, gamma=1.0)
        max_err = float(np.max(np.abs(d_mc - d_exact)))
        assert max_err < 0.006, f"Gauge invariance violated for {cfg}: max_err={max_err}"


def test_mfpt_matches_exact_analytical_formulas():
    """Verify Monte Carlo MFPT agrees with exact closed-form jump & Kolmogorov-ODE homodyne MFPTs."""
    eps = 0.10
    # 1. Photon counting (alpha = 0) for |1> and |+>
    for theta0 in [math.pi, 0.5 * math.pi]:
        exact = photon_counting_mfpt(theta0, eps, gamma=1.0)
        res = run_engine(
            [
                "--mode", "qubit",
                "--theta0", str(theta0),
                "--phi0", "0.0",
                "--alpha", "0.0",
                "--homodyne", "0",
                "--eps", str(eps),
                "--tmax", "20.0",
                "--dt", "0.001",
                "--stride", "200",
                "--ntraj", "40000",
                "--cdf", "0",
            ]
        )
        err = abs(res["mfpt"] - exact)
        tol = max(3.5 * res["mfpt_stderr"], 0.015)
        assert err < tol, f"Jump MFPT mismatch at theta={theta0}: mc={res['mfpt']} vs exact={exact}"

    # 2. Diffusive X-homodyne (|alpha| -> inf, varphi = 0) for |1> (p0=1) and |+> (p0=0.5)
    for theta0, p0 in [(math.pi, 1.0), (0.5 * math.pi, 0.5)]:
        exact = homodyne_mfpt(p0, eps, gamma=1.0)
        res = run_engine(
            [
                "--mode", "qubit",
                "--theta0", str(theta0),
                "--phi0", "0.0",
                "--varphi", "0.0",
                "--homodyne", "1",
                "--eta", "1.0",
                "--eps", str(eps),
                "--tmax", "30.0",
                "--dt", "0.0005",
                "--stride", "500",
                "--ntraj", "40000",
                "--cdf", "0",
            ]
        )
        err = abs(res["mfpt"] - exact)
        tol = max(3.5 * res["mfpt_stderr"], 0.025)
        assert err < tol, f"Homodyne MFPT mismatch at p0={p0}: mc={res['mfpt']} vs exact={exact}"


def test_eta_zero_collapses_to_deterministic_ensemble():
    """At detection efficiency eta = 0, trajectory trace distance must equal ensemble trace distance."""
    theta0 = 0.6 * math.pi
    res = run_engine(
        [
            "--mode", "qubit",
            "--theta0", str(theta0),
            "--homodyne", "1",
            "--eta", "0.0",
            "--tmax", "4.0",
            "--dt", "0.0005",
            "--stride", "50",
            "--ntraj", "8",
            "--cdf", "0",
        ]
    )
    times = np.array(res["times"])
    d_traj = np.array(res["d_traj_mean"])
    d_exact = ensemble_trace_distance(times, theta0, gamma=1.0)
    assert float(np.max(np.abs(d_traj - d_exact))) < 5e-4


def _exact_xxz_ensemble_asymmetry(n_spins: int, J: float, dz: float, gamma: float, theta0: float, times: np.ndarray) -> np.ndarray:
    """Independent exact density-matrix integration of N=4 XXZ Lindblad chain in Python/SciPy."""
    dim = 1 << n_spins
    ell = n_spins // 2
    dimA = 1 << ell
    dimB = 1 << (n_spins - ell)

    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    # Match C++ bit convention: bit j=1 is excited |1>, bit j=0 is ground |0>.
    # In basis [|0>, |1>]: sigma_- maps |1> -> |0>, so [[0, 1], [0, 0]], sz = [[-1, 0], [0, 1]],
    # and sz_j sz_{j+1} = +1 if bits match and -1 if bits differ.
    sm_01 = np.array([[0, 1], [0, 0]], dtype=complex)
    sz_01 = np.array([[-1, 0], [0, 1]], dtype=complex)

    def embed(op: np.ndarray, site: int) -> np.ndarray:
        # Little-endian bit ordering: site 0 is least-significant bit (rightmost Kronecker factor)
        factors = [op if j == site else np.eye(2, dtype=complex) for j in reversed(range(n_spins))]
        out = factors[0]
        for f in factors[1:]:
            out = np.kron(out, f)
        return out

    H = np.zeros((dim, dim), dtype=complex)
    for j in range(n_spins):
        k = (j + 1) % n_spins
        H += J * (embed(sx, j) @ embed(sx, k) + embed(sy, j) @ embed(sy, k) + dz * embed(sz_01, j) @ embed(sz_01, k))

    Ls = [math.sqrt(gamma) * embed(sm_01, j) for j in range(n_spins)]

    # Superoperator L_super acting on column-stacked vec(rho): vec(A rho B) = (B^T kron A) vec(rho)
    I_d = np.eye(dim, dtype=complex)
    L_sup = -1j * (np.kron(I_d, H) - np.kron(H.T, I_d))
    for L in Ls:
        LdL = L.conj().T @ L
        L_sup += np.kron(L.conj(), L) - 0.5 * (np.kron(I_d, LdL) + np.kron(LdL.T, I_d))

    psi_single = np.array([math.cos(0.5 * theta0), math.sin(0.5 * theta0)], dtype=complex)
    psi0 = psi_single
    for _ in range(n_spins - 1):
        psi0 = np.kron(psi0, psi_single)
    rho0_vec = np.outer(psi0, psi0.conj()).reshape(-1, order="F")

    def vn_entropy(mat: np.ndarray) -> float:
        vals = linalg.eigvalsh(mat)
        vals = vals[vals > 1e-15]
        return float(-np.sum(vals * np.log(vals)))

    asym_out = []
    dt_step = times[1] - times[0]
    prop = linalg.expm(L_sup * dt_step)
    cur = rho0_vec.copy()
    for idx in range(len(times)):
        if idx > 0:
            cur = prop @ cur
        rho = cur.reshape((dim, dim), order="F")
        # Reshape (dimB, dimA, dimB, dimA) and trace over dimB
        rho_t = rho.reshape((dimB, dimA, dimB, dimA))
        rhoA = np.einsum("brcd,bc->rd", rho_t, np.eye(dimB))
        rhoAQ = rhoA.copy()
        for r in range(dimA):
            qr = r.bit_count()
            for c in range(dimA):
                if qr != c.bit_count():
                    rhoAQ[r, c] = 0.0
        asym_out.append(max(0.0, vn_entropy(rhoAQ) - vn_entropy(rhoA)))
    return np.array(asym_out)


def test_manybody_xxz_matches_exact_lindblad_superoperator():
    """Cross-validate C++20 many-body trajectory solver against exact 16x16 superoperator for N=4 across jump, finite-alpha Strang, and homodyne."""
    theta0 = 0.55 * math.pi
    configs = [
        ("jump_0", ["--alpha", "0.0", "--homodyne", "0"]),
        ("alpha_0p9", ["--alpha", "0.9", "--homodyne", "0"]),
        ("homodyne", ["--alpha", "0.0", "--homodyne", "1"]),
    ]
    asym_exact = None
    for lbl, extra in configs:
        res = run_engine(
            [
                "--mode", "manybody",
                "--nspins", "4",
                "--J", "1.5",
                "--dz", "0.4",
                "--gamma", "0.5",
                "--theta0", str(theta0),
                "--tmax", "2.5",
                "--dt", "0.002",
                "--stride", "50",
                "--ntraj", "2500",
                *extra,
            ]
        )
        times = np.array(res["times"])
        if asym_exact is None:
            asym_exact = _exact_xxz_ensemble_asymmetry(4, 1.5, 0.4, 0.5, theta0, times)
        asym_mc = np.array(res["asym_ens"])
        max_diff = float(np.max(np.abs(asym_mc - asym_exact)))
        assert max_diff < 0.015, f"Many-body ensemble asymmetry mismatch ({lbl}): max_diff={max_diff}"


def test_driven_qubit_lep_mpemba_quadrature_inversion():
    """Verify driven qubit past LEP (Omega = 0.8*gamma > gamma/4) inverts MFPT at X-homodyne (varphi=0) and restores QME at Y-homodyne (varphi=pi/2)."""
    common = [
        "--mode", "qubit", "--omega", "0.8", "--gamma", "1.0",
        "--eps", "0.15", "--tmax", "15.0", "--dt", "0.001",
        "--ntraj", "20000", "--fpt_only", "1", "--cdf", "0",
    ]
    ra_jmp = run_engine([*common, "--theta0", str(math.pi), "--phi0", "0.0", "--alpha", "0.0", "--homodyne", "0"])
    rb_jmp = run_engine([*common, "--theta0", str(0.5 * math.pi), "--phi0", "0.0", "--alpha", "0.0", "--homodyne", "0"])
    assert ra_jmp["mfpt"] < rb_jmp["mfpt"]

    ra_xhom = run_engine([*common, "--theta0", str(math.pi), "--phi0", "0.0", "--varphi", "0.0", "--homodyne", "1"])
    rb_xhom = run_engine([*common, "--theta0", str(0.5 * math.pi), "--phi0", "0.0", "--varphi", "0.0", "--homodyne", "1"])
    assert ra_xhom["mfpt"] > rb_xhom["mfpt"]

    ra_yhom = run_engine([*common, "--theta0", str(math.pi), "--phi0", "0.0", "--varphi", str(0.5 * math.pi), "--homodyne", "1"])
    rb_yhom = run_engine([*common, "--theta0", str(0.5 * math.pi), "--phi0", "0.0", "--varphi", str(0.5 * math.pi), "--homodyne", "1"])
    assert ra_yhom["mfpt"] < rb_yhom["mfpt"]
