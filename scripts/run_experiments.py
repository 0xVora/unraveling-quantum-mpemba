"""
Production numerical experiments generating all datasets for the manuscript:
  - exp1_invariance.json: Unconditional gauge invariance vs trajectory splitting & critical |alpha_c|.
  - exp2_phase_diagram.json: Full 4-regime Ensemble-Trajectory Mpemba phase diagram in (theta_A, |alpha|).
  - exp3_fpt_regimes.json: First-passage CDFs & MFPT inversion (Regime III) and gauge-induction (Regime IV),
                           plus driven-dissipative qubit beyond the Liouvillian Exceptional Point.
  - exp4_manybody_xxz.json: Interacting N=4,6,8 XXZ spin chain entanglement asymmetry Mpemba inversion.
  - exp5_efficiency_circuit_qed.json: Finite photodetection efficiency eta in [0, 1] and critical eta_c.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.symbolic.gauge_invariance_and_fpt import (
    ensemble_mpemba_crossing_time,
    ensemble_trace_distance,
    homodyne_mfpt,
    photon_counting_mfpt,
)

ENGINE = ROOT / "bin" / "trajectory_engine"
DATA_DIR = ROOT / "data"


def run_cpp(args: list[str]) -> dict:
    proc = subprocess.run([str(ENGINE), *args], check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def find_first_crossing_time(
    times: np.ndarray, curve_a: np.ndarray, curve_b: np.ndarray, min_margin: float = 1.5e-3
) -> float | None:
    """
    Given curve_a(0) > curve_b(0), find first time t_M where curve_a(t) crosses below curve_b(t)
    and subsequently achieves at least `min_margin` advantage (avoiding pure Monte Carlo noise).
    """
    diff = curve_a - curve_b  # Initially > 0; crossing means diff < 0
    if np.min(diff[1:]) > -min_margin:
        return None
    for k in range(1, len(diff)):
        if diff[k - 1] > 0.0 and diff[k] <= 0.0:
            # Verify sustained negative excursion after k
            if np.min(diff[k : min(len(diff), k + 15)]) <= -0.5 * min_margin or np.min(diff[k:]) <= -min_margin:
                frac = diff[k - 1] / (diff[k - 1] - diff[k] + 1e-30)
                return float(times[k - 1] + frac * (times[k] - times[k - 1]))
    return None


def run_exp1_invariance() -> None:
    print("[Exp 1] Running gauge invariance vs trajectory splitting...")
    theta_a = math.pi
    theta_b = 0.5 * math.pi
    gauges = [
        {"label": "alpha_0", "alpha": 0.0, "homodyne": 0},
        {"label": "alpha_0p55", "alpha": 0.55, "homodyne": 0},
        {"label": "alpha_1p25", "alpha": 1.25, "homodyne": 0},
        {"label": "homodyne_inf", "alpha": 0.0, "homodyne": 1},
    ]
    curves = {}
    times_ref = None
    for idx, g in enumerate(gauges):
        res_a = run_cpp(
            [
                "--mode", "qubit",
                "--theta0", str(theta_a), "--phi0", "0.0",
                "--alpha", str(g["alpha"]), "--varphi", "0.0",
                "--homodyne", str(g["homodyne"]),
                "--tmax", "4.5", "--dt", "0.001", "--stride", "25",
                "--ntraj", "60000", "--cdf", "0", "--seed", str(100 + 2 * idx),
            ]
        )
        res_b = run_cpp(
            [
                "--mode", "qubit",
                "--theta0", str(theta_b), "--phi0", "0.0",
                "--alpha", str(g["alpha"]), "--varphi", "0.0",
                "--homodyne", str(g["homodyne"]),
                "--tmax", "4.5", "--dt", "0.001", "--stride", "25",
                "--ntraj", "60000", "--cdf", "0", "--seed", str(101 + 2 * idx),
            ]
        )
        times_ref = np.array(res_a["times"])
        tm_traj = find_first_crossing_time(
            times_ref, np.array(res_a["d_traj_mean"]), np.array(res_b["d_traj_mean"]), min_margin=1.5e-3
        )
        curves[g["label"]] = {
            "d_ens_a": res_a["d_ens_mc"],
            "d_ens_b": res_b["d_ens_mc"],
            "d_traj_a": res_a["d_traj_mean"],
            "d_traj_b": res_b["d_traj_mean"],
            "tm_traj": tm_traj,
        }

    # Fine scan of |alpha| to track divergence of t_M^{traj}(|alpha|)
    alpha_scan = np.linspace(0.0, 0.22, 23)
    tm_scan = []
    for k, al in enumerate(alpha_scan):
        ra = run_cpp(
            [
                "--mode", "qubit", "--theta0", str(theta_a), "--phi0", "0.0",
                "--alpha", str(float(al)), "--varphi", "0.0", "--homodyne", "0",
                "--tmax", "6.5", "--dt", "0.001", "--stride", "25",
                "--ntraj", "45000", "--cdf", "0", "--seed", str(300 + 2 * k),
            ]
        )
        rb = run_cpp(
            [
                "--mode", "qubit", "--theta0", str(theta_b), "--phi0", "0.0",
                "--alpha", str(float(al)), "--varphi", "0.0", "--homodyne", "0",
                "--tmax", "6.5", "--dt", "0.001", "--stride", "25",
                "--ntraj", "45000", "--cdf", "0", "--seed", str(301 + 2 * k),
            ]
        )
        t_arr = np.array(ra["times"])
        tm_val = find_first_crossing_time(
            t_arr, np.array(ra["d_traj_mean"]), np.array(rb["d_traj_mean"]), min_margin=1.2e-3
        )
        tm_scan.append(tm_val)

    out = {
        "times": times_ref.tolist(),
        "d_ens_exact_a": ensemble_trace_distance(times_ref, theta_a).tolist(),
        "d_ens_exact_b": ensemble_trace_distance(times_ref, theta_b).tolist(),
        "tm_ens_exact": ensemble_mpemba_crossing_time(theta_a, theta_b),
        "gauges": curves,
        "alpha_scan": alpha_scan.tolist(),
        "tm_traj_scan": tm_scan,
    }
    (DATA_DIR / "exp1_invariance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  -> Saved exp1_invariance.json (alpha scan crossings: {sum(x is not None for x in tm_scan)}/{len(tm_scan)})")


def run_exp2_phase_diagram() -> None:
    print("[Exp 2] Running 2D Four-Regime Mpemba Phase Diagram...")
    theta_b = 0.42 * math.pi
    phi_b = math.pi
    phi_a = 0.0
    theta_a_ratios = np.linspace(0.45, 0.99, 22)
    alphas = np.linspace(0.0, 2.5, 20)

    # Precompute State B across all alphas once!
    b_cache = []
    for j, al in enumerate(alphas):
        rb = run_cpp(
            [
                "--mode", "qubit", "--theta0", str(theta_b), "--phi0", str(phi_b),
                "--alpha", str(float(al)), "--varphi", "0.0", "--homodyne", "0",
                "--eps", "0.12", "--tmax", "6.0", "--dt", "0.0015", "--stride", "20",
                "--ntraj", "20000", "--cdf", "0", "--seed", str(1000 + j),
            ]
        )
        b_cache.append(rb)

    regime_grid = []
    min_diff_grid = []
    tm_traj_grid = []

    for i, tr_ratio in enumerate(theta_a_ratios):
        theta_a = float(tr_ratio * math.pi)
        ens_has_qme = (theta_a + theta_b > math.pi + 1e-12)
        row_reg = []
        row_diff = []
        row_tm = []
        for j, al in enumerate(alphas):
            ra = run_cpp(
                [
                    "--mode", "qubit", "--theta0", str(theta_a), "--phi0", str(phi_a),
                    "--alpha", str(float(al)), "--varphi", "0.0", "--homodyne", "0",
                    "--eps", "0.12", "--tmax", "6.0", "--dt", "0.0015", "--stride", "20",
                    "--ntraj", "20000", "--cdf", "0", "--seed", str(2000 + i * 100 + j),
                ]
            )
            rb = b_cache[j]
            times = np.array(ra["times"])
            da = np.array(ra["d_traj_mean"])
            db = np.array(rb["d_traj_mean"])
            tm = find_first_crossing_time(times, da, db, min_margin=1.5e-3)
            traj_has_qme = (tm is not None)
            min_diff = float(np.min(da[1:] - db[1:]))  # < 0 indicates trajectory overtaking

            # Regime codes:
            # 1 = Normal (ens False, traj False)
            # 2 = Concordant QME (ens True, traj True)
            # 3 = Ensemble-Only / Trajectory-Inverted QME (ens True, traj False)
            # 4 = Gauge-Induced Trajectory-Only QME (ens False, traj True)
            if not ens_has_qme and not traj_has_qme:
                code = 1
            elif ens_has_qme and traj_has_qme:
                code = 2
            elif ens_has_qme and not traj_has_qme:
                code = 3
            else:
                code = 4
            row_reg.append(code)
            row_diff.append(min_diff)
            row_tm.append(tm)
        regime_grid.append(row_reg)
        min_diff_grid.append(row_diff)
        tm_traj_grid.append(row_tm)

    flat = [c for r in regime_grid for c in r]
    counts = {k: flat.count(k) for k in [1, 2, 3, 4]}
    out = {
        "theta_b_over_pi": 0.42,
        "ens_boundary_theta_a_over_pi": 0.58,
        "theta_a_over_pi": theta_a_ratios.tolist(),
        "alphas": alphas.tolist(),
        "regime_grid": regime_grid,
        "min_diff_grid": min_diff_grid,
        "tm_traj_grid": tm_traj_grid,
        "regime_counts": counts,
    }
    (DATA_DIR / "exp2_phase_diagram.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  -> Saved exp2_phase_diagram.json (Regime counts: {counts})")


def run_exp3_fpt_regimes() -> None:
    print("[Exp 3] Running First-Passage Time Inversion (Regime III) & Gauge Induction (Regime IV)...")
    eps = 0.10

    # Part A: MFPT vs |alpha| for |1> (theta=pi) vs |+> (theta=pi/2) showing smooth inversion
    alphas_fpt = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.2]
    mfpt_a_list, mfpt_b_list, err_a_list, err_b_list = [], [], [], []
    for k, al in enumerate(alphas_fpt):
        dt_use = 0.001 if al <= 1.5 else 0.0005
        ra = run_cpp(
            [
                "--mode", "qubit", "--theta0", str(math.pi), "--phi0", "0.0",
                "--alpha", str(al), "--varphi", "0.0", "--homodyne", "0",
                "--eps", str(eps), "--tmax", "28.0", "--dt", str(dt_use),
                "--ntraj", "40000", "--fpt_only", "1", "--cdf", "0", "--seed", str(5000 + 2 * k),
            ]
        )
        rb = run_cpp(
            [
                "--mode", "qubit", "--theta0", str(0.5 * math.pi), "--phi0", "0.0",
                "--alpha", str(al), "--varphi", "0.0", "--homodyne", "0",
                "--eps", str(eps), "--tmax", "28.0", "--dt", str(dt_use),
                "--ntraj", "40000", "--fpt_only", "1", "--cdf", "0", "--seed", str(5001 + 2 * k),
            ]
        )
        mfpt_a_list.append(ra["mfpt"])
        mfpt_b_list.append(rb["mfpt"])
        err_a_list.append(ra["mfpt_stderr"])
        err_b_list.append(rb["mfpt_stderr"])

    # Full CDFs for Regime II (alpha=0) vs Regime III (homodyne inf)
    cdf_jump_a = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(math.pi), "--phi0", "0.0",
            "--alpha", "0.0", "--homodyne", "0", "--eps", str(eps),
            "--tmax", "8.0", "--dt", "0.001", "--stride", "40", "--ntraj", "60000", "--cdf", "1", "--seed", "6001",
        ]
    )
    cdf_jump_b = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.5 * math.pi), "--phi0", "0.0",
            "--alpha", "0.0", "--homodyne", "0", "--eps", str(eps),
            "--tmax", "8.0", "--dt", "0.001", "--stride", "40", "--ntraj", "60000", "--cdf", "1", "--seed", "6002",
        ]
    )
    cdf_hom_a = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(math.pi), "--phi0", "0.0",
            "--varphi", "0.0", "--homodyne", "1", "--eps", str(eps),
            "--tmax", "8.0", "--dt", "0.0005", "--stride", "80", "--ntraj", "60000", "--cdf", "1", "--seed", "6003",
        ]
    )
    cdf_hom_b = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.5 * math.pi), "--phi0", "0.0",
            "--varphi", "0.0", "--homodyne", "1", "--eps", str(eps),
            "--tmax", "8.0", "--dt", "0.0005", "--stride", "80", "--ntraj", "60000", "--cdf", "1", "--seed", "6004",
        ]
    )

    # Uncensored (tmax=30, hit_fraction=1.0) homodyne MFPTs & stderrs for Table I
    hom_fpt_a = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(math.pi), "--phi0", "0.0",
            "--varphi", "0.0", "--homodyne", "1", "--eps", str(eps),
            "--tmax", "30.0", "--dt", "0.0005", "--ntraj", "60000", "--fpt_only", "1", "--cdf", "0", "--seed", "6101",
        ]
    )
    hom_fpt_b = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.5 * math.pi), "--phi0", "0.0",
            "--varphi", "0.0", "--homodyne", "1", "--eps", str(eps),
            "--tmax", "30.0", "--dt", "0.0005", "--ntraj", "60000", "--fpt_only", "1", "--cdf", "0", "--seed", "6102",
        ]
    )

    # Part B: Regime IV (Gauge-Induced Trajectory-Only QME) showcase:
    # theta_A = 0.50*pi (phi_A = 0) vs theta_B = 0.42*pi (phi_B = pi): theta_A + theta_B = 0.92*pi < pi (NO ensemble QME!)
    # Use eps_r4 = 0.25 for uncensored MFPTs so at alpha=0 NEITHER D_traj NOR MFPT crosses, while at alpha=0.75 BOTH cross!
    eps_r4 = 0.25
    reg4_alpha0_a = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.50 * math.pi), "--phi0", "0.0",
            "--alpha", "0.0", "--homodyne", "0", "--eps", str(eps_r4),
            "--tmax", "5.5", "--dt", "0.001", "--stride", "25", "--ntraj", "60000", "--cdf", "0", "--seed", "7001",
        ]
    )
    reg4_alpha0_b = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.42 * math.pi), "--phi0", str(math.pi),
            "--alpha", "0.0", "--homodyne", "0", "--eps", str(eps_r4),
            "--tmax", "5.5", "--dt", "0.001", "--stride", "25", "--ntraj", "60000", "--cdf", "0", "--seed", "7002",
        ]
    )
    reg4_alphag_a = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.50 * math.pi), "--phi0", "0.0",
            "--alpha", "0.75", "--varphi", "0.0", "--homodyne", "0", "--eps", str(eps_r4),
            "--tmax", "5.5", "--dt", "0.001", "--stride", "25", "--ntraj", "60000", "--cdf", "0", "--seed", "7003",
        ]
    )
    reg4_alphag_b = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.42 * math.pi), "--phi0", str(math.pi),
            "--alpha", "0.75", "--varphi", "0.0", "--homodyne", "0", "--eps", str(eps_r4),
            "--tmax", "5.5", "--dt", "0.001", "--stride", "25", "--ntraj", "60000", "--cdf", "0", "--seed", "7004",
        ]
    )
    reg4_fpt0_a = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.50 * math.pi), "--phi0", "0.0",
            "--alpha", "0.0", "--homodyne", "0", "--eps", str(eps_r4),
            "--tmax", "30.0", "--dt", "0.001", "--ntraj", "60000", "--fpt_only", "1", "--cdf", "0", "--seed", "7101",
        ]
    )
    reg4_fpt0_b = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.42 * math.pi), "--phi0", str(math.pi),
            "--alpha", "0.0", "--homodyne", "0", "--eps", str(eps_r4),
            "--tmax", "30.0", "--dt", "0.001", "--ntraj", "60000", "--fpt_only", "1", "--cdf", "0", "--seed", "7102",
        ]
    )
    reg4_fptg_a = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.50 * math.pi), "--phi0", "0.0",
            "--alpha", "0.75", "--varphi", "0.0", "--homodyne", "0", "--eps", str(eps_r4),
            "--tmax", "30.0", "--dt", "0.001", "--ntraj", "60000", "--fpt_only", "1", "--cdf", "0", "--seed", "7103",
        ]
    )
    reg4_fptg_b = run_cpp(
        [
            "--mode", "qubit", "--theta0", str(0.42 * math.pi), "--phi0", str(math.pi),
            "--alpha", "0.75", "--varphi", "0.0", "--homodyne", "0", "--eps", str(eps_r4),
            "--tmax", "30.0", "--dt", "0.001", "--ntraj", "60000", "--fpt_only", "1", "--cdf", "0", "--seed", "7104",
        ]
    )

    out = {
        "eps": eps,
        "alphas_fpt": alphas_fpt,
        "mfpt_a": mfpt_a_list,
        "mfpt_b": mfpt_b_list,
        "mfpt_err_a": err_a_list,
        "mfpt_err_b": err_b_list,
        "exact_jump_mfpt_a": photon_counting_mfpt(math.pi, eps),
        "exact_jump_mfpt_b": photon_counting_mfpt(0.5 * math.pi, eps),
        "exact_homodyne_mfpt_a": homodyne_mfpt(1.0, eps),
        "exact_homodyne_mfpt_b": homodyne_mfpt(0.5, eps),
        "homodyne_mc_mfpt_a": hom_fpt_a["mfpt"],
        "homodyne_mc_err_a": hom_fpt_a["mfpt_stderr"],
        "homodyne_mc_mfpt_b": hom_fpt_b["mfpt"],
        "homodyne_mc_err_b": hom_fpt_b["mfpt_stderr"],
        "cdf_grid": cdf_jump_a["cdf_grid"],
        "cdf_jump_a": cdf_jump_a["cdf_vals"],
        "cdf_jump_b": cdf_jump_b["cdf_vals"],
        "cdf_hom_a": cdf_hom_a["cdf_vals"],
        "cdf_hom_b": cdf_hom_b["cdf_vals"],
        "regime4_showcase": {
            "eps_r4": eps_r4,
            "times": reg4_alpha0_a["times"],
            "d_ens_a": reg4_alphag_a["d_ens_mc"],
            "d_ens_b": reg4_alphag_b["d_ens_mc"],
            "d_traj_alpha0_a": reg4_alpha0_a["d_traj_mean"],
            "d_traj_alpha0_b": reg4_alpha0_b["d_traj_mean"],
            "d_traj_alpha0p75_a": reg4_alphag_a["d_traj_mean"],
            "d_traj_alpha0p75_b": reg4_alphag_b["d_traj_mean"],
            "exact_mfpt_alpha0_a": photon_counting_mfpt(0.50 * math.pi, eps_r4),
            "exact_mfpt_alpha0_b": photon_counting_mfpt(0.42 * math.pi, eps_r4),
            "mfpt_alpha0_a": reg4_fpt0_a["mfpt"],
            "mfpt_err_alpha0_a": reg4_fpt0_a["mfpt_stderr"],
            "mfpt_alpha0_b": reg4_fpt0_b["mfpt"],
            "mfpt_err_alpha0_b": reg4_fpt0_b["mfpt_stderr"],
            "mfpt_alpha0p75_a": reg4_fptg_a["mfpt"],
            "mfpt_err_alpha0p75_a": reg4_fptg_a["mfpt_stderr"],
            "mfpt_alpha0p75_b": reg4_fptg_b["mfpt"],
            "mfpt_err_alpha0p75_b": reg4_fptg_b["mfpt_stderr"],
        },
    }
    (DATA_DIR / "exp3_fpt_regimes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"  -> Saved exp3_fpt_regimes.json (Regime IV eps=0.25 alpha=0.75 MFPTs: A={reg4_fptg_a['mfpt']:.4f} < B={reg4_fptg_b['mfpt']:.4f})"
    )


def run_exp4_manybody_xxz() -> None:
    print("[Exp 4] Running Many-Body XXZ Spin Chain Entanglement Asymmetry...")
    # Compare strongly symmetry-broken tilted ferromagnet State A (theta_A = 0.62*pi, sin(theta_A) = 0.930)
    # against weakly broken State B (theta_B = 0.28*pi, sin(theta_B) = 0.770) in the dissipative XXZ chain
    # (J = 1.6, dz = 0.35, gamma = 0.6), so Delta S_Q(0; A) > Delta S_Q(0; B) across all chain sizes.
    theta_a = 0.62 * math.pi
    theta_b = 0.28 * math.pi

    manybody_data = {"theta_a_over_pi": 0.62, "theta_b_over_pi": 0.28, "sizes": {}}
    for n_spins, n_traj in [(4, 3000), (6, 2500), (8, 1200)]:
        size_entry = {}
        for label, alpha, hom in [("jump_0", 0.0, 0), ("alpha_0p9", 0.9, 0), ("homodyne_inf", 0.0, 1)]:
            ra = run_cpp(
                [
                    "--mode", "manybody", "--nspins", str(n_spins),
                    "--J", "1.6", "--dz", "0.35", "--gamma", "0.6",
                    "--alpha", str(alpha), "--varphi", "0.0", "--homodyne", str(hom),
                    "--theta0", str(theta_a), "--tmax", "4.5", "--dt", "0.002",
                    "--stride", "25", "--ntraj", str(n_traj), "--seed", str(8000 + n_spins * 10 + hom),
                ]
            )
            rb = run_cpp(
                [
                    "--mode", "manybody", "--nspins", str(n_spins),
                    "--J", "1.6", "--dz", "0.35", "--gamma", "0.6",
                    "--alpha", str(alpha), "--varphi", "0.0", "--homodyne", str(hom),
                    "--theta0", str(theta_b), "--tmax", "4.5", "--dt", "0.002",
                    "--stride", "25", "--ntraj", str(n_traj), "--seed", str(8100 + n_spins * 10 + hom),
                ]
            )
            t_arr = np.array(ra["times"])
            tm_ens = find_first_crossing_time(t_arr, np.array(ra["asym_ens"]), np.array(rb["asym_ens"]), min_margin=2e-3)
            tm_traj = find_first_crossing_time(t_arr, np.array(ra["asym_traj"]), np.array(rb["asym_traj"]), min_margin=2e-3)
            size_entry[label] = {
                "times": ra["times"],
                "asym_ens_a": ra["asym_ens"],
                "asym_ens_b": rb["asym_ens"],
                "asym_traj_a": ra["asym_traj"],
                "asym_traj_b": rb["asym_traj"],
                "tm_ens": tm_ens,
                "tm_traj": tm_traj,
            }
            print(f"    N={n_spins} ({label}): tm_ens={tm_ens}, tm_traj={tm_traj}")
        manybody_data["sizes"][str(n_spins)] = size_entry

    (DATA_DIR / "exp4_manybody_xxz.json").write_text(json.dumps(manybody_data, indent=2), encoding="utf-8")
    print("  -> Saved exp4_manybody_xxz.json")


def run_exp5_efficiency_circuit_qed() -> None:
    print("[Exp 5] Running Finite Photodetection Efficiency Scan (Circuit QED)...")
    etas = np.linspace(0.0, 1.0, 21)
    tm_eta = []
    mfpt_a_eta, mfpt_b_eta = [], []
    sample_curves = {}

    for k, eta in enumerate(etas):
        ra = run_cpp(
            [
                "--mode", "qubit", "--theta0", str(math.pi), "--phi0", "0.0",
                "--varphi", "0.0", "--homodyne", "1", "--eta", str(float(eta)),
                "--eps", "0.10", "--tmax", "12.0", "--dt", "0.001", "--stride", "25",
                "--ntraj", "35000", "--cdf", "0", "--seed", str(9000 + 2 * k),
            ]
        )
        rb = run_cpp(
            [
                "--mode", "qubit", "--theta0", str(0.5 * math.pi), "--phi0", "0.0",
                "--varphi", "0.0", "--homodyne", "1", "--eta", str(float(eta)),
                "--eps", "0.10", "--tmax", "12.0", "--dt", "0.001", "--stride", "25",
                "--ntraj", "35000", "--cdf", "0", "--seed", str(9001 + 2 * k),
            ]
        )
        t_arr = np.array(ra["times"])
        tm = find_first_crossing_time(
            t_arr, np.array(ra["d_traj_mean"]), np.array(rb["d_traj_mean"]), min_margin=1.2e-3
        )
        tm_eta.append(tm)
        mfpt_a_eta.append(ra["mfpt"])
        mfpt_b_eta.append(rb["mfpt"])

        if round(float(eta), 2) in (0.0, 0.40, 0.65, 1.0):
            sample_curves[f"{eta:.2f}"] = {
                "times": ra["times"][:201],
                "d_traj_a": ra["d_traj_mean"][:201],
                "d_traj_b": rb["d_traj_mean"][:201],
            }

    out = {
        "etas": etas.tolist(),
        "tm_traj_eta": tm_eta,
        "mfpt_a_eta": mfpt_a_eta,
        "mfpt_b_eta": mfpt_b_eta,
        "sample_curves": sample_curves,
    }
    (DATA_DIR / "exp5_efficiency_circuit_qed.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  -> Saved exp5_efficiency_circuit_qed.json (crossings across eta: {tm_eta})")


if __name__ == "__main__":
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    run_exp1_invariance()
    run_exp2_phase_diagram()
    run_exp3_fpt_regimes()
    run_exp4_manybody_xxz()
    run_exp5_efficiency_circuit_qed()
    print(f"All 5 experiments completed in {time.time() - t0:.1f}s!")
