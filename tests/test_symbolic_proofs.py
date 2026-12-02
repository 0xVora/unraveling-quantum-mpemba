"""Unit tests verifying all exact symbolic proofs and closed-form analytical benchmarks."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.symbolic.gauge_invariance_and_fpt import (
    ensemble_mpemba_crossing_time,
    ensemble_trace_distance,
    homodyne_mfpt,
    photon_counting_mfpt,
    verify_homodyne_sde_and_kolmogorov_ode,
    verify_lindblad_gauge_invariance,
    verify_qubit_ensemble_and_photon_counting_formulas,
)


def test_theorem1_lindblad_gauge_invariance():
    res = verify_lindblad_gauge_invariance()
    assert res["h_tilde_hermitian"] is True
    assert res["gksl_gauge_invariant_all_eta"] is True
    assert res["dark_state_heff_absorbing"] is True
    assert res["dark_state_jump_absorbing"] is True


def test_theorem2_ensemble_and_photon_counting():
    res = verify_qubit_ensemble_and_photon_counting_formulas()
    assert res["spontaneous_decay_ode_verified"] is True
    assert res["ensemble_trace_distance_verified"] is True
    assert res["mpemba_crossing_formula_verified"] is True
    assert res["photon_counting_mfpt_verified"] is True
    assert res["driven_qubit_slow_x_mode_verified"] is True

    # Check exact crossing time for |1> (theta=pi) vs |+> (theta=pi/2)
    tm = ensemble_mpemba_crossing_time(math.pi, math.pi / 2.0, gamma=1.0)
    assert tm is not None
    assert math.isclose(tm, math.log(3.0), rel_tol=1e-14)
    da = ensemble_trace_distance(tm, math.pi)
    db = ensemble_trace_distance(tm, math.pi / 2.0)
    assert math.isclose(da, db, rel_tol=1e-14)

    # Check absence of ensemble Mpemba crossing when theta_A + theta_B <= pi
    assert ensemble_mpemba_crossing_time(0.45 * math.pi, 0.35 * math.pi) is None


def test_theorem2_homodyne_inversion_and_kolmogorov():
    res = verify_homodyne_sde_and_kolmogorov_ode()
    assert res["meridian_invariant_at_varphi0"] is True
    assert res["p1_sde_verified"] is True
    assert res["integrating_factor_verified"] is True
    assert res["excess_time_eps_independence_diff"] < 1e-12
    assert res["universal_homodyne_excess_time_1_over_plus"] > 0.0

    # Verify Mpemba inversion between alpha = 0 (photon counting) and alpha -> inf (homodyne)
    eps = 0.10
    tau_a_jump = photon_counting_mfpt(math.pi, eps)
    tau_b_jump = photon_counting_mfpt(math.pi / 2.0, eps)
    assert tau_a_jump < tau_b_jump  # Photon counting exhibits First-Passage QME

    tau_a_hom = homodyne_mfpt(1.0, eps)
    tau_b_hom = homodyne_mfpt(0.5, eps)
    assert tau_a_hom > tau_b_hom  # Homodyne strictly inverts First-Passage QME!
