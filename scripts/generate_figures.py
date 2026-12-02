"""
Generate all 5 publication-grade vector PDF figures (plus PNG inspection previews)
for the Physical Review manuscript.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "paper" / "figures"
PREVIEW_DIR = ROOT / "data" / "previews"

# Physical Review / STIX publication typography
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_GOLD = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(PREVIEW_DIR / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  Generated {name}.pdf")


def make_fig1() -> None:
    d = json.loads((DATA_DIR / "exp1_invariance.json").read_text(encoding="utf-8"))
    times = np.array(d["times"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw={"width_ratios": [1.08, 1.0, 1.08]})

    # (a) Schematic diagram of passive unraveling gauge
    ax0 = axes[0]
    ax0.set_xlim(0, 10.6)
    ax0.set_ylim(0, 7.4)
    ax0.axis("off")
    ax0.text(-0.2, 7.05, "(a)", fontweight="bold", fontsize=10)

    # Open quantum system box
    sys_box = FancyBboxPatch(
        (0.25, 3.85), 3.85, 2.35, boxstyle="round,pad=0.18", fc="#EEF5FB", ec=C_BLUE, lw=1.2
    )
    ax0.add_patch(sys_box)
    ax0.text(2.17, 5.45, "Open System", ha="center", va="center", fontweight="bold", fontsize=8.0, color=C_DARK)
    ax0.text(2.17, 4.50, r"$H,\; L=\sqrt{\gamma}\sigma_-$", ha="center", va="center", fontsize=8.0)

    # Beam splitter (tilted line)
    ax0.plot([5.55, 6.55], [4.45, 5.55], color=C_DARK, lw=2.0)
    ax0.text(6.05, 5.92, "BS", ha="center", fontsize=7.6, fontweight="bold")

    # Bath emission arrow
    ax0.annotate(
        "", xy=(5.95, 5.0), xytext=(4.3, 5.0),
        arrowprops=dict(arrowstyle="->", lw=1.3, color=C_VERM),
    )
    ax0.text(5.1, 5.38, "bath", ha="center", fontsize=7.2, color=C_VERM)

    # Local oscillator arrow from bottom
    ax0.annotate(
        "", xy=(6.05, 4.85), xytext=(6.05, 2.85),
        arrowprops=dict(arrowstyle="->", lw=1.3, color=C_TEAL),
    )
    lo_box = FancyBboxPatch(
        (4.15, 1.55), 3.8, 1.15, boxstyle="round,pad=0.14", fc="#EDF8F4", ec=C_TEAL, lw=1.0
    )
    ax0.add_patch(lo_box)
    ax0.text(6.05, 2.12, r"LO $\alpha = |\alpha|e^{i\varphi}$", ha="center", va="center", fontsize=7.7, color=C_DARK)

    # Detector at right
    ax0.annotate(
        "", xy=(7.65, 5.0), xytext=(6.2, 5.0),
        arrowprops=dict(arrowstyle="->", lw=1.3, color=C_DARK),
    )
    det_box = FancyBboxPatch(
        (7.75, 4.25), 2.55, 1.5, boxstyle="round,pad=0.14", fc="#FFF6EA", ec=C_GOLD, lw=1.1
    )
    ax0.add_patch(det_box)
    ax0.text(9.02, 5.25, "Detector", ha="center", va="center", fontsize=7.8, fontweight="bold")
    ax0.text(9.02, 4.62, r"eff. $\eta$", ha="center", va="center", fontsize=7.6)

    # Bottom contrast summary banner
    sum_box = FancyBboxPatch(
        (0.2, 0.15), 10.15, 1.02, boxstyle="round,pad=0.12", fc="#F7F7F7", ec="#BBBBBB", lw=0.8
    )
    ax0.add_patch(sum_box)
    ax0.text(
        5.27, 0.66,
        r"$\rho(t)$: $\alpha$-invariant  vs.  $\psi_c(t)$: $\alpha$-tunable",
        ha="center", va="center", fontsize=7.4,
    )

    # (b) Unconditional ensemble gauge invariance
    ax1 = axes[1]
    ax1.plot(times, d["d_ens_exact_a"], color=C_VERM, lw=1.7, label=r"$|1\rangle$ exact $\rho(t)$")
    ax1.plot(times, d["d_ens_exact_b"], color=C_BLUE, lw=1.7, label=r"$|+\rangle$ exact $\rho(t)$")

    markers = [
        ("alpha_0", "o", 12, r"MC $\alpha=0$"),
        ("alpha_1p25", "s", 16, r"MC $|\alpha|=1.25\sqrt{\gamma}$"),
        ("homodyne_inf", "^", 20, r"MC $|\alpha|\to\infty$"),
    ]
    for key, mk, step, lbl in markers:
        ax1.plot(
            times[::step], np.array(d["gauges"][key]["d_ens_a"])[::step],
            linestyle="none", marker=mk, ms=3.5, mfc="none", mec=C_VERM, mew=0.9,
        )
        ax1.plot(
            times[::step], np.array(d["gauges"][key]["d_ens_b"])[::step],
            linestyle="none", marker=mk, ms=3.5, mfc="none", mec=C_BLUE, mew=0.9,
        )
        ax1.plot([], [], linestyle="none", marker=mk, ms=3.5, mfc="none", mec=C_DARK, mew=0.9, label=lbl)
    tm_ens = d["tm_ens_exact"]
    ax1.axvline(tm_ens, color="#666666", ls=":", lw=1.0)
    ax1.annotate(
        r"$\gamma t_M^{\mathrm{ens}}=\ln 3$",
        xy=(tm_ens, 0.333), xytext=(tm_ens + 0.50, 0.48),
        fontsize=7.4, arrowprops=dict(arrowstyle="->", lw=0.7, color="#555555"),
    )
    ax1.set_xlim(0, 4.2)
    ax1.set_ylim(0, 1.03)
    ax1.set_xlabel(r"Dimensionless time $\gamma t$")
    ax1.set_ylabel(r"Ensemble distance $D_{\mathrm{ens}}(t)$")
    ax1.text(-0.22, 1.02, "(b)", transform=ax1.transAxes, fontweight="bold", fontsize=10)
    ax1.legend(loc="upper right", frameon=False, fontsize=6.7, handlelength=1.4, labelspacing=0.22)

    # (c) Conditional trajectory splitting + inset of t_M^{traj}(|alpha|)
    ax2 = axes[2]
    g0 = d["gauges"]["alpha_0"]
    gh = d["gauges"]["homodyne_inf"]

    ax2.plot(times, g0["d_traj_a"], color=C_VERM, ls="-", lw=1.5, label=r"$|1\rangle,\;\alpha=0$")
    ax2.plot(times, g0["d_traj_b"], color=C_BLUE, ls="-", lw=1.5, label=r"$|+\rangle,\;\alpha=0$")
    ax2.plot(times, gh["d_traj_a"], color=C_VERM, ls="--", lw=1.5, label=r"$|1\rangle,\;|\alpha|\to\infty$")
    ax2.plot(times, gh["d_traj_b"], color=C_BLUE, ls="--", lw=1.5, label=r"$|+\rangle,\;|\alpha|\to\infty$")

    ax2.set_xlim(0, 4.2)
    ax2.set_ylim(0, 1.03)
    ax2.set_xlabel(r"Dimensionless time $\gamma t$")
    ax2.set_ylabel(r"Trajectory distance $\overline{D}_{\mathrm{traj}}(t;\alpha)$")
    ax2.text(-0.22, 1.02, "(c)", transform=ax2.transAxes, fontweight="bold", fontsize=10)
    ax2.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.4, labelspacing=0.18)

    # Inset placed cleanly below legend with opaque white background to avoid curve collisions
    ins = ax2.inset_axes([0.50, 0.30, 0.46, 0.31], facecolor="white")
    ins.set_zorder(5)
    al_s = np.array(d["alpha_scan"])
    tm_s = d["tm_traj_scan"]
    valid_x = [al_s[i] for i, v in enumerate(tm_s) if v is not None]
    valid_y = [v for v in tm_s if v is not None]
    ins.plot(valid_x, valid_y, "-o", color=C_TEAL, ms=2.2, lw=1.0)
    if len(valid_x) < len(al_s):
        alpha_c_est = 0.5 * (valid_x[-1] + al_s[len(valid_x)])
        ins.axvline(alpha_c_est, color=C_VERM, ls=":", lw=1.0)
        ins.text(0.012, max(valid_y) - 0.42, rf"$|\alpha_c|\approx{alpha_c_est:.2f}$", fontsize=6.0, color=C_VERM)
    ins.set_xlim(0, 0.21)
    ins.set_xlabel(r"$|\alpha|/\sqrt{\gamma}$", fontsize=6.2, labelpad=1.0, bbox=dict(fc="white", ec="none", pad=0.5))
    ins.set_ylabel(r"$\gamma t_M^{\mathrm{traj}}$", fontsize=6.2, labelpad=1.0, bbox=dict(fc="white", ec="none", pad=0.5))
    ins.tick_params(labelsize=5.6, pad=1.5)

    fig.tight_layout(w_pad=1.15)
    save_fig(fig, "fig1_schematic_and_invariance")


def make_fig2() -> None:
    d = json.loads((DATA_DIR / "exp2_phase_diagram.json").read_text(encoding="utf-8"))
    thetas = np.array(d["theta_a_over_pi"])
    alphas = np.array(d["alphas"])
    reg = np.array(d["regime_grid"]).T  # shape (n_alphas, n_thetas)
    mdiff = -np.array(d["min_diff_grid"]).T  # > 0 means State A overtakes State B along trajectories

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.85))

    # (a) Discrete 4-regime map
    ax0 = axes[0]
    cmap4 = ListedColormap(["#DCE4EC", C_TEAL, C_VERM, C_PURP])
    norm4 = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap4.N)
    im0 = ax0.pcolormesh(thetas, alphas, reg, cmap=cmap4, norm=norm4, shading="nearest")
    ax0.axvline(d["ens_boundary_theta_a_over_pi"], color=C_DARK, ls="--", lw=1.5)

    # Annotate regimes cleanly inside each colored domain
    ax0.text(0.515, 1.95, "I: Normal", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_DARK)
    ax0.text(
        0.502, 0.36, "IV: Gauge-\nInduced",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color="white",
    )
    ax0.text(0.76, 0.14, "II: Concordant QME", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white")
    ax0.text(0.80, 1.55, "III: Ensemble-Only\n(Trajectory Inverted)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")

    ax0.set_xlabel(r"Initial tilt angle $\theta_A / \pi$  ($\theta_B = 0.42\pi$)")
    ax0.set_ylabel(r"Local oscillator amplitude $|\alpha|/\sqrt{\gamma}$")
    ax0.text(-0.18, 1.03, "(a)", transform=ax0.transAxes, fontweight="bold", fontsize=10)
    ax0.set_title(r"Exact ensemble line $\theta_A^* = \pi - \theta_B$", fontsize=8.5)

    # (b) Continuous trajectory overtaking depth
    ax1 = axes[1]
    vmax = max(0.06, float(np.max(np.abs(mdiff))))
    im1 = ax1.contourf(thetas, alphas, mdiff, levels=20, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax1.contour(thetas, alphas, mdiff, levels=[0.0], colors=[C_DARK], linewidths=1.4)
    ax1.axvline(d["ens_boundary_theta_a_over_pi"], color=C_DARK, ls="--", lw=1.2)
    cbar = fig.colorbar(im1, ax=ax1, pad=0.03)
    cbar.set_label(r"Overtaking depth $\max_{t>0}(\overline{D}_B - \overline{D}_A)$", fontsize=8.0)
    ax1.set_xlabel(r"Initial tilt angle $\theta_A / \pi$")
    ax1.set_ylabel(r"Local oscillator amplitude $|\alpha|/\sqrt{\gamma}$")
    ax1.text(-0.18, 1.03, "(b)", transform=ax1.transAxes, fontweight="bold", fontsize=10)
    ax1.set_title("Trajectory overtaking boundary (solid)", fontsize=8.5)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig2_four_regime_phase_diagram")


def make_fig3() -> None:
    d = json.loads((DATA_DIR / "exp3_fpt_regimes.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45))

    # (a) First-passage CDFs at alpha=0 vs homodyne
    ax0 = axes[0]
    t_cdf = np.array(d["cdf_grid"])
    ax0.plot(t_cdf, d["cdf_jump_a"], color=C_VERM, ls="-", lw=1.5, label=r"$|1\rangle,\;\alpha=0$")
    ax0.plot(t_cdf, d["cdf_jump_b"], color=C_BLUE, ls="-", lw=1.5, label=r"$|+\rangle,\;\alpha=0$")
    ax0.plot(t_cdf, d["cdf_hom_a"], color=C_VERM, ls="--", lw=1.5, label=r"$|1\rangle,\;|\alpha|\to\infty$")
    ax0.plot(t_cdf, d["cdf_hom_b"], color=C_BLUE, ls="--", lw=1.5, label=r"$|+\rangle,\;|\alpha|\to\infty$")
    ax0.set_xlim(0, 7.5)
    ax0.set_ylim(0, 1.02)
    ax0.set_xlabel(r"Stopping time $\gamma \tau_\varepsilon$")
    ax0.set_ylabel(r"Cumulative prob. $\mathbb{P}(\tau_\varepsilon \leq t)$")
    ax0.text(-0.22, 1.03, "(a)", transform=ax0.transAxes, fontweight="bold", fontsize=10)
    ax0.legend(loc="lower right", frameon=False, fontsize=7.0)

    # (b) MFPT inversion vs |alpha|
    ax1 = axes[1]
    als = np.array(d["alphas_fpt"])
    ma = np.array(d["mfpt_a"])
    mb = np.array(d["mfpt_b"])
    ax1.errorbar(als, ma, yerr=d["mfpt_err_a"], fmt="-o", color=C_VERM, ms=3.5, lw=1.4, label=r"$|1\rangle$ (far)")
    ax1.errorbar(als, mb, yerr=d["mfpt_err_b"], fmt="-s", color=C_BLUE, ms=3.5, lw=1.4, label=r"$|+\rangle$ (close)")
    ax1.axhline(d["exact_homodyne_mfpt_a"], color=C_VERM, ls=":", lw=1.1)
    ax1.axhline(d["exact_homodyne_mfpt_b"], color=C_BLUE, ls=":", lw=1.1)
    ax1.plot(0.0, d["exact_jump_mfpt_a"], "*", color=C_DARK, ms=6.5, zorder=5)
    ax1.plot(0.0, d["exact_jump_mfpt_b"], "*", color=C_DARK, ms=6.5, zorder=5, label="Exact $(\\alpha=0)$")

    ax1.set_xlim(-0.08, 3.3)
    ax1.set_xlabel(r"LO amplitude $|\alpha|/\sqrt{\gamma}$")
    ax1.set_ylabel(r"Mean hitting time $\gamma\langle\tau_\varepsilon\rangle$")
    ax1.text(-0.22, 1.03, "(b)", transform=ax1.transAxes, fontweight="bold", fontsize=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.1)

    # (c) Regime IV showcase: rescaled overtaking e^{\gamma t / 2}[D_B(t) - D_A(t)]
    ax2 = axes[2]
    r4 = d["regime4_showcase"]
    t4 = np.array(r4["times"])
    escale = np.exp(0.5 * t4)
    diff_ens = escale * (np.array(r4["d_ens_b"]) - np.array(r4["d_ens_a"]))
    diff_a0 = escale * (np.array(r4["d_traj_alpha0_b"]) - np.array(r4["d_traj_alpha0_a"]))
    diff_ag = escale * (np.array(r4["d_traj_alpha0p75_b"]) - np.array(r4["d_traj_alpha0p75_a"]))

    ax2.axhspan(0.0, 0.025, color="#F4ECF7", alpha=0.85)
    ax2.axhline(0.0, color=C_DARK, lw=0.8)
    ax2.plot(t4, diff_ens, color=C_DARK, ls=":", lw=1.4, label=r"Ensemble ($\forall\,\alpha$)")
    ax2.plot(t4, diff_a0, color=C_BLUE, ls="--", lw=1.3, label=r"Traj. $\alpha=0$")
    ax2.plot(t4, diff_ag, color=C_PURP, ls="-", lw=1.7, label=r"Traj. $|\alpha|=0.75\sqrt{\gamma}$")
    ax2.set_xlim(0, 4.5)
    ax2.set_ylim(-0.095, 0.022)
    ax2.set_xlabel(r"Dimensionless time $\gamma t$")
    ax2.set_ylabel(r"$e^{\gamma t/2}[D_B(t) - D_A(t)]$")
    ax2.text(-0.24, 1.03, "(c)", transform=ax2.transAxes, fontweight="bold", fontsize=10)
    ax2.text(2.15, 0.011, "Regime IV QME", fontsize=6.9, fontweight="bold", color=C_PURP)
    ax2.legend(loc="lower right", frameon=False, fontsize=6.9)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig3_fpt_inversion_and_induction")


def make_fig4() -> None:
    d = json.loads((DATA_DIR / "exp4_manybody_xxz.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75))

    # (a) Unconditional ensemble entanglement asymmetry per site across N = 4, 6, 8
    ax0 = axes[0]
    size_styles = [("4", ":", 1.2), ("6", "--", 1.4), ("8", "-", 1.7)]
    for n_str, ls, lw in size_styles:
        ell = int(n_str) // 2
        entry = d["sizes"][n_str]["jump_0"]
        t_arr = np.array(entry["times"])
        ax0.plot(t_arr, np.array(entry["asym_ens_a"]) / ell, color=C_VERM, ls=ls, lw=lw, label=rf"$N={n_str}$, $\theta_A=0.62\pi$")
        ax0.plot(t_arr, np.array(entry["asym_ens_b"]) / ell, color=C_BLUE, ls=ls, lw=lw, label=rf"$N={n_str}$, $\theta_B=0.28\pi$" if n_str == "8" else None)

    ax0.set_xlim(0, 4.2)
    ax0.set_xlabel(r"Time $t$ ($\gamma=0.6,\; J=1.6$)")
    ax0.set_ylabel(r"Ensemble asymmetry $\Delta S_Q(\rho_A) / \ell$")
    ax0.text(-0.18, 1.03, "(a)", transform=ax0.transAxes, fontweight="bold", fontsize=10)
    ax0.legend(loc="upper right", frameon=False, fontsize=7.2)

    # (b) Conditional trajectory entanglement asymmetry for N = 8 (or N = 6 & 8): alpha=0 vs homodyne
    ax1 = axes[1]
    n_show = "8"
    ell = int(n_show) // 2
    e_jmp = d["sizes"][n_show]["jump_0"]
    e_hom = d["sizes"][n_show]["homodyne_inf"]
    t_arr = np.array(e_jmp["times"])

    ax1.plot(t_arr, np.array(e_jmp["asym_traj_a"]) / ell, color=C_VERM, ls="-", lw=1.6, label=r"$\theta_A=0.62\pi,\;\alpha=0$")
    ax1.plot(t_arr, np.array(e_jmp["asym_traj_b"]) / ell, color=C_BLUE, ls="-", lw=1.6, label=r"$\theta_B=0.28\pi,\;\alpha=0$")
    ax1.plot(t_arr, np.array(e_hom["asym_traj_a"]) / ell, color=C_VERM, ls="--", lw=1.6, label=r"$\theta_A=0.62\pi,\;|\alpha|\to\infty$")
    ax1.plot(t_arr, np.array(e_hom["asym_traj_b"]) / ell, color=C_BLUE, ls="--", lw=1.6, label=r"$\theta_B=0.28\pi,\;|\alpha|\to\infty$")

    ax1.set_xlim(0, 4.2)
    ax1.set_xlabel(r"Time $t$ ($N=8$ interacting XXZ spins)")
    ax1.set_ylabel(r"Trajectory asymmetry $\overline{\Delta S_Q}(t;\alpha) / \ell$")
    ax1.text(-0.18, 1.03, "(b)", transform=ax1.transAxes, fontweight="bold", fontsize=10)
    ax1.legend(loc="upper right", frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig4_manybody_entanglement_asymmetry")


def make_fig5() -> None:
    d = json.loads((DATA_DIR / "exp5_efficiency_circuit_qed.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))

    # (a) Sample curves across detection efficiency eta
    ax0 = axes[0]
    eta_styles = [("0.00", "-", C_TEAL, r"$\eta=0$ (unmonitored)"), ("0.40", "--", C_GOLD, r"$\eta=0.40$"), ("0.65", "-.", C_PURP, r"$\eta=0.65$ (cQED)")]
    for key, ls, col, lbl in eta_styles:
        if key in d["sample_curves"]:
            sc = d["sample_curves"][key]
            t_arr = np.array(sc["times"])
            diff = np.array(sc["d_traj_b"]) - np.array(sc["d_traj_a"])  # > 0 means Mpemba overtaking!
            ax0.plot(t_arr, diff, ls=ls, color=col, lw=1.6, label=lbl)
    if "1.00" in d["sample_curves"]:
        sc = d["sample_curves"]["1.00"]
        t_arr = np.array(sc["times"])
        diff = np.array(sc["d_traj_b"]) - np.array(sc["d_traj_a"])
        ax0.plot(t_arr, diff, ls=":", color=C_VERM, lw=1.7, label=r"$\eta=1.0$ (ideal homodyne)")
    ax0.axhline(0.0, color=C_DARK, lw=0.8, ls="-")
    ax0.set_xlim(0, 5.0)
    ax0.set_xlabel(r"Dimensionless time $\gamma t$")
    ax0.set_ylabel(r"Mpemba difference $\overline{D}_{|+\rangle} - \overline{D}_{|1\rangle}$")
    ax0.text(-0.18, 1.03, "(a)", transform=ax0.transAxes, fontweight="bold", fontsize=10)
    ax0.legend(loc="lower right", frameon=False, fontsize=7.2)

    # (b) Critical detection efficiency eta_c & cQED JPA/TWPA window
    ax1 = axes[1]
    etas = np.array(d["etas"])
    tms = d["tm_traj_eta"]
    vx = [etas[i] for i, v in enumerate(tms) if v is not None]
    vy = [v for v in tms if v is not None]

    ax1.axvspan(0.50, 0.80, color="#E8F4FA", alpha=0.85, label="Superconducting cQED\nJPA/TWPA window")
    ax1.plot(vx, vy, "-o", color=C_BLUE, ms=3.8, lw=1.5, label=r"Crossing time $\gamma t_M(\eta)$")
    if len(vx) < len(etas):
        eta_c = 0.5 * (vx[-1] + etas[len(vx)])
        ax1.axvline(eta_c, color=C_VERM, ls="--", lw=1.4, label=rf"Critical $\eta_c \approx {eta_c:.2f}$")

    ax1.set_xlim(0.0, 1.0)
    ax1.set_xlabel(r"Quantum detection efficiency $\eta$")
    ax1.set_ylabel(r"Trajectory Mpemba time $\gamma t_M(\eta)$")
    ax1.text(-0.18, 1.03, "(b)", transform=ax1.transAxes, fontweight="bold", fontsize=10)
    ax1.legend(loc="center right", frameon=False, fontsize=7.0)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig5_experimental_circuit_qed")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 figures generated successfully.")
