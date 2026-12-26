"""
Normalized cylindrical harmonics with a Kaula-like prior — demo at α = 100
==========================================================================

Question
--------
At the interior extension α = 100 the raw Bessel–Fourier basis is hopeless as a
least-squares design: cond(Φ) ~ 1e19–1e23, the truncated SVD keeps 16–36 of
the columns, and what it throws away is exactly the radial structure of the
anomaly field (pt1: 20–40 % of ΔF unrepresented).  Lowering α to ~4 cures the
conditioning, but α is a physical statement — the fictitious Dirichlet disk
must sit far outside the patch so the basis does not impose a boundary — so
here α stays at 100 and the BASIS is fixed instead:

  1. NORMALIZE every mode to unit RMS over its own αR disk (the CH analogue of
     4π-normalized Stokes coefficients):
        Ũ_mn = U_mn / N_mn,   N_mn = |J_{m+1}(j_mn)| · (1 if m = 0 else 1/√2).
  2. Keep EVERY mode up to a wavenumber k_max (n_max grows ∝ α), so the basis
     is a fixed spectral band whatever α is — at α = 100, ~12 000 columns.
  3. Replace the SVD cutoff with a PRIOR on the normalized coefficients, a
     Kaula law for the plane:
        P_mn = (1/α)² · K² · e^{−2 k d0} · (kR)^{−γ} · w_m(k r_s),
        w_m(x) = J_m(x)² − J_{m−1}(x) J_{m+1}(x)   (m ≥ 1),  J_0² + J_1² (m = 0).
     e^{−2kd0}(kR)^{−γ} is the upward-continued spectrum of sources below depth
     d0; w_m is the share of order m for sources within a horizontal radius r_s
     of the axis (disk average of J_m(kδ)²; Σ_m ε_m w_m = 1).  So the power
     falls with k like SH power falls with degree, and with m once m > k r_s —
     the "power goes down with m" law.  The 1/α² makes the implied FIELD
     covariance α-independent in the continuum limit (mode density ∝ α,
     |Ũ|² on the patch ∝ α), which is what lets α grow without changing the
     answer.
  4. Hyperparameters (K, d0, γ, r_s, nugget) by MARGINAL LIKELIHOOD on the
     field samples — no truth, no tuning by hand.  The solve is in dual form,
        c = P Φ̃ᵀ (Φ̃ P Φ̃ᵀ + Σ_n)⁻¹ y,
     a (4N × 4N) Cholesky however many columns there are.

Unresolved directions now revert to the prior (bounded σ) instead of being cut
(TSVD) or amplified by 1/s_k (loose cutoff).  The map y → c is still LINEAR, so
everything downstream in the GLOBAL scripts (A_ch = L·A_field_contrast,
y_ch = A_ch β) carries over unchanged.

What is printed / plotted
-------------------------
TABLE 1  held-out field error on pt1's patch (Eros +z pole, R = 0.12 LU), for
         raw TSVD (8,8)/1e-4 and (12,12)/1e-6 against the normalized basis with
         a flat prior and with the Kaula prior; anomaly field ΔF and total field.
TABLE 2  α-convergence 25 → 200 at the α = 100 hyperparameters.
TABLE 3  how much of the field's information on β (CH only, white sample noise)
         the coefficients keep at a given singular-value cutoff: raw TSVD vs the
         normalized, prior-weighted basis at the same cutoff.
fig 1    posterior-mean spectra for α = 25..200 overlaid: Hankel power density
         vs kR and order spectrum E_m vs m (they collapse: α-independent).
fig 2    (a) the fitted prior law σ_mn vs kR by order; (b) per-mode resolution
         1 − σ²_post/σ²_prior at α = 100 (its sum is the number of parameters
         the patch actually determines).
fig 3    held-out error per block, per method.
fig 4    the normalized coefficients as SH-style spectra, one row per field:
         (a) |c̃_mn| map on (kR, m); (b) vs kR and (c) vs m — every coefficient,
         RMS of the posterior mean, of the prior σ (the fitted law) and of the
         formal posterior σ, with the current pipeline's least-squares
         coefficients (raw (12,12), TSVD 1e-6, rescaled c̃ = N_mn c_raw) on top.

Run:  /opt/homebrew/bin/python3.11 ch_normalized_basis_demo.py   (~3 min; figures
      to Images/ch_norm_*.pdf)

Caveats measured here: the nugget sits at its numerical floor (noiseless model
fields); d0 is driven to its lower bound (the band's top is set by terrain
0.005 LU under the base, not by the anomaly depth), so the law is effectively
a power law (kR)^(−γ) × w_m inside the band; and the top modes of the band
pick up out-of-band content (their resolution rises at kR → KR_MAX).
"""

from __future__ import annotations

import os
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import jn_zeros, jv, jvp

import cylinder_mass_estimation_GLOBAL as G
from ch_normalized import (  # basis, prior and dual solve: shared with the density scripts
    ALPHA,  # 100, the physical choice; never lowered here
    KR_MAX,  # spectral band kept: k ≤ KR_MAX / R  (n_max ∝ α)
    M_MAX,  # azimuthal orders 0..M_MAX-1
    NUGGET_MIN,
    THETA_LO, THETA_HI, THETA0, FREE_KAULA, FREE_FLAT,
    mode_table, normalization, basis_block, build_blocks, order_share,
    kaula_prior, flat_prior, row_scale, DualFit, fit_hyper,
)

FS = G.FONT_SCALE
SEP = "=" * 72

# ── configuration ───────────────────────────────────────────────────────────
ALPHAS = (25.0, 50.0, 100.0, 200.0)  # the convergence check
N_FIT, N_TEST, N_HYPER = 600, 600, 300  # field points: fit, held-out, ML subset
CYL_RADIUS, CYL_HEIGHT, CYL_GAP = 0.12, 0.40, 0.005  # pt1's patch
# The samples are noiseless model fields, so the nugget is a numerical floor,
# not a noise level: left free, the marginal likelihood drove it to the floor in
# every test, so it is held there (relative variance; σ_rel = 1e-5) and raised
# tenfold only if a Cholesky fails (NUGGET_MIN, in ch_normalized.py).
SIGMA_REL_INFO = 1e-3  # white sample noise for TABLE 3, × block RMS of the total
PREFIX = "ch_norm_"
BLOCKS = ("U", "ax", "ay", "az")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — GEOMETRY AND DATA (pt1's patch)
# ═══════════════════════════════════════════════════════════════════════════


def setup():
    V, F, tm, Rb = G.load_eros()
    bulk = G.Bulk(V, F)
    names, P, beta = G.mascon_arrays()
    beta_bulk = G.bulk_fraction(beta)
    zmax = V[:, 2].max()
    cyl = G.Cylinder(
        center=np.array([0.0, 0.0, zmax + CYL_GAP]),
        radius=CYL_RADIUS,
        height=CYL_HEIGHT,
        alpha=ALPHA,
    )

    def pts(n, seed):
        o = G.cylinder_points(cyl, n=n, seed=seed)
        return o[~G.inside_body(tm, V, F, o)]

    obs = dict(fit=pts(N_FIT, 3), test=pts(N_TEST, 11), hyper=pts(N_HYPER, 21))
    fields = {}
    for key, o in obs.items():
        tot = G.field_samples_total(beta, P, bulk, o)
        fields[key] = dict(dF=tot - beta_bulk * bulk.field(o), total=tot)
    return dict(
        V=V, F=F, tm=tm, bulk=bulk, names=names, P=P, beta=beta, cyl=cyl,
        obs=obs, fields=fields,
    )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — THE NORMALIZED BASIS
# ═══════════════════════════════════════════════════════════════════════════


# The basis itself (mode_table, normalization, basis_block, build_blocks)
# lives in ch_normalized.py; this checks it against G.cyl_basis.


def check_against_global(cyl, obs, m_max=3, n_max=4):
    """Normalized columns × N_mn must reproduce G.cyl_basis to round-off."""
    Phi = G.cyl_basis(cyl, obs, m_max, n_max)
    err = 0.0
    for m in range(m_max):
        j = jn_zeros(m, n_max)
        B, _ = basis_block(m, j, cyl.alpha, cyl, obs)
        N = normalization(m, j)
        ref = Phi[:, 2 * n_max * m : 2 * n_max * (m + 1)]
        err = max(err, np.abs(B[:, :n_max] * N - ref[:, 0::2]).max() / np.abs(ref).max())
        if m:
            err = max(err, np.abs(B[:, n_max:] * N - ref[:, 1::2]).max() / np.abs(ref).max())
    return err


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 — THE PRIOR (a Kaula law for the plane) AND THE DUAL SOLVE
# ═══════════════════════════════════════════════════════════════════════════
# The prior (kaula_prior, flat_prior), the dual solve (DualFit) and the
# marginal-likelihood fit (fit_hyper) live in ch_normalized.py.


def rel_err(pred, y):
    n = len(y) // 4
    blk = [np.linalg.norm(pred[i * n : (i + 1) * n] - y[i * n : (i + 1) * n])
           / np.linalg.norm(y[i * n : (i + 1) * n]) for i in range(4)]
    return np.linalg.norm(pred - y) / np.linalg.norm(y), blk


def tsvd_predict(cyl, o_fit, o_test, y, modes, rcond):
    Phi = G.cyl_basis(cyl, o_fit, *modes)
    U, s, Vt = np.linalg.svd(Phi, full_matrices=False)
    keep = s > rcond * s[0]
    c = Vt[keep].T @ ((U[:, keep].T @ y) / s[keep])
    return G.cyl_basis(cyl, o_test, *modes) @ c, int(keep.sum()), Phi.shape[1], s, U[:, keep]


def tsvd_coefficients(cyl, o_fit, y, modes, rcond):
    """
    The pipeline's least-squares coefficients (raw basis, truncated SVD — what
    G.ch_pinv_for gives) rescaled to the normalized basis, c̃ = N_mn c_raw, so
    they sit mode by mode on the same axes as the prior and the posterior (the
    raw (m, n) modes ARE normalized modes at the same α).  G.cyl_basis column
    layout: (m, n) cos at 2·n_n·m + 2n, sin at +1; the m = 0 sin column is zero
    and is dropped.  Returns (m, kR, c̃), cos and sin as separate entries.
    """
    n_m, n_n = modes
    Phi = G.cyl_basis(cyl, o_fit, n_m, n_n)
    U, s, Vt = np.linalg.svd(Phi, full_matrices=False)
    keep = s > rcond * s[0]
    c = Vt[keep].T @ ((U[:, keep].T @ y) / s[keep])
    out_m, out_k, out_c = [], [], []
    for m in range(n_m):
        j = jn_zeros(m, n_n)
        blk = c[2 * n_n * m : 2 * n_n * (m + 1)]
        for part in ((blk[0::2],) if m == 0 else (blk[0::2], blk[1::2])):
            out_m.append(np.full(n_n, m))
            out_k.append(j / cyl.alpha)  # kR = j_mn / α
            out_c.append(part * normalization(m, j))
    return tuple(np.concatenate(v) for v in (out_m, out_k, out_c))


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 — FIGURES (pt2 style)
# ═══════════════════════════════════════════════════════════════════════════


def _box(ax, txt, loc=(0.03, 0.04), va="bottom", ha="left"):
    ax.text(*loc, txt, transform=ax.transAxes, va=va, ha=ha, fontsize=7 * FS,
            bbox=dict(fc="white", ec="0.8", lw=0.5))


def _spectra(alpha, fit, kr_edges):
    """
    α-independent spectra of the POSTERIOR MEAN.  The mean is a smooth function
    of k across adjacent radial modes, so what converges as α grows is the
    Hankel density f(k) = c_raw/Δk, Δk = π/(αR), c_raw = c̃/N_mn — not the
    normalized power Σc̃², which for a coherent field falls as 1/α.  So
        S(kR) = (αR/π) Σ_bin c_raw² / Δ(kR)_bin,   E_m = (αR/π) Σ_n c_raw².
    (A PRIOR draw is the opposite case — independent across n — which is why
    the prior is drawn in its own panel, not on these axes.)
    """
    R = CYL_RADIUS
    J = mode_table(alpha)
    craw = [c / np.tile(normalization(m, J[m]), 1 if m == 0 else 2)
            for m, c in enumerate(fit.coefficients())]
    kr = np.concatenate([k for _, k in fit.blocks]) * R
    w2 = np.concatenate(craw) ** 2 * (alpha * R / np.pi)
    Sk = np.array([w2[(kr >= a) & (kr < b)].sum() / (b - a)
                   for a, b in zip(kr_edges[:-1], kr_edges[1:])])
    Em = np.array([(c**2).sum() * (alpha * R / np.pi) for c in craw])
    return Sk, Em


def plot_spectra(spec, theta, outdir):
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.6))
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(spec)))
    for (alpha, (krc, Sk, Em)), c in zip(spec.items(), cols):
        ok = Sk > 0
        axs[0].loglog(krc[ok], Sk[ok], "o-", color=c, ms=3.5, lw=1.6, label=f"α = {alpha:g}")
        axs[1].semilogy(np.arange(len(Em)), Em, "o-", color=c, ms=4, lw=1.2)
    axs[0].set_xlabel("Wavenumber kR [-]", fontsize=10 * FS)
    axs[0].set_ylabel("Hankel power density S(kR) [-]", fontsize=10 * FS)
    axs[0].set_title("Posterior-mean spectrum vs wavenumber", fontsize=10.5 * FS)
    axs[1].set_xlabel("Azimuthal order m [-]", fontsize=10 * FS)
    axs[1].set_ylabel("Order spectrum E_m [-]", fontsize=10 * FS)
    axs[1].set_title("Posterior-mean spectrum vs order", fontsize=10.5 * FS)
    _box(axs[0], "curves collapse above kR ≈ 1;\nbelow, the near-uniform part of the\n"
                 "field spreads over the ever-smaller\nk_min = j_01/(αR) as α grows",
         loc=(0.03, 0.04))
    _box(axs[1], "m ≥ 1 collapses and falls with m;\nm = 0 carries the k → 0 share",
         loc=(0.97, 0.96), va="top", ha="right")
    for ax in axs:
        ax.grid(True, which="both", ls=":", alpha=0.45)
        ax.tick_params(labelsize=9 * FS)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9 * FS, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    path = os.path.join(outdir, PREFIX + "fig1_spectra.pdf")
    G._savefig(fig, path)
    plt.close(fig)
    return path


def plot_law_and_resolution(fit, outdir):
    """(a) the fitted prior law, σ_mn vs kR by order; (b) what the data resolve."""
    ratio = fit.posterior_ratio()
    res = [1.0 - r**2 for r in ratio]  # per-mode resolution, sums to tr R
    n_eff = float(sum(r.sum() for r in res))
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.6))
    for m, ((_, k), p, r) in enumerate(zip(fit.blocks, fit.P, res)):
        kw = dict(cmap="viridis", vmin=0, vmax=M_MAX - 1, s=5, lw=0)
        sc = axs[0].scatter(k * CYL_RADIUS, np.sqrt(p) * fit.alpha, c=np.full(len(k), m), **kw)
        ok = r > 1e-12
        axs[1].scatter(k[ok] * CYL_RADIUS, r[ok], c=np.full(int(ok.sum()), m), **kw)
    th = fit.theta
    axs[0].set_yscale("log")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Wavenumber kR [-]", fontsize=10 * FS)
    axs[0].set_ylabel("Prior σ_mn × α [-]", fontsize=10 * FS)
    axs[0].set_title("The fitted law: falls with k (m = 0) and with m", fontsize=10.5 * FS)
    _box(axs[0], f"P = (K²/α²) e^(−2k d0) (kR)^(−γ) w_m(k r_s)\n"
                 f"d0 = {np.exp(th[1]):.3f} LU, γ = {th[2]:.2f}, r_s = {np.exp(th[3]):.3f} LU",
         loc=(0.03, 0.04))
    axs[1].set_yscale("log")
    axs[1].set_xscale("log")
    axs[1].set_ylim(1e-8, 2)
    axs[1].set_xlabel("Wavenumber kR [-]", fontsize=10 * FS)
    axs[1].set_ylabel("Resolution 1 − σ²_post/σ²_prior [-]", fontsize=10 * FS)
    axs[1].set_title(f"What the patch resolves (α = {fit.alpha:g})", fontsize=10.5 * FS)
    _box(axs[1], f"{sum(len(r) for r in res)} modes, tr R = {n_eff:.0f}\n"
                 "unresolved modes keep the prior σ:\nnever amplified, never cut",
         loc=(0.97, 0.96), va="top", ha="right")
    for ax in axs:
        ax.grid(True, which="both", ls=":", alpha=0.45)
        ax.tick_params(labelsize=9 * FS)
    cb = fig.colorbar(sc, ax=axs, pad=0.015, fraction=0.03)
    cb.set_label("Azimuthal order m [-]", fontsize=10 * FS)
    cb.ax.tick_params(labelsize=9 * FS)
    path = os.path.join(outdir, PREFIX + "fig2_law_resolution.pdf")
    G._savefig(fig, path)
    plt.close(fig)
    return path, n_eff


def plot_heldout(table, outdir):
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.6), sharey=True)
    methods = list(next(iter(table.values())).keys())
    cols = [G.COLOR[2], G.COLOR[5], G.COLOR[1], G.CH_VIOLET]
    x = np.arange(5)
    wbar = 0.8 / len(methods)
    for ax, (fname, rows) in zip(axs, table.items()):
        for i, (meth, c) in enumerate(zip(methods, cols)):
            tot, blk = rows[meth]
            ax.bar(x + (i - (len(methods) - 1) / 2) * wbar, list(blk) + [tot], wbar,
                   color=c, label=meth)
        ax.set_yscale("log")
        ax.set_xticks(x, list(BLOCKS) + ["all"])
        ax.set_title(f"Held-out error, {fname}", fontsize=10.5 * FS)
        ax.set_xlabel("Field component", fontsize=10 * FS)
        ax.grid(True, which="both", axis="y", ls=":", alpha=0.45)
        ax.tick_params(labelsize=9 * FS)
    axs[0].set_ylabel("Relative error ‖ŷ − y‖/‖y‖ [-]", fontsize=10 * FS)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=9 * FS, frameon=False)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    path = os.path.join(outdir, PREFIX + "fig3_heldout.pdf")
    G._savefig(fig, path)
    plt.close(fig)
    return path


def _coef_arrays(fit):
    """Per-coefficient arrays, all orders stacked: m, kR, c̃, prior σ, posterior σ;
    plus the (cos, sin) pair amplitude √((C̃² + S̃²)/2) per (m, n) for the map."""
    c, ratio = fit.coefficients(), fit.posterior_ratio()
    m = np.concatenate([np.full(len(k), mm) for mm, (_, k) in enumerate(fit.blocks)])
    kr = np.concatenate([k for _, k in fit.blocks]) * CYL_RADIUS
    sp = np.sqrt(np.concatenate(fit.P))
    pair_m, pair_kr, pair_a = [], [], []
    for mm, ((_, k), cm) in enumerate(zip(fit.blocks, c)):
        n = len(k) if mm == 0 else len(k) // 2
        a = np.abs(cm) if mm == 0 else np.sqrt(0.5 * (cm[:n] ** 2 + cm[n:] ** 2))
        pair_m.append(np.full(n, mm))
        pair_kr.append(k[:n] * CYL_RADIUS)
        pair_a.append(a)
    pairs = tuple(np.concatenate(v) for v in (pair_m, pair_kr, pair_a))
    return m, kr, np.concatenate(c), sp, sp * np.concatenate(ratio), pairs


def _merge_edges(x, edges, nmin=10):
    """Merge adjacent bins until each holds ≥ nmin points (the lowest kR bins
    otherwise hold one to three modes and the RMS curve jumps between them)."""
    out = [edges[0]]
    for e in edges[1:-1]:
        if np.sum((x >= out[-1]) & (x < e)) >= nmin:
            out.append(e)
    out.append(edges[-1])  # the last bin absorbs any short remainder
    return np.array(out)


def _rms_bins(idx, nb, *vals):
    return [np.array([np.sqrt(np.mean(v[idx == i] ** 2)) if np.any(idx == i) else np.nan
                      for i in range(nb)]) for v in vals]


def plot_coefficients(fits, outdir, labels=(("dF", "anomaly ΔF"), ("total", "total field")), ls=None):
    """
    The normalized coefficients themselves, drawn the way SH spectra are:
      (a) map of the (cos, sin) pair amplitude on the (kR, m) plane — the
          analogue of the SH (l, m) triangle;
      (b) vs kR (the 'degree'): every |c̃_mn| as a dot, with the RMS per
          coefficient of the posterior mean, of the fitted prior σ (the
          'Kaula curve') and of the formal posterior σ, per log-kR bin;
      (c) the same per order m.
    `ls` (optional): {"label": str, field: (m, kR, c̃)} — the least-squares
    coefficients of the current pipeline (tsvd_coefficients), drawn on (b), (c).
    One row per field.  Per-mode amplitudes are at α = ALPHA: the radial mode
    spacing is π/(αR), so they scale with α (fig1 shows the α-free density).
    """
    fig, axs = plt.subplots(len(labels), 3, figsize=(19.5, 5.4 * len(labels)),
                            gridspec_kw=dict(width_ratios=(1.15, 1, 1)))
    edges0 = np.geomspace(0.02, KR_MAX * 1.0001, 20)
    curves = (("posterior mean, RMS |c̃|", "k", "-", "o", 2.0, 3),
              ("posterior σ (formal), RMS", G.COLOR[0], "-", "s", 2.4, 2),
              ("prior σ (fitted law), RMS", G.COLOR[2], "--", None, 1.6, 4))
    rng = np.random.default_rng(0)
    summary = {}
    for row, (fname, lab) in zip(np.atleast_2d(axs), labels):
        fit = fits[fname]
        m, kr, c, sp, se, (pm, pk, pa) = _coef_arrays(fit)
        edges = _merge_edges(kr, edges0)
        krc = np.sqrt(edges[1:] * edges[:-1])
        # (a) the map
        ok = pa > 0
        hi = np.log10(pa[ok]).max()  # 8 decades: the w_m(k r_s) cut-off at k r_s ≪ m is ~40
        sc = row[0].scatter(pk[ok], pm[ok], c=np.log10(pa[ok]), cmap="viridis", vmin=hi - 8, vmax=hi,
                            s=9, marker="s", lw=0, rasterized=True)
        row[0].set_xscale("log")
        row[0].set_ylim(-0.6, M_MAX - 0.4)
        row[0].set_xlabel("Wavenumber kR [-]", fontsize=10 * FS)
        row[0].set_ylabel("Azimuthal order m [-]", fontsize=10 * FS)
        row[0].set_title(f"{lab}: coefficient map, α = {fit.alpha:g}", fontsize=10.5 * FS)
        cb = fig.colorbar(sc, ax=row[0], pad=0.015, fraction=0.05)
        cb.set_label("log10 |c̃_mn|, RMS of the cos/sin pair [-]", fontsize=9 * FS)
        cb.ax.tick_params(labelsize=8 * FS)
        # (b) vs kR
        idx = np.digitize(kr, edges) - 1
        rs, re, rp = _rms_bins(idx, len(krc), c, se, sp)
        row[1].scatter(kr, np.abs(c), s=2, color="0.72", lw=0, rasterized=True,
                       label="individual |c̃_mn| (cos and sin)")
        for v, (name, col, lst, mk, lw, z) in zip((rs, re, rp), curves):
            row[1].loglog(krc, v, ls=lst, marker=mk, color=col, lw=lw, ms=4, label=name, zorder=z)
        if ls is not None:
            lm, lk, lc = ls[fname]
            row[1].scatter(lk, np.abs(lc), s=16, marker="^", color=G.CH_VIOLET, lw=0, alpha=0.7,
                           zorder=5, label=f"least squares {ls['label']}, individual")
            (lr,) = _rms_bins(np.digitize(lk, edges) - 1, len(krc), lc)
            row[1].loglog(krc, lr, "-.", marker="^", color=G.CH_VIOLET, lw=2.0, ms=5, zorder=6,
                          label="least squares, RMS")
            lp = np.sqrt(np.concatenate([fit.prior(fit.theta, mm, lk[lm == mm] / CYL_RADIUS, fit.alpha)
                                         for mm in range(lm.max() + 1)]))
        n_det = int((np.abs(c) > se).sum())
        tr_r = float((1.0 - (se / sp) ** 2).sum())
        row[1].set_xlabel("Wavenumber kR [-]", fontsize=10 * FS)
        row[1].set_ylabel("Normalized coefficient [-]", fontsize=10 * FS)
        row[1].set_title(f"{lab}: spectrum vs wavenumber", fontsize=10.5 * FS)
        _box(row[1], "per coefficient, σ_post ≈ prior σ: radial modes are\n"
                     "π/(αR) apart, finer than the patch can separate,\n"
                     f"so the data fix tr R = {tr_r:.0f} combinations, not single c̃\n"
                     f"|c̃| > σ_post: {n_det} of {len(c)} coefficients\n"
                     f"sample noise = nugget, {np.sqrt(fit.nugget):.0e} × block RMS",
             loc=(0.03, 0.04))
        # (c) vs m
        rs_m, re_m, rp_m = _rms_bins(m, M_MAX, c, se, sp)
        row[2].scatter(m + rng.uniform(-0.28, 0.28, len(m)), np.abs(c), s=2, color="0.72",
                       lw=0, rasterized=True)
        for v, (name, col, lst, mk, lw, z) in zip((rs_m, re_m, rp_m), curves):
            row[2].semilogy(np.arange(M_MAX), v, ls=lst, marker=mk, color=col, lw=lw, ms=4, zorder=z)
        if ls is not None:
            row[2].scatter(lm + rng.uniform(-0.28, 0.28, len(lm)), np.abs(lc), s=16, marker="^",
                           color=G.CH_VIOLET, lw=0, alpha=0.7, zorder=5)
            (lr_m,) = _rms_bins(lm, M_MAX, lc)
            row[2].semilogy(np.arange(M_MAX), lr_m, "-.", marker="^", color=G.CH_VIOLET, lw=2.0,
                            ms=5, zorder=6)
        drop = np.log10(rs_m[1] / rs_m[M_MAX - 1])
        row[2].set_xlabel("Azimuthal order m [-]", fontsize=10 * FS)
        row[2].set_ylabel("Normalized coefficient [-]", fontsize=10 * FS)
        row[2].set_title(f"{lab}: spectrum vs order", fontsize=10.5 * FS)
        ls_txt = ("" if ls is None else
                  f"\nleast squares, its {len(lc)} modes: |c̃_LS| > prior σ in "
                  f"{100 * np.mean(np.abs(lc) > lp):.0f} %, > 10× in {100 * np.mean(np.abs(lc) > 10 * lp):.0f} %")
        _box(row[2], f"posterior RMS |c̃| falls {drop:.1f} decades\nfrom m = 1 to m = {M_MAX - 1}" + ls_txt,
             loc=(0.97, 0.96), va="top", ha="right")
        lo_y = np.nanmin(np.concatenate([rs, re, rs_m, re_m])) / 30
        hi_y = max(np.abs(c).max(), np.nanmax(rp), np.nanmax(rp_m),
                   0.0 if ls is None else np.abs(lc).max()) * 3
        for ax in row[1:]:
            ax.set_ylim(lo_y, hi_y)
        for ax in row:
            ax.grid(True, which="both", ls=":", alpha=0.45)
            ax.tick_params(labelsize=9 * FS)
        summary[fname] = dict(n_det=n_det, n=len(c), tr_r=tr_r, drop_m=drop)
    h, lab = np.atleast_2d(axs)[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9 * FS, frameon=False,
               markerscale=1.5)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    path = os.path.join(outdir, PREFIX + "fig4_coefficients.pdf")
    G._savefig(fig, path)
    plt.close(fig)
    return path, summary


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — MAIN
# ═══════════════════════════════════════════════════════════════════════════


def main(outdir="Images", verbose=True):
    t0 = time.time()
    os.makedirs(outdir, exist_ok=True)
    S = setup()
    cyl, obs, fld = S["cyl"], S["obs"], S["fields"]
    print(f"{SEP}\n  Normalized CH basis + Kaula prior at α = {ALPHA:g}  (pt1 patch, Eros +z)\n{SEP}")
    print(f"  patch R = {CYL_RADIUS} LU, H = {CYL_HEIGHT} LU; field points fit/test/ML = "
          f"{len(obs['fit'])}/{len(obs['test'])}/{len(obs['hyper'])}")
    print(f"  basis check: normalized × N_mn vs G.cyl_basis, max rel. diff = "
          f"{check_against_global(cyl, obs['test'][:60]):.1e}")
    jt = mode_table(ALPHA)
    n_cols = sum(len(j) * (1 if m == 0 else 2) for m, j in enumerate(jt))
    print(f"  band kR ≤ {KR_MAX:g}, m < {M_MAX}: {n_cols} columns at α = {ALPHA:g} "
          f"(n_max = {len(jt[0])} for m = 0)")

    B_fit = build_blocks(ALPHA, cyl, obs["fit"])
    B_test = build_blocks(ALPHA, cyl, obs["test"])
    B_hyp = build_blocks(ALPHA, cyl, obs["hyper"])

    # ── hyperparameters by marginal likelihood (ML subset of points) ────────
    theta, theta_flat, fits = {}, {}, {}
    for fname in ("dF", "total"):
        y_h = fld["hyper"][fname]
        th, r = fit_hyper(B_hyp, y_h, kaula_prior, THETA0 if fname == "dF" else theta["dF"],
                          free=FREE_KAULA)
        thf, rf = fit_hyper(B_hyp, y_h, flat_prior, THETA0, free=FREE_FLAT)
        theta[fname], theta_flat[fname] = th, thf
        print(f"\n  ML hyperparameters, {fname}: K² = {np.exp(th[0]):.3e}, d0 = {np.exp(th[1]):.4f} LU, "
              f"γ = {th[2]:.2f}, r_s = {np.exp(th[3]):.3f} LU  ({r.nfev} evals)")
        print(f"    flat prior: K² = {np.exp(thf[0]):.3e};  −log ML: Kaula {r.fun:.1f} vs flat "
              f"{rf.fun:.1f}  (Δ = {rf.fun - r.fun:.0f} in favour of "
              f"{'Kaula' if r.fun < rf.fun else 'flat'})")
        print(f"    [{time.time() - t0:.0f} s]")

    # ── TABLE 1 — held-out accuracy at α = 100 ──────────────────────────────
    table = {}
    print(f"\n  TABLE 1 — held-out field error at α = {ALPHA:g}, relative ‖ŷ − y‖/‖y‖")
    print(f"  {'field':6s} {'method':34s} {'all':>9s} " + " ".join(f"{b:>9s}" for b in BLOCKS)
          + f" {'kept / nugget':>15s}")
    tsvd_info, ls_coef = {}, {"label": "(12,12), TSVD 1e-6"}
    for fname, lab in (("dF", "anomaly ΔF"), ("total", "total field")):
        y_f, y_t = fld["fit"][fname], fld["test"][fname]
        rows = {}
        ls_coef[fname] = tsvd_coefficients(cyl, obs["fit"], y_f, (12, 12), 1e-6)
        for modes, rc in (((8, 8), 1e-4), ((12, 12), 1e-6)):
            pred, kept, ncol, s, Uk = tsvd_predict(cyl, obs["fit"], obs["test"], y_f, modes, rc)
            rows[f"raw TSVD {modes}, rcond {rc:.0e}"] = rel_err(pred, y_t) + (f"{kept}/{ncol}",)
            tsvd_info[(modes, rc)] = Uk
        fit_flat = DualFit(B_fit, y_f, theta_flat[fname], flat_prior)
        rows["normalized, flat prior"] = rel_err(fit_flat.predict(B_test), y_t) + (
            f"all, ν {fit_flat.nugget:.0e}",)
        fit_k = DualFit(B_fit, y_f, theta[fname], kaula_prior)
        fits[fname] = fit_k
        rows["normalized, Kaula prior"] = rel_err(fit_k.predict(B_test), y_t) + (
            f"all, ν {fit_k.nugget:.0e}",)
        for meth, (tot, blk, kept) in rows.items():
            print(f"  {fname:6s} {meth:34s} {tot:9.2e} " + " ".join(f"{b:9.2e}" for b in blk)
                  + f" {kept:>15s}")
        table[lab] = {k: v[:2] for k, v in rows.items()}

    # ── TABLE 2 — α-convergence at the α = 100 hyperparameters ─────────────
    print(f"\n  TABLE 2 — α-convergence (prior fixed at the α = {ALPHA:g} ML values)")
    print(f"  {'α':>5s} {'cols':>7s} {'ΔF held-out':>12s} {'total held-out':>15s} "
          f"{'max|Δpred| vs α=100 (ΔF)':>26s}")
    spec, ref_pred = {}, fits["dF"].predict(B_test)
    kr_edges = np.geomspace(0.01, KR_MAX, 22)
    krc = np.sqrt(kr_edges[1:] * kr_edges[:-1])
    for a in ALPHAS:
        if a == ALPHA:
            Bf, Bt = B_fit, B_test
        else:
            Bf, Bt = build_blocks(a, cyl, obs["fit"]), build_blocks(a, cyl, obs["test"])
        e = {}
        for fname in ("dF", "total"):
            f_a = DualFit(Bf, fld["fit"][fname], theta[fname], kaula_prior, alpha=a)
            p_a = f_a.predict(Bt)
            e[fname] = rel_err(p_a, fld["test"][fname])[0]
            if fname == "dF":
                dpred = np.abs(p_a - ref_pred).max() / np.abs(ref_pred).max()
                Sk, Em = _spectra(a, f_a, kr_edges)
                spec[a] = (krc, Sk, Em)
        ncol = sum(B.shape[1] for B, _ in Bf)
        print(f"  {a:5.0f} {ncol:7d} {e['dF']:12.2e} {e['total']:15.2e} {dpred:26.1e}")

    # ── TABLE 3 — field information on β kept by the coefficients ───────────
    # CH only, white sample noise σ_b = SIGMA_REL_INFO × block RMS of the total.
    # A truncated basis keeps the data-space subspace U_r of its retained
    # directions, and the β information it carries is
    #     F = Aᵀ U_r (U_rᵀ Σ U_r)⁻¹ U_rᵀ A    (vs Aᵀ Σ⁻¹ A for the samples).
    # Raw TSVD: U_r = left singular vectors of Φ above rcond.  Normalized basis
    # with the prior: the same cutoff on the singular values of Φ̃ P^{1/2}, i.e.
    # eigenvalues of Φ̃PΦ̃ᵀ above rcond² — the directions that survive floating
    # point at the same relative precision.
    A = G.A_field_contrast(S["P"], S["bulk"], obs["fit"])
    sig = SIGMA_REL_INFO * row_scale(fld["fit"]["total"])
    Fi_field = (A / sig[:, None] ** 2).T @ A
    s_field = np.sqrt(np.diag(np.linalg.inv(Fi_field)))

    def kept_info(Ur):
        M = Ur.T @ (sig[:, None] ** 2 * Ur)
        Fi = (Ur.T @ A).T @ np.linalg.solve(M, Ur.T @ A)
        try:
            return np.sqrt(np.diag(np.linalg.inv(Fi))) / s_field
        except np.linalg.LinAlgError:  # a direction the kept modes cannot see
            return np.full(len(s_field), np.inf)

    fk = fits["dF"]
    lam, Ue = np.linalg.eigh(sum((B * p) @ B.T for (B, _), p in zip(fk.blocks, fk.P)))
    print(f"\n  TABLE 3 — σ_β from the CH coefficients / σ_β from the field samples "
          f"(CH only, white noise {SIGMA_REL_INFO:g}× block RMS; 1.00 = nothing lost)")
    print(f"  {'basis, cutoff on singular values':40s} {'kept':>6s} "
          + " ".join(f"{n[:20]:>21s}" for n in S["names"]))
    for (modes, rc), Uk in tsvd_info.items():
        print(f"  {f'raw {modes}, rcond {rc:.0e}':40s} {Uk.shape[1]:6d} "
              + " ".join(f"{v:21.2f}" for v in kept_info(Uk)))
        keep = lam > rc**2 * lam.max()
        print(f"  {f'normalized + prior, cutoff {rc:.0e}':40s} {int(keep.sum()):6d} "
              + " ".join(f"{v:21.2f}" for v in kept_info(Ue[:, keep])))

    # ── figures ─────────────────────────────────────────────────────────────
    p1 = plot_spectra(spec, theta["dF"], outdir)
    p2, n_eff = plot_law_and_resolution(fits["dF"], outdir)
    p3 = plot_heldout(table, outdir)
    p4, coef_sum = plot_coefficients(fits, outdir, ls=ls_coef)
    for fname, d in coef_sum.items():
        print(f"  fig 4, {fname}: |c̃| > σ_post for {d['n_det']} of {d['n']} coefficients, "
              f"tr R = {d['tr_r']:.0f}; posterior RMS |c̃| falls {d['drop_m']:.1f} decades m = 1 → {M_MAX - 1}")
    print(f"\n  resolved parameters (trace of the resolution matrix), ΔF at α = {ALPHA:g}: "
          f"{n_eff:.0f} of {n_cols}")
    print(f"  figures: {p1}\n           {p2}\n           {p3}\n           {p4}")
    print(f"  done in {time.time() - t0:.0f} s")
    return dict(theta=theta, theta_flat=theta_flat, table=table, spec=spec, n_eff=n_eff)


if __name__ == "__main__":
    main()
