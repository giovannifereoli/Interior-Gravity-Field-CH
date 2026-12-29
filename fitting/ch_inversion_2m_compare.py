"""
Two mascons with mass conservation, in GLOBAL SPHERICAL HARMONICS (the SH counterpart
of ch_inversion_2m.py): mass fractions (beta1, beta2) estimated from differences of
SH coefficients.  Figures go to figures/ch_inversion_2m_compare/.

Set-up:
1) Unknowns are the mass fractions β1, β2, not Δμ.
   Δμ_j = β_j * μ_tot
   β̃   = 1 - (β1+β2)

2) Residuals are differences of spherical-harmonics coefficients:
   ΔCS_obs = CS_T - CS_CD
   Model:  ΔCS(β) = (β̃-1) CS_CD + Σ CS_j(Δμ_j) = -(β1+β2) CS_CD + CS_1(β1 μ_tot)+CS_2(β2 μ_tot)

Implementation strategy (robust + minimal physics assumptions):
- Cache baseline poly field (pot+acc) at sampling points once.
- Fit SH coefficients for:
    (a) baseline: CS_CD  from poly field
    (b) unit-mascon signatures: c1, c2 such that CS_j(Δμ)=Δμ * c_j
        computed by fitting SH to point-mass field with μ=1 at the same points.
- Forward truth:
    Choose (β1_true, β2_true). Then:
      CS_T = β̃ CS_CD + (β1 μ_tot)c1 + (β2 μ_tot)c2
  (equivalent to generating the field and refitting: the mapping field -> coeffs is linear.)
- Inverse:
    Observed ΔCS_obs = CS_T - CS_CD
    Model ΔCS(β) = -(β1+β2) CS_CD + (β1 μ_tot)c1 + (β2 μ_tot)c2
    Solve β via LSQ + MCMC.

No solver shows figures; they are drawn and saved at the end.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import os as _os, sys as _sys  # shared modules live in <repo>/common
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "common"))
if __name__ == "__main__" and _os.path.isdir(_os.path.join(_ROOT, "common")):
    _os.chdir(_ROOT)  # data paths are relative to the repo root (not in a copy run elsewhere)
import figstyle as FIG  # shared figure style (MCMC journal look)
from dataclasses import dataclass
from typing import Tuple, Optional
from math import factorial

from scipy.optimize import least_squares
from scipy.special import lpmv

import mesh_utility
import ch_raw as CH  # shared polyhedron and point-mass fields
import ch_plots as CP  # shared CH figures (house look of the density scripts)

FIG_DIR = "figures/ch_inversion_2m_compare"  # this script's figures
CP.OUTDIR = FIG_DIR
eval_poly_gravity = CH.eval_polyhedron  # (vertices, faces, density, points) -> pot, acc
mascon_potential_acc = CH.mascon_potential_acc  # (points, r_m, mu, softening) -> V, a


# ======================================================================================
# Geometry + sampling
# ======================================================================================


def bounding_sphere_radius(vertices: np.ndarray, center: np.ndarray) -> float:
    """Radius of the smallest sphere about `center` that contains every vertex."""
    return float(np.linalg.norm(vertices - center[None, :], axis=1).max())


def sample_points_in_spherical_shell(
    num_points: int,
    r_min: float,
    r_max: float,
    center: np.ndarray,
    seed: int = 1,
) -> np.ndarray:
    """
    Points uniform in the volume of the shell r_min <= |p - center| <= r_max
    (np.random.default_rng(seed)).
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, num_points)
    r = (r_min**3 + u * (r_max**3 - r_min**3)) ** (1.0 / 3.0)

    cos_th = rng.uniform(-1.0, 1.0, num_points)
    th = np.arccos(cos_th)
    lon = rng.uniform(0.0, 2.0 * np.pi, num_points)

    x = r * np.sin(th) * np.cos(lon)
    y = r * np.sin(th) * np.sin(lon)
    z = r * np.cos(th)

    return np.column_stack((x, y, z)) + center[None, :]


def cart_to_sph(
    points: np.ndarray, center: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spherical coordinates about `center`: r, latitude, longitude in [0, 2 pi)."""
    p = points - center[None, :]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    lon = np.arctan2(y, x) % (2.0 * np.pi)
    lat = np.arcsin(np.clip(z / (r + 1e-30), -1.0, 1.0))
    return r, lat, lon


# ======================================================================================
# Poly gravity evaluation
# ======================================================================================


def estimate_mu_tot_from_poly(
    pot_poly: np.ndarray, points: np.ndarray, center: np.ndarray
) -> float:
    """
    Sign-agnostic μ_tot magnitude estimator (robust to potential sign convention):
      |U| ≈ μ/r  => μ ≈ median(|U| r)
    """
    r = np.linalg.norm(points - center[None, :], axis=1)
    mu_mag = np.median(np.abs(pot_poly) * r)
    if not np.isfinite(mu_mag) or mu_mag <= 0.0:
        raise ValueError(f"Bad mu_tot estimate: {mu_mag}")
    return float(mu_mag)


# ======================================================================================
# Mascon anomalies (point masses)
# ======================================================================================


# ======================================================================================
# Mass bookkeeping in beta-space
# ======================================================================================


def beta_tilde(beta: np.ndarray) -> float:
    """Mass fraction left in the constant-density body: 1 - sum(beta)."""
    beta = np.asarray(beta, float)
    return float(1.0 - np.sum(beta))


def beta_feasible(beta: np.ndarray) -> bool:
    """
    Minimal constraints for redistribution with nonnegative baseline:
      beta1>=0, beta2>=0, beta1+beta2 <= 1
    """
    beta = np.asarray(beta, float)
    if beta.shape != (2,):
        return False
    if np.any(~np.isfinite(beta)):
        return False
    if np.any(beta < 0.0):
        return False
    return (beta[0] + beta[1]) <= 1.0


# ======================================================================================
# GLOBAL spherical harmonics (FULLY NORMALIZED, real C/S)
# ======================================================================================


@dataclass
class SHSpec:
    """Global SH model: maximum degree L, reference radius R_ref, expansion centre."""
    L: int
    R_ref: float
    center: np.ndarray


def sh_num_params(L: int) -> int:
    """Number of real SH coefficients up to degree L: (L + 1)^2."""
    return (L + 1) ** 2


def sh_param_indexing(L: int):
    """
    Degree, order and kind ('C' or 'S') of every coefficient, in the order
    C00, C10, C11, S11, C20, C21, S21, C22, S22, ...
    """
    ls, ms, ks = [0], [0], ["C"]
    for l in range(1, L + 1):
        ls.append(l)
        ms.append(0)
        ks.append("C")
        for m in range(1, l + 1):
            ls.append(l)
            ms.append(m)
            ks.append("C")
            ls.append(l)
            ms.append(m)
            ks.append("S")
    return np.array(ls, int), np.array(ms, int), np.array(ks, object)


def _N_lm(l: int, m: int) -> float:
    """Full normalization of the associated Legendre function of degree l, order m."""
    fac = 1.0 if m == 0 else 2.0
    return np.sqrt(fac * (2 * l + 1) * factorial(l - m) / factorial(l + m))


def _Pbar_lm(l: int, m: int, x: np.ndarray) -> np.ndarray:
    """Fully normalized associated Legendre function Pbar_lm(x)."""
    return _N_lm(l, m) * lpmv(m, l, x)


def _dP_lm_dx(l: int, m: int, x: np.ndarray) -> np.ndarray:
    """
    dP_lm/dx from the recurrence (l x P_lm - (l + m) P_l-1,m) / (x^2 - 1),
    with the pole singularity clipped at |x^2 - 1| = 1e-14.
    """
    if l == 0:
        return np.zeros_like(x)
    P_lm = lpmv(m, l, x)
    P_lm1 = lpmv(m, l - 1, x)
    denom = x * x - 1.0
    denom = np.where(np.abs(denom) < 1e-14, np.sign(denom) * 1e-14, denom)
    return (l * x * P_lm - (l + m) * P_lm1) / denom


def _dPbar_lm_dx(l: int, m: int, x: np.ndarray) -> np.ndarray:
    """d Pbar_lm / dx."""
    return _N_lm(l, m) * _dP_lm_dx(l, m, x)


def sh_basis_potential_and_acc(
    spec: SHSpec, points: np.ndarray, l: int, m: int, kind: str
):
    """
    Potential and Cartesian acceleration of one SH basis function
    R^l / r^(l+1) Pbar_lm(sin lat) {cos, sin}(m lon) (kind 'C' or 'S'), at `points`.
    """
    r, lat, lon = cart_to_sph(points, spec.center)
    x = np.sin(lat)
    coslat = np.cos(lat)

    R = spec.R_ref
    k = (R**l) / ((r + 1e-30) ** (l + 1))

    Pbar = _Pbar_lm(l, m, x)

    if m == 0:
        trig = np.ones_like(lon)
        dtrig_dlon = np.zeros_like(lon)
    else:
        if kind == "C":
            trig = np.cos(m * lon)
            dtrig_dlon = -m * np.sin(m * lon)
        else:
            trig = np.sin(m * lon)
            dtrig_dlon = m * np.cos(m * lon)

    V = k * Pbar * trig

    dV_dr = -(l + 1) * V / (r + 1e-30)
    dPbar_dx = _dPbar_lm_dx(l, m, x)
    dV_dlat = k * dPbar_dx * coslat * trig
    dV_dlon = k * Pbar * dtrig_dlon

    a_r = dV_dr
    a_lat = dV_dlat / (r + 1e-30)
    a_lon = dV_dlon / ((r + 1e-30) * (coslat + 1e-30))

    cl = np.cos(lat)
    sl = np.sin(lat)
    co = np.cos(lon)
    so = np.sin(lon)

    e_r = np.column_stack((cl * co, cl * so, sl))
    e_lat = np.column_stack((-sl * co, -sl * so, cl))
    e_lon = np.column_stack((-so, co, 0.0 * so))

    a_cart = a_r[:, None] * e_r + a_lat[:, None] * e_lat + a_lon[:, None] * e_lon
    return V, a_cart


def build_sh_design_matrices(
    spec: SHSpec, points: np.ndarray, use_potential: bool = True, use_acc: bool = True
):
    """
    Potential (N, P) and acceleration (3N, P; rows x, y, z per point) design
    matrices of every SH coefficient at `points` (None where not asked).
    """
    L = spec.L
    P = sh_num_params(L)
    N = points.shape[0]

    ls, ms, ks = sh_param_indexing(L)

    A_pot = np.zeros((N, P), float) if use_potential else None
    A_acc = np.zeros((3 * N, P), float) if use_acc else None

    for j in range(P):
        l = int(ls[j])
        m = int(ms[j])
        kind = str(ks[j])
        Vb, ab = sh_basis_potential_and_acc(spec, points, l, m, kind)
        if use_potential:
            A_pot[:, j] = Vb
        if use_acc:
            A_acc[0::3, j] = ab[:, 0]
            A_acc[1::3, j] = ab[:, 1]
            A_acc[2::3, j] = ab[:, 2]
    return A_pot, A_acc


def fit_sh_to_field(
    shspec: SHSpec,
    points: np.ndarray,
    pot: np.ndarray,
    acc: np.ndarray,
    w_acc: float = 1.0,
    w_pot: float = 1.0,
) -> np.ndarray:
    """Weighted joint least-squares SH fit to potential and acceleration samples."""
    A_pot, A_acc = build_sh_design_matrices(
        shspec, points, use_potential=True, use_acc=True
    )
    b_pot = pot
    b_acc = acc.reshape(-1, order="C")
    aug_A = np.vstack([w_acc * A_acc, w_pot * A_pot])
    aug_b = np.hstack([w_acc * b_acc, w_pot * b_pot])
    coeffs, *_ = np.linalg.lstsq(aug_A, aug_b, rcond=None)
    return coeffs


# ======================================================================================
# Coefficient-space model pieces
# ======================================================================================


def build_coefficient_signatures(
    vertices,
    faces,
    density: float,
    shspec: SHSpec,
    points: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    parallel: bool = False,
    softening: float = 0.0,
    w_acc_fit: float = 1.0,
    w_pot_fit: float = 1.0,
):
    """
    Returns:
      CS_CD  : baseline SH coeffs from poly at density
      c1,c2  : unit-mu coefficient signatures for mascons at r1,r2
      mu_tot : magnitude estimate from poly potential
    """
    pot_poly, acc_poly = eval_poly_gravity(
        vertices, faces, density, points, parallel=parallel
    )
    mu_tot = estimate_mu_tot_from_poly(pot_poly, points, center=shspec.center)

    CS_CD = fit_sh_to_field(
        shspec, points, pot_poly, acc_poly, w_acc=w_acc_fit, w_pot=w_pot_fit
    )

    pot1u, acc1u = mascon_potential_acc(points, r1, mu=1.0, softening=softening)
    pot2u, acc2u = mascon_potential_acc(points, r2, mu=1.0, softening=softening)

    c1 = fit_sh_to_field(shspec, points, pot1u, acc1u, w_acc=w_acc_fit, w_pot=w_pot_fit)
    c2 = fit_sh_to_field(shspec, points, pot2u, acc2u, w_acc=w_acc_fit, w_pot=w_pot_fit)

    return CS_CD, c1, c2, mu_tot


def forward_truth_coeffs_by_refit(
    beta_true: np.ndarray,
    mu_tot: float,
    shspec: SHSpec,
    points: np.ndarray,
    vertices,
    faces,
    density: float,
    r1: np.ndarray,
    r2: np.ndarray,
    parallel: bool = False,
    softening: float = 0.0,
    w_acc_fit: float = 1.0,
    w_pot_fit: float = 1.0,
):
    """
    Build CS_T by *actually evaluating the truth field* and refitting SH.
    This breaks the inverse-crime and introduces truncation/model-mismatch realism.
    """
    beta_true = np.asarray(beta_true, float)
    if not beta_feasible(beta_true):
        raise ValueError(f"beta_true infeasible: {beta_true}")

    bt = beta_tilde(beta_true)
    mu1 = beta_true[0] * mu_tot
    mu2 = beta_true[1] * mu_tot

    # baseline poly field
    pot_poly, acc_poly = eval_poly_gravity(
        vertices, faces, density, points, parallel=parallel
    )

    # mascon fields (with truth mu1, mu2)
    pot1, acc1 = mascon_potential_acc(points, r1, mu=mu1, softening=softening)
    pot2, acc2 = mascon_potential_acc(points, r2, mu=mu2, softening=softening)

    # truth field
    pot_T = bt * pot_poly + pot1 + pot2
    acc_T = bt * acc_poly + acc1 + acc2

    # refit SH coefficients from truth field
    CS_T = fit_sh_to_field(
        shspec, points, pot_T, acc_T, w_acc=w_acc_fit, w_pot=w_pot_fit
    )
    return CS_T


def forward_truth_coeffs_from_betas(
    beta_true: np.ndarray,
    mu_tot: float,
    CS_CD: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
):
    """
    Truth coefficients from the signatures: CS_T = beta~ CS_CD + mu1 c1 + mu2 c2,
    with mu_j = beta_j mu_tot.
    """
    bt = beta_tilde(beta_true)
    mu1 = beta_true[0] * mu_tot
    mu2 = beta_true[1] * mu_tot
    CS_T = bt * CS_CD + mu1 * c1 + mu2 * c2
    return CS_T


def delta_cs_model(
    beta: np.ndarray, mu_tot: float, CS_CD: np.ndarray, c1: np.ndarray, c2: np.ndarray
) -> np.ndarray:
    """Coefficient discrepancy model ΔCS(β) = -(β1 + β2) CS_CD + β1 μ_tot c1 + β2 μ_tot c2."""
    # ΔCS(β) = -(β1+β2) CS_CD + (β1 μ_tot)c1 + (β2 μ_tot)c2
    beta = np.asarray(beta, float)
    return (
        (-(beta[0] + beta[1]) * CS_CD)
        + (beta[0] * mu_tot) * c1
        + (beta[1] * mu_tot) * c2
    )


# ======================================================================================
# Covariance builder (1% of CD coeff components)
# ======================================================================================


def build_sigma_from_cd_coeffs(CS_CD: np.ndarray, frac: float = 0.01) -> np.ndarray:
    """
    Sigma = diag( (frac * max(|CS_CD_k|, floor))^2 )
    Floor prevents zero coefficients from giving zero-variance.
    """
    CS_CD = np.asarray(CS_CD, float)
    floor = frac * (np.median(np.abs(CS_CD)) + 1e-30)  # tiny but not zero
    sig = frac * np.maximum(np.abs(CS_CD), floor)
    return np.diag(sig * sig)


# ======================================================================================
# Inverse in coefficient space: LSQ + MCMC
# ======================================================================================


def estimate_betas_from_deltaCS_lsq(
    deltaCS_obs: np.ndarray,
    mu_tot: float,
    CS_CD: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    x0_beta: np.ndarray,
    bounds_beta: Tuple[np.ndarray, np.ndarray],
    Sigma: Optional[np.ndarray] = None,
):
    """
    Solve min || L^{-1} (ΔCS_model(beta) - ΔCS_obs) ||^2  with Sigma = L L^T.
    """
    y = np.asarray(deltaCS_obs, float)
    lb, ub = np.asarray(bounds_beta[0], float), np.asarray(bounds_beta[1], float)

    if Sigma is None:

        def whiten(v):
            """Residual whitened by the Cholesky factor of Sigma (identity if None)."""
            return v

    else:
        L = np.linalg.cholesky(Sigma + 1e-30 * np.eye(Sigma.shape[0]))
        Linv = np.linalg.inv(L)

        def whiten(v):
            """Residual whitened by the Cholesky factor of Sigma (identity if None)."""
            return Linv @ v

    def fun(beta):
        """Whitened residual ΔCS(β) - ΔCS_obs (1e6 outside the bounds or the feasible set)."""
        beta = np.asarray(beta, float)
        if (np.any(beta < lb) or np.any(beta > ub)) or (not beta_feasible(beta)):
            return 1e6 * np.ones_like(y)
        r = delta_cs_model(beta, mu_tot, CS_CD, c1, c2) - y
        return whiten(r)

    return least_squares(
        fun,
        x0=np.asarray(x0_beta, float),
        bounds=(lb, ub),
        method="trf",
        jac="2-point",
        ftol=1e-14,
        xtol=1e-14,
        gtol=1e-14,
        max_nfev=20000,
        x_scale="jac",
        loss="linear",
        diff_step=1e-6,
        tr_solver="exact",
        verbose=2,
    )


def estimate_betas_from_deltaCS_mcmc(
    deltaCS_obs: np.ndarray,
    mu_tot: float,
    CS_CD: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    x0_beta: np.ndarray,
    bounds_beta: Tuple[np.ndarray, np.ndarray],
    Sigma: Optional[np.ndarray] = None,
    sigma_like: Optional[float] = None,
    nwalkers: int = 48,
    n_burn: int = 1500,
    n_steps: int = 4000,
    thin: int = 10,
    seed: int = 123,
):
    """
    MCMC (emcee) estimate of β1, β2 from the observed coefficient discrepancy.

    Flat prior inside the bounds and on the feasible set (beta_feasible); Gaussian
    likelihood with covariance Sigma, or of width sigma_like (default 1% of the data
    RMS) when Sigma is None.  nwalkers walkers around x0_beta, n_burn burn-in steps,
    then n_steps kept, thinned by `thin`.

    Returns:
        SimpleNamespace: x (posterior median), cov, cost (at the MAP sample), samples,
        log_prob, sampler, corner_fig (house-style corner plot), sigma_like,
        beta_map, mu_tot.
    """
    from types import SimpleNamespace

    try:
        import emcee
    except Exception as e:
        raise ImportError("emcee is required: pip install emcee") from e


    y = np.asarray(deltaCS_obs, float)
    lb, ub = np.asarray(bounds_beta[0], float), np.asarray(bounds_beta[1], float)

    if Sigma is not None:
        L = np.linalg.cholesky(Sigma + 1e-30 * np.eye(Sigma.shape[0]))
        Linv = np.linalg.inv(L)

        def quad_form(res):
            """Squared Mahalanobis norm of the residual under the likelihood covariance."""
            z = Linv @ res
            return float(np.dot(z, z))

        sigma_like_used = None
    else:
        if sigma_like is None:
            y_rms = np.sqrt(np.mean(y**2)) + 1e-30
            sigma_like = 0.01 * y_rms
        inv_sigma2 = 1.0 / (sigma_like**2)

        def quad_form(res):
            """Squared Mahalanobis norm of the residual under the likelihood covariance."""
            return float(np.sum(res * res) * inv_sigma2)

        sigma_like_used = sigma_like

    def log_prior(beta):
        """Flat inside the bounds and the feasible set; -inf outside."""
        beta = np.asarray(beta, float)
        if np.any(beta < lb) or np.any(beta > ub):
            return -np.inf
        if not beta_feasible(beta):
            return -np.inf
        return 0.0

    def log_prob(beta):
        """Log posterior: prior - 1/2 residual quadratic form."""
        lp = log_prior(beta)
        if not np.isfinite(lp):
            return -np.inf
        res = delta_cs_model(beta, mu_tot, CS_CD, c1, c2) - y
        return lp - 0.5 * quad_form(res)

    ndim = 2
    rng = np.random.default_rng(seed)

    scale = np.maximum(0.2 * np.abs(np.asarray(x0_beta, float)), np.array([1e-6, 1e-6]))
    p0 = (
        np.asarray(x0_beta, float)[None, :]
        + rng.normal(size=(nwalkers, ndim)) * scale[None, :]
    )

    for i in range(nwalkers):
        p0[i] = np.minimum(np.maximum(p0[i], lb), ub)
        for _ in range(50):
            if beta_feasible(p0[i]):
                break
            p0[i] *= 0.5

    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
    sampler.run_mcmc(p0, n_burn, progress=True)
    sampler.reset()
    sampler.run_mcmc(None, n_steps, progress=True)

    samples = sampler.get_chain(flat=True, thin=thin)
    logp = sampler.get_log_prob(flat=True, thin=thin)

    beta_hat = np.median(samples, axis=0)
    cov_hat = np.cov(samples, rowvar=False)

    i_map = int(np.argmax(logp))
    beta_map = samples[i_map]
    res_map = delta_cs_model(beta_map, mu_tot, CS_CD, c1, c2) - y
    cost_hat = 0.5 * float(np.sum(res_map**2))

    # corner plot in the house look (common/ch_plots.py), not the `corner` package's
    corner_fig = CP.corner_plot(samples, [r"\beta_1", r"\beta_2"], unit="")

    return SimpleNamespace(
        x=beta_hat,
        cov=cov_hat,
        cost=cost_hat,
        success=True,
        message="MCMC posterior median estimate (beta1,beta2) in coefficient space",
        samples=samples,
        log_prob=logp,
        sampler=sampler,
        corner_fig=corner_fig,
        sigma_like=sigma_like_used,
        beta_map=beta_map,
        mu_tot=mu_tot,
    )


# ======================================================================================
# Plot helpers
# ======================================================================================


def sh_degree_rms(coeffs: np.ndarray, L: int) -> np.ndarray:
    """(L + 1,) sqrt of the sum of squared coefficients of each degree l."""
    ls, _, _ = sh_param_indexing(L)
    rms = np.zeros(L + 1, float)
    for l in range(L + 1):
        idx = np.where(ls == l)[0]
        rms[l] = np.sqrt(np.sum(coeffs[idx] ** 2))
    return rms


def plot_degree_spectrum(coeffs: np.ndarray, L: int, title: str = "",
                         ylabel: str = r"$\sqrt{\sum_m (C_{lm}^2 + S_{lm}^2)}$  [-]"):
    """SH degree RMS spectrum (log scale), density look; `title` is not drawn."""
    deg = np.arange(L + 1)
    rms = sh_degree_rms(coeffs, L)
    fig, ax = plt.subplots(figsize=CP.WIDE, layout="constrained")
    CP.spectrum_lines(ax, deg, [(rms, None)])
    CP.order_axis(ax, L + 1, "Degree $l$  [-]")
    ax.set_ylabel(ylabel)
    return fig


def plot_beta_comparison(
    beta_true: np.ndarray, beta_lsq: np.ndarray, beta_mcmc: np.ndarray
):
    """
    True, least-squares and MCMC-median β1, β2 side by side (bars in DARK grey /
    BLUE / VERMILLION, white edges, key above; β̃ = 1 - β1 - β2 is the bulk).
    """
    vals = [np.asarray(v, float) for v in (beta_true, beta_lsq, beta_mcmc)]
    v = np.max(np.abs(np.concatenate(vals)))
    k = int(np.floor(np.log10(v))) if v > 0 else 0
    fig, ax = plt.subplots(figsize=CP.PANEL, layout="constrained")
    x = np.arange(len(vals[0]))
    w = 0.26
    for j, (b, lab, col) in enumerate(zip(vals, ("True", "LSQ", "MCMC Median"),
                                          ("0.45", FIG.BLUE, FIG.VERMILLION))):
        ax.bar(x + (j - 1) * w, b / 10.0**k, w, color=col, edgecolor="w", lw=0.3, zorder=3, label=lab)
    ax.axhline(0.0, color="0.4", lw=0.5, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([r"$\beta_1$", r"$\beta_2$"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylabel(rf"Mass Fraction $\beta$  [$10^{{{k}}}$]" if k else r"Mass Fraction $\beta$  [-]")
    CP.ygrid(ax)
    FIG.legend_above(ax, ncol=3, fontsize=FIG.FS_NOTE, handlelength=1.0)
    return fig


# ======================================================================================
# MAIN
# ======================================================================================

if __name__ == "__main__":
    # ---------------------------
    # Load mesh (EROS)
    # ---------------------------
    vertices, faces = mesh_utility.read_pk_file("meshes/eros.pk")
    vertices, faces = np.asarray(vertices), np.asarray(faces)

    DENSITY = 1.0
    center = vertices.mean(axis=0)
    Rb = bounding_sphere_radius(vertices, center=center)

    # ---------------------------
    # Fit points: spherical shell
    # ---------------------------
    N_FIT = 1500
    points = sample_points_in_spherical_shell(
        N_FIT, 1.0 * Rb, 2.0 * Rb, center=center, seed=1
    )

    # mascon locations
    r1 = np.array([0.35, 0.0, 0.0])
    r2 = np.array([-0.35, 0.0, 0.0])

    # ---------------------------
    # SH setup
    # ---------------------------
    L = 9
    shspec = SHSpec(L=L, R_ref=Rb, center=center)

    # weights for LS coefficient fits (field -> coeffs)
    w_acc_fit = 1.0
    w_pot_fit = 1.0

    # ---------------------------
    # Build baseline coeffs + mascon coefficient signatures
    # ---------------------------
    CS_CD, c1, c2, mu_tot = build_coefficient_signatures(
        vertices,
        faces,
        DENSITY,
        shspec,
        points,
        r1,
        r2,
        parallel=False,
        softening=0.0,
        w_acc_fit=w_acc_fit,
        w_pot_fit=w_pot_fit,
    )

    # ---------------------------
    # (1) FORWARD truth in coefficient space with betas
    # ---------------------------
    beta_true = np.array([0.02, 0.01], float)  # 2% and 1% of total mass
    if not beta_feasible(beta_true):
        raise ValueError("beta_true infeasible; need beta>=0 and beta1+beta2<=1")

    CS_T = forward_truth_coeffs_from_betas(beta_true, mu_tot, CS_CD, c1, c2)
    dCS_obs = CS_T - CS_CD

    """
    CS_T = forward_truth_coeffs_by_refit(
        beta_true=beta_true,
        mu_tot=mu_tot,
        shspec=shspec,
        points=points,
        vertices=vertices,
        faces=faces,
        density=DENSITY,
        r1=r1,
        r2=r2,
        parallel=False,
        softening=0.0,
        w_acc_fit=w_acc_fit,
        w_pot_fit=w_pot_fit,
    )
    dCS_obs = CS_T - CS_CD
    """

    # ---------------------------
    # (2) Covariance on coefficient residuals (1% of CD components)
    # ---------------------------
    Sigma_dCS = build_sigma_from_cd_coeffs(CS_CD, frac=0.01)

    # ---------------------------
    # Add noise to observed Δc_obs (optional, can be commented out)
    # ---------------------------

    rng = np.random.default_rng(123)
    for i in range(len(dCS_obs)):
        noise = rng.normal(scale=np.sqrt(Sigma_dCS[i, i]))
        dCS_obs[i] += noise

    # ---------------------------
    # (3a) INVERSE LSQ in coefficient space
    # ---------------------------
    x0_beta = np.array([0.0, 0.0], float)
    lb = np.array([0.0, 0.0], float)
    ub = np.array([1.0, 1.0], float)

    res_lsq = estimate_betas_from_deltaCS_lsq(
        deltaCS_obs=dCS_obs,
        mu_tot=mu_tot,
        CS_CD=CS_CD,
        c1=c1,
        c2=c2,
        x0_beta=x0_beta,
        bounds_beta=(lb, ub),
        Sigma=Sigma_dCS,
    )
    beta_lsq = res_lsq.x

    def _extract_lsq_cov(res, eps=1e-30):
        """
        Covariance of a least_squares estimate: s^2 (J^T J)^-1, with s^2 the
        residual variance 2 cost / (m - n).
        """
        J = res.jac
        m, n = J.shape
        sigma2 = 2.0 * res.cost / max(m - n, 1)  # residual variance estimate
        JTJ = J.T @ J
        try:
            Cov = sigma2 * np.linalg.inv(JTJ)
        except np.linalg.LinAlgError:
            Cov = sigma2 * np.linalg.pinv(JTJ)
        Cov = 0.5 * (Cov + Cov.T) + eps * np.eye(n)
        return Cov

    def _print_cov_stats(tag, est, Cov, truth, eps=1e-30):
        """Print covariance, 1-sigma, percent sigma, SNR and percent error of an estimate."""
        est = np.asarray(est, float)
        truth = np.asarray(truth, float)
        sig = np.sqrt(np.maximum(np.diag(Cov), 0.0))
        pct_sig = 100.0 * sig / (np.abs(est) + eps)
        snr = est / (sig + eps)
        pct_err = 100.0 * (est - truth) / (np.abs(truth) + eps)
        print(f"\n--- {tag} covariance / sigma / SNR ---")
        print("Cov =\n", Cov)
        print("sigma =", sig)
        print("%sigma =", pct_sig)
        print("SNR   =", snr)
        print("%err  =", pct_err)

    Cov_beta_lsq = _extract_lsq_cov(res_lsq)

    # ---------------------------
    # (3b) INVERSE MCMC in coefficient space
    # ---------------------------
    res_mcmc = estimate_betas_from_deltaCS_mcmc(
        deltaCS_obs=dCS_obs,
        mu_tot=mu_tot,
        CS_CD=CS_CD,
        c1=c1,
        c2=c2,
        x0_beta=beta_lsq,
        bounds_beta=(lb, ub),
        Sigma=Sigma_dCS,
        sigma_like=None,
        nwalkers=48,
        n_burn=1500,
        n_steps=4000,
        thin=10,
        seed=123,
    )
    beta_mcmc = res_mcmc.x
    Cov_beta_mcmc = res_mcmc.cov  # already in your SimpleNamespace

    # ---------------------------
    # Derived: beta_tilde and Δμ
    # ---------------------------
    bt_true = beta_tilde(beta_true)
    bt_lsq = beta_tilde(beta_lsq)
    bt_mcmc = beta_tilde(beta_mcmc)

    dmu_true = beta_true * mu_tot
    dmu_lsq = beta_lsq * mu_tot
    dmu_mcmc = beta_mcmc * mu_tot

    # ---- NEW: propagate covariance to Δμ-space ----
    Cov_dmu_lsq = (mu_tot**2) * Cov_beta_lsq
    Cov_dmu_mcmc = (mu_tot**2) * Cov_beta_mcmc

    # ---------------------------
    # % errors (beta and Δμ)
    # ---------------------------
    eps = 1e-30
    beta_pct_lsq = 100.0 * (beta_lsq - beta_true) / np.maximum(np.abs(beta_true), eps)
    beta_pct_mcmc = 100.0 * (beta_mcmc - beta_true) / np.maximum(np.abs(beta_true), eps)

    dmu_pct_lsq = 100.0 * (dmu_lsq - dmu_true) / np.maximum(np.abs(dmu_true), eps)
    dmu_pct_mcmc = 100.0 * (dmu_mcmc - dmu_true) / np.maximum(np.abs(dmu_true), eps)

    # ==================================================================================
    # PLOTS (ONLY HERE)
    # ==================================================================================
    figs = []
    figs.append(plot_degree_spectrum(CS_CD, L))  # baseline (constant density)
    figs.append(  # observed discrepancy
        plot_degree_spectrum(dCS_obs, L, ylabel=r"$\sqrt{\sum_m (\Delta C_{lm}^2 + \Delta S_{lm}^2)}$  [-]")
    )
    figs.append(  # observed discrepancy relative to the baseline
        plot_degree_spectrum(
            100 * (dCS_obs / CS_CD), L,
            ylabel=r"RMS of $\Delta C_{lm} / C_{lm}$, $\Delta S_{lm} / S_{lm}$  " + CP.PCT,
        )
    )
    figs.append(plot_beta_comparison(beta_true, beta_lsq, beta_mcmc))
    if getattr(res_mcmc, "corner_fig", None) is not None:
        figs.append(res_mcmc.corner_fig)

    # Save the figures in this script's folder
    _os.makedirs(FIG_DIR, exist_ok=True)
    names = ["sh_spectrum_CD", "sh_spectrum_dCS", "sh_spectrum_dCS_relative", "beta_comparison", "corner"]
    for name, fig in zip(names, figs):
        CP.finish(fig, f"{name}.pdf")

    # ---------------------------
    # Summary prints
    # ---------------------------
    print("\n=== mu_tot (magnitude) ===", mu_tot)

    print("\n=== TRUE beta ===", beta_true, " beta_tilde =", bt_true)
    print("=== LSQ  beta ===", beta_lsq, " beta_tilde =", bt_lsq)
    print("=== MCMC beta ===", beta_mcmc, " beta_tilde =", bt_mcmc)

    print("\n=== TRUE Δμ ===", dmu_true)
    print("=== LSQ  Δμ ===", dmu_lsq)
    print("=== MCMC Δμ ===", dmu_mcmc)

    print("\n=== % ERROR beta (LSQ)  ===", beta_pct_lsq)
    print("=== % ERROR beta (MCMC) ===", beta_pct_mcmc)
    print("=== % ERROR Δμ  (LSQ)  ===", dmu_pct_lsq)
    print("=== % ERROR Δμ  (MCMC) ===", dmu_pct_mcmc)

    print("\nLSQ cost  =", res_lsq.cost)
    print("MCMC cost =", res_mcmc.cost, "(MAP sample)")
    print(
        "MCMC sigma_like (None if using Sigma) =", getattr(res_mcmc, "sigma_like", None)
    )

    _print_cov_stats("LSQ (beta)", beta_lsq, Cov_beta_lsq, beta_true)
    _print_cov_stats("MCMC (beta)", beta_mcmc, Cov_beta_mcmc, beta_true)

    _print_cov_stats("LSQ (Δμ)", dmu_lsq, Cov_dmu_lsq, dmu_true)
    _print_cov_stats("MCMC (Δμ)", dmu_mcmc, Cov_dmu_mcmc, dmu_true)

    # plt.show()
