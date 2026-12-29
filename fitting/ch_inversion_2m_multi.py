"""
Two mascons with mass conservation, seen by several CH cylinders (the CH counterpart
of ch_inversion_2m_compare.py): mass fractions (beta1, beta2) estimated from
differences of the cylinders' CH coefficients.  Figures go to
figures/ch_inversion_2m_multi/.

Set-up (mirror of the spherical-harmonics version):
1) Optimization variables are NOT Δμ, but β1, β2 (mass fractions):
      Δμ1 = β1 * μ_tot
      Δμ2 = β2 * μ_tot
      β̃  = 1 - (β1 + β2)   (baseline scale)

   Constraints (hard):
      β1 >= 0, β2 >= 0, β1+β2 <= 1

2) Residuals are not in physical space (fields) but in COEFFICIENT SPACE:
      Δc_obs,i = c_T,i  - c_CD,i     (for each cylinder i)
   Model:
      c_T,i(β) = β̃ c_CD,i + Δμ1 c1_i + Δμ2 c2_i
   Therefore
      Δc_model,i(β) = c_T,i(β) - c_CD,i
                    = (β̃-1)c_CD,i + Δμ1 c1_i + Δμ2 c2_i
                    = -(β1+β2)c_CD,i + (β1 μ_tot)c1_i + (β2 μ_tot)c2_i

   Stack across cylinders:
      r(β) = stack_i( W_i^{1/2} (Δc_model,i(β) - Δc_obs,i) )

Pipeline:
A) Per cylinder i:
   - sample points_i in cylinder_i
   - evaluate baseline poly at density ρ0 -> (pot_poly_i, acc_poly_i)
   - fit baseline cylindrical coeffs: c_CD,i  (LS on [cyl_acc + pot])
   - compute μ_tot once (robust magnitude estimate from poly potential)

   - compute unit-mascon signatures in coeff-space:
        c1_i: fit coeffs to mascon field at r1 with μ=1
        c2_i: fit coeffs to mascon field at r2 with μ=1
     so that coeffs from mascon j with Δμ are:  Δμ * c_j,i

B) Forward truth (in coeff space):
   pick beta_true -> Δμ_true -> build:
        c_T,i = β̃ c_CD,i + Δμ1 c1_i + Δμ2 c2_i
   define observed coefficient residuals:
        Δc_obs,i = c_T,i - c_CD,i

C) Inverse:
   LSQ + MCMC on β = [β1,β2] using coefficient-space residuals.

Dependencies:
  numpy, scipy, matplotlib, emcee, polyhedral_gravity,
  mesh_utility, ch_raw (common/), and ch_inversion_2m (this folder; imported with *
  for CylinderSpec, generate_points_in_cylinder, cart_to_cyl_acc, eval_poly_gravity,
  mascon_potential_acc, plot_rms_spectrum, plot_shape_and_mascons_matplotlib,
  plot_mu_comparison).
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
from typing import Tuple, Optional, List, Dict
from scipy.optimize import least_squares

import mesh_utility
import ch_raw as CH  # shared CH model

from ch_inversion_2m import *  # noqa: F403, F401
import ch_plots as CP  # shared CH figures (house look of the density scripts)

FIG_DIR = "figures/ch_inversion_2m_multi"  # this script's figures


# TODO: let's add realistic noise on coefficient to simulate OD. You can sample them from their covariance for instance
# or you can put something on the design matrix to simulate correlated and colored noise and re-fit.

# TODO: What’s smallest masss? Interest results is that at 0.002/0.001 the SPH breaks and the other doesnt

# TODO: I believe might be better to use it together with SPH and to demonstrate that with CH you can achieve higher accuracy on
# mascons estimation. Do a MC moving mascons around and see how small mascons you can estimate with/without CH!


# ======================================================================================
# Poly gravity evaluation (baseline constant-density poly) + mu_tot estimate
# ======================================================================================


def estimate_mu_tot_from_poly(
    pot_poly: np.ndarray, points: np.ndarray, center: np.ndarray
) -> float:
    """
    Robust magnitude estimate that DOES NOT care about sign convention:
        |U| ~ μ/r  =>  μ ~ median(|U| * r)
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
    Redistribution constraints:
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
# Cylindrical fit wrappers (field -> coeffs) for your utilities
# ======================================================================================


def fit_cyl_coeffs_from_field(
    spec: "CylinderSpec",
    points: np.ndarray,
    pot: np.ndarray,
    acc_cart: np.ndarray,
    n_n: int,
    n_m: int,
    enforce_B0n_flag: bool = True,
) -> np.ndarray:
    """
    Fit cylindrical-harmonics coeffs by linear LS stacking (cyl_acc + pot).
    """
    cyl_acc = CH.cart_to_cyl_acc(spec, points, acc_cart)  # body-frame Cartesian -> cylindrical
    return CH.fit_acc_pot(spec, points, cyl_acc, pot, n_n, n_m, enforce_b0n=enforce_B0n_flag)


# ======================================================================================
# Build per-cylinder coefficient signatures (baseline + unit mascons)
# ======================================================================================


def build_cylinder_signatures(
    vertices,
    faces,
    density: float,
    center: np.ndarray,
    specs: List["CylinderSpec"],
    points_list: List[np.ndarray],
    n_n: int,
    n_m: int,
    r1: np.ndarray,
    r2: np.ndarray,
    parallel: bool = False,
    softening: float = 0.0,
    enforce_B0n_flag: bool = True,
) -> Dict:
    """
    For each cylinder i, compute:
      cCD_i : coeffs fit to baseline poly field
      c1_i  : coeffs fit to unit mascon at r1 (mu=1)
      c2_i  : coeffs fit to unit mascon at r2 (mu=1)

    Also compute mu_tot once from baseline poly (robust magnitude), using all cylinders' samples.
    """
    assert len(specs) == len(points_list)

    cCD_list = []
    c1_list = []
    c2_list = []
    mu_est_list = []

    for spec, pts in zip(specs, points_list):
        pot_poly, acc_poly = eval_poly_gravity(
            vertices, faces, density, pts, parallel=parallel
        )

        cCD = fit_cyl_coeffs_from_field(
            spec, pts, pot_poly, acc_poly, n_n, n_m, enforce_B0n_flag=enforce_B0n_flag
        )
        cCD_list.append(cCD)

        mu_est_list.append(estimate_mu_tot_from_poly(pot_poly, pts, center=center))

        pot1u, acc1u = mascon_potential_acc(pts, r1, mu=1.0, softening=softening)
        pot2u, acc2u = mascon_potential_acc(pts, r2, mu=1.0, softening=softening)

        c1_list.append(
            fit_cyl_coeffs_from_field(
                spec, pts, pot1u, acc1u, n_n, n_m, enforce_B0n_flag=enforce_B0n_flag
            )
        )
        c2_list.append(
            fit_cyl_coeffs_from_field(
                spec, pts, pot2u, acc2u, n_n, n_m, enforce_B0n_flag=enforce_B0n_flag
            )
        )

    mu_tot = float(np.median(np.asarray(mu_est_list)))
    if not np.isfinite(mu_tot) or mu_tot <= 0.0:
        raise ValueError(f"Invalid mu_tot from cylinder estimates: {mu_tot}")

    return dict(mu_tot=mu_tot, cCD_list=cCD_list, c1_list=c1_list, c2_list=c2_list)


# ======================================================================================
# Forward truth in coefficient space (per cylinder), and observed Δc_obs
# ======================================================================================


def forward_truth_coeffs_by_refit_multi(
    beta_true: np.ndarray,
    mu_tot: float,
    specs: List["CylinderSpec"],
    points_list: List[np.ndarray],
    vertices,
    faces,
    density: float,
    center: np.ndarray,
    n_n: int,
    n_m: int,
    r1: np.ndarray,
    r2: np.ndarray,
    parallel: bool = False,
    softening: float = 0.0,
    enforce_B0n_flag: bool = True,
):
    """
    Build truth coefficients by *actually evaluating the truth field* and refitting.
    This introduces truncation/model-mismatch realism.
    """
    beta_true = np.asarray(beta_true, float)
    if not beta_feasible(beta_true):
        raise ValueError(f"beta_true infeasible: {beta_true}")

    bt = beta_tilde(beta_true)
    dmu1 = beta_true[0] * mu_tot
    dmu2 = beta_true[1] * mu_tot

    cT_list = []
    for spec, pts in zip(specs, points_list):
        # baseline poly field
        pot_poly, acc_poly = eval_poly_gravity(
            vertices, faces, density, pts, parallel=parallel
        )

        # mascon fields
        pot1, acc1 = mascon_potential_acc(pts, r1, mu=dmu1, softening=softening)
        pot2, acc2 = mascon_potential_acc(pts, r2, mu=dmu2, softening=softening)

        # truth field
        pot_T = bt * pot_poly + pot1 + pot2
        acc_T = bt * acc_poly + acc1 + acc2

        # refit coefficients from truth field
        cT = fit_cyl_coeffs_from_field(
            spec, pts, pot_T, acc_T, n_n, n_m, enforce_B0n_flag=enforce_B0n_flag
        )
        cT_list.append(cT)

    return cT_list


def forward_truth_coeffs_from_betas_multi(
    beta_true: np.ndarray,
    mu_tot: float,
    cCD_list: List[np.ndarray],
    c1_list: List[np.ndarray],
    c2_list: List[np.ndarray],
) -> List[np.ndarray]:
    """Truth coefficients of every cylinder: c_T,i = beta~ c_CD,i + Δμ1 c1_i + Δμ2 c2_i."""
    beta_true = np.asarray(beta_true, float)
    if not beta_feasible(beta_true):
        raise ValueError(f"beta_true infeasible: {beta_true}")

    bt = beta_tilde(beta_true)
    dmu1 = beta_true[0] * mu_tot
    dmu2 = beta_true[1] * mu_tot

    cT_list = []
    for cCD, c1, c2 in zip(cCD_list, c1_list, c2_list):
        cT_list.append(bt * cCD + dmu1 * c1 + dmu2 * c2)
    return cT_list


def delta_coeffs_obs_multi(
    cT_list: List[np.ndarray], cCD_list: List[np.ndarray]
) -> List[np.ndarray]:
    """Observed coefficient discrepancies Δc_obs,i = c_T,i - c_CD,i."""
    return [
        np.asarray(cT, float) - np.asarray(cCD, float)
        for cT, cCD in zip(cT_list, cCD_list)
    ]


def delta_coeffs_model_multi(
    beta: np.ndarray,
    mu_tot: float,
    cCD_list: List[np.ndarray],
    c1_list: List[np.ndarray],
    c2_list: List[np.ndarray],
) -> List[np.ndarray]:
    """
    Δc_model,i(β) = -(β1+β2)cCD_i + (β1 μ_tot)c1_i + (β2 μ_tot)c2_i
    """
    beta = np.asarray(beta, float)
    out = []
    for cCD, c1, c2 in zip(cCD_list, c1_list, c2_list):
        out.append(
            (-(beta[0] + beta[1]) * cCD)
            + (beta[0] * mu_tot) * c1
            + (beta[1] * mu_tot) * c2
        )
    return out


def stack_coeffs_multi(dclist: List[np.ndarray]) -> np.ndarray:
    """One vector of the per-cylinder coefficient vectors, in cylinder order."""
    return np.hstack([dc.ravel(order="C") for dc in dclist])


# ======================================================================================
# Covariance builder (1% of CD coeff components) for STACKED cylinders
# ======================================================================================


def build_sigma_from_cd_coeffs_multi(
    cCD_list: List[np.ndarray], frac: float = 0.01
) -> np.ndarray:
    """
    Sigma = diag( (frac * max(|cCD_k|, floor))^2 ) over the STACKED coefficient vector.
    Floor prevents zeros from giving zero-variance.
    """
    cd_stack = stack_coeffs_multi(cCD_list)
    floor = frac * (np.median(np.abs(cd_stack)) + 1e-30)
    sig = frac * np.maximum(np.abs(cd_stack), floor)
    return np.diag(sig * sig)


# ======================================================================================
# Inverse in coefficient space: LSQ + MCMC
# ======================================================================================


def estimate_betas_lsq_multi_coeffspace(
    dc_obs_list: List[np.ndarray],
    mu_tot: float,
    cCD_list: List[np.ndarray],
    c1_list: List[np.ndarray],
    c2_list: List[np.ndarray],
    x0_beta: np.ndarray,
    bounds_beta: Tuple[np.ndarray, np.ndarray],
    Sigma: Optional[np.ndarray] = None,
):
    """
    Solve min || L^{-1} (Δc_model(beta) - Δc_obs) ||^2 with stacked cylinders.
    Sigma is covariance of stacked Δc (MxM).
    """
    y = stack_coeffs_multi(dc_obs_list)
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
        """Whitened stacked residual Δc_model(β) - Δc_obs (1e6 outside the bounds or the feasible set)."""
        beta = np.asarray(beta, float)
        if (np.any(beta < lb) or np.any(beta > ub)) or (not beta_feasible(beta)):
            return 1e6 * np.ones_like(y)
        dc_model_list = delta_coeffs_model_multi(
            beta, mu_tot, cCD_list, c1_list, c2_list
        )
        r = stack_coeffs_multi(dc_model_list) - y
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


''''
from types import SimpleNamespace
import numpy as np
from typing import List, Tuple, Optional


def estimate_betas_lsq_multi_coeffspace2(
    dc_obs_list: List[np.ndarray],
    mu_tot: float,
    cCD_list: List[np.ndarray],
    c1_list: List[np.ndarray],
    c2_list: List[np.ndarray],
    x0_beta: np.ndarray,
    bounds_beta: Tuple[np.ndarray, np.ndarray],
    Sigma: Optional[np.ndarray] = None,
):
    """
    PURE (whitened) linear least squares, same signature as before.

    Builds stacked linear model:
        y = stack_i(Δc_obs,i)
        H = [h1 h2]
          h1 = stack_i(-cCD_i + mu_tot*c1_i)
          h2 = stack_i(-cCD_i + mu_tot*c2_i)

    Solves:
        min || L^{-1}(H beta - y) ||^2   if Sigma given (Sigma = L L^T)
        min || H beta - y ||^2          otherwise

    Returns an object that mimics scipy.optimize.least_squares output fields:
        x, cost, fun, jac, success, message, nfev
    """
    # Stack observations
    y = stack_coeffs_multi(dc_obs_list)

    # Build design matrix H (M x 2)
    h1_list = [(-cCD + mu_tot * c1) for (cCD, c1) in zip(cCD_list, c1_list)]
    h2_list = [(-cCD + mu_tot * c2) for (cCD, c2) in zip(cCD_list, c2_list)]
    h1 = stack_coeffs_multi(h1_list)
    h2 = stack_coeffs_multi(h2_list)
    H = np.column_stack([h1, h2])

    # Whitening
    if Sigma is None:
        A = H
        b = y
    else:
        Sigma = np.asarray(Sigma, float)
        L = np.linalg.cholesky(Sigma + 1e-30 * np.eye(Sigma.shape[0]))
        # avoid explicit inverse
        A = np.linalg.solve(L, H)
        b = np.linalg.solve(L, y)

    # Solve linear LS
    beta_hat, *_ = np.linalg.lstsq(A, b, rcond=None)

    # Residuals in whitened space (like least_squares would return)
    r = A @ beta_hat - b
    cost = 0.5 * float(r @ r)

    # "jac" consistent with residual definition r(beta)=A beta - b
    jac = A

    return SimpleNamespace(
        x=beta_hat,
        cost=cost,
        fun=r,
        jac=jac,
        success=True,
        message="Solved by explicit (whitened) linear least squares.",
        nfev=1,
    )
'''


def estimate_betas_mcmc_multi_coeffspace(
    dc_obs_list: List[np.ndarray],
    mu_tot: float,
    cCD_list: List[np.ndarray],
    c1_list: List[np.ndarray],
    c2_list: List[np.ndarray],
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
    MCMC (emcee) estimate of β1, β2 from the stacked coefficient discrepancies.

    Flat prior inside the bounds and on the feasible set (beta_feasible); Gaussian
    likelihood with covariance Sigma, or of width sigma_like (default 1% of the data
    RMS) when Sigma is None.  nwalkers walkers around x0_beta, n_burn burn-in steps,
    then n_steps kept, thinned by `thin`.  Returns a SimpleNamespace like
    estimate_betas_lsq_multi_coeffspace's result plus the samples and the sampler.
    """
    from types import SimpleNamespace

    try:
        import emcee
    except Exception as e:
        raise ImportError("emcee is required: pip install emcee") from e


    y = stack_coeffs_multi(dc_obs_list)
    lb, ub = np.asarray(bounds_beta[0], float), np.asarray(bounds_beta[1], float)

    if Sigma is not None:
        L = np.linalg.cholesky(Sigma + 1e-30 * np.eye(Sigma.shape[0]))
        Linv = np.linalg.inv(L)

        def quad(res):
            """Squared Mahalanobis norm of the residual under the likelihood covariance."""
            z = Linv @ res
            return float(np.dot(z, z))

        sigma_like_used = None
    else:
        if sigma_like is None:
            y_rms = np.sqrt(np.mean(y**2)) + 1e-30
            sigma_like = 0.01 * y_rms
        inv_sigma2 = 1.0 / (sigma_like**2)

        def quad(res):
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
        dc_model_list = delta_coeffs_model_multi(
            beta, mu_tot, cCD_list, c1_list, c2_list
        )
        r = stack_coeffs_multi(dc_model_list) - y
        return lp - 0.5 * quad(r)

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
    r_map = (
        stack_coeffs_multi(
            delta_coeffs_model_multi(beta_map, mu_tot, cCD_list, c1_list, c2_list)
        )
        - y
    )
    cost_hat = 0.5 * float(np.sum(r_map**2))

    # corner plot in the house look (common/ch_plots.py), not the `corner` package's
    corner_fig = CP.corner_plot(samples, [r"\beta_1", r"\beta_2"], unit="")

    return SimpleNamespace(
        x=beta_hat,
        cov=cov_hat,
        cost=cost_hat,
        success=True,
        message="MCMC posterior median estimate (beta1,beta2) using BOTH cylinders in coefficient space",
        samples=samples,
        log_prob=logp,
        sampler=sampler,
        corner_fig=corner_fig,
        sigma_like=sigma_like_used,
        beta_map=beta_map,
        mu_tot=mu_tot,
    )


# ======================================================================================
# Additional Plots
# ======================================================================================


def plot_rms_spectrum_six_on_one(
    coeffs_list,
    n_n: int,
    n_m: int,
    labels=None,
    title: str = "",
    xlabel: str = "Order $m$  [-]",
    ylabel: str = r"$\sqrt{\sum_n (\mathscr{A}_{mn}^2 + \mathscr{B}_{mn}^2)}$  [-]",
    savepath: str | None = None,
):
    """
    The RMS-per-order spectra of six cylinders on one axes, density look (title not
    drawn).  coeffs_list: six coefficient vectors; labels: six names (optional);
    savepath: file name in CP.OUTDIR, or None.
    """
    coeffs_list = list(coeffs_list)
    if len(coeffs_list) != 6:
        raise ValueError(f"Expected 6 coefficient arrays, got {len(coeffs_list)}")
    if labels is None:
        labels = [f"Cylinder {i + 1}" for i in range(6)]
    if len(labels) != 6:
        raise ValueError(f"Expected 6 labels, got {len(labels)}")

    fig, ax = plt.subplots(figsize=CP.WIDE, layout="constrained")
    CP.spectrum_lines(ax, np.arange(n_m),
                      [(rms_spectrum_by_order(c, n_n, n_m), lab) for c, lab in zip(coeffs_list, labels)],
                      ms=3.0)
    CP.order_axis(ax, n_m, xlabel)
    ax.set_ylabel(ylabel)
    FIG.legend_above(ax, ncol=3, fontsize=FIG.FS_NOTE)
    if savepath is not None:
        CP.finish(fig, _os.path.basename(savepath))
    return fig, ax


# ======================================================================================
# MAIN (example)
# ======================================================================================

if __name__ == "__main__":
    # ---------------------------
    # Load mesh (EROS)
    # ---------------------------
    vertices, faces = mesh_utility.read_pk_file("meshes/eros.pk")
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    DENSITY = 1.0
    center = vertices.mean(axis=0)

    # ---------------------------
    # Define TWO cylinders
    # ---------------------------
    spec1 = CylinderSpec(  # noqa: F405
        center=np.array([0.0, 0.0, 0.28]),
        radius=0.10,
        height=0.50,
        rotation=np.eye(3),
        alpha=100.0,
    )
    spec2 = CylinderSpec(  # noqa: F405
        center=np.array([-0.1, -0.28, 0]),
        radius=0.10,
        height=0.50,
        rotation=np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
        alpha=100.0,
    )
    spec3 = CylinderSpec(  # noqa: F405
        center=np.array([-0.76, 0, 0]),
        radius=0.10,
        height=0.50,
        rotation=np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
        alpha=100.0,
    )
    spec4 = CylinderSpec(
        center=np.array([0.00, 0.00, -0.29]),
        radius=0.10,
        height=0.50,
        rotation=np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
        alpha=100.0,
    )
    spec5 = CylinderSpec(
        center=np.array([0.00, 0.24, 0.00]),
        radius=0.10,
        height=0.50,
        rotation=np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]),
        alpha=100.0,
    )
    spec6 = CylinderSpec(
        center=np.array([0.79, 0.00, 0.00]),
        radius=0.10,
        height=0.50,
        rotation=np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]),
        alpha=100.0,
    )
    specs = [spec1, spec2, spec3, spec4, spec5, spec6]

    points_list = [
        generate_points_in_cylinder(spec1, 1500, seed=1),  # noqa: F405
        generate_points_in_cylinder(spec2, 1500, seed=1),  # noqa: F405
        generate_points_in_cylinder(spec3, 1500, seed=1),  # noqa: F405
        generate_points_in_cylinder(spec4, 1500, seed=1),  # noqa: F405
        generate_points_in_cylinder(spec5, 1500, seed=1),  # noqa: F405
        generate_points_in_cylinder(spec6, 1500, seed=1),  # noqa: F405
    ]

    n_n, n_m = 5, 5

    r1 = np.array([0.35, 0.0, 0.0])
    r2 = np.array([-0.35, 0.0, 0.0])

    # ---------------------------
    # Build signatures (baseline + unit mascons) for BOTH cylinders
    # ---------------------------
    sig = build_cylinder_signatures(
        vertices=vertices,
        faces=faces,
        density=DENSITY,
        center=center,
        specs=specs,
        points_list=points_list,
        n_n=n_n,
        n_m=n_m,
        r1=r1,
        r2=r2,
        parallel=False,
        softening=0.0,
        enforce_B0n_flag=True,
    )
    mu_tot = sig["mu_tot"]
    cCD_list = sig["cCD_list"]
    c1_list = sig["c1_list"]
    c2_list = sig["c2_list"]

    # ---------------------------
    # FORWARD truth in coefficient space
    # ---------------------------
    beta_true = np.array([0.002, 0.001], float)
    cT_list = forward_truth_coeffs_from_betas_multi(
        beta_true, mu_tot, cCD_list, c1_list, c2_list
    )
    dc_obs_list = delta_coeffs_obs_multi(cT_list, cCD_list)

    """
    cT_list = forward_truth_coeffs_by_refit_multi(
        beta_true=beta_true,
        mu_tot=mu_tot,
        specs=specs,
        points_list=points_list,
        vertices=vertices,
        faces=faces,
        density=DENSITY,
        center=center,
        n_n=n_n,
        n_m=n_m,
        r1=r1,
        r2=r2,
        parallel=False,
        softening=0.0,
        enforce_B0n_flag=True,
    )
    dc_obs_list = delta_coeffs_obs_multi(cT_list, cCD_list)
    """

    # ---------------------------
    # Covariance on coefficient residuals (1% of CD components) — STACKED
    # ---------------------------
    Sigma = build_sigma_from_cd_coeffs_multi(cCD_list, frac=0.01)

    # ---------------------------
    # Add noise to observed Δc_obs (optional, can be commented out)
    # ---------------------------

    shapes = [dc.shape for dc in dc_obs_list]
    sizes = [dc.size for dc in dc_obs_list]
    d = np.concatenate([dc.ravel() for dc in dc_obs_list])
    m = (d != 0.0).astype(
        d.dtype
    )  # mask: don't add noise where coefficients are exactly zero
    rng = np.random.default_rng(123)
    n = rng.multivariate_normal(mean=np.zeros(d.size), cov=Sigma)
    d_noisy = d + n * m
    dc_obs_list_noisy = []
    k = 0
    for shp, ni in zip(shapes, sizes):
        dc_obs_list_noisy.append(d_noisy[k : k + ni].reshape(shp))
        k += ni
    dc_obs_list = dc_obs_list_noisy

    # ---------------------------
    # INVERSE LSQ (beta)
    # ---------------------------
    x0_beta = np.array([0.0, 0.0], float)
    lb = np.array([0.0, 0.0], float)
    ub = np.array([1.0, 1.0], float)

    res_lsq = estimate_betas_lsq_multi_coeffspace(
        dc_obs_list=dc_obs_list,
        mu_tot=mu_tot,
        cCD_list=cCD_list,
        c1_list=c1_list,
        c2_list=c2_list,
        x0_beta=x0_beta,
        bounds_beta=(lb, ub),
        Sigma=Sigma,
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
    # INVERSE MCMC (beta)
    # ---------------------------
    res_mcmc = estimate_betas_mcmc_multi_coeffspace(
        dc_obs_list=dc_obs_list,
        mu_tot=mu_tot,
        cCD_list=cCD_list,
        c1_list=c1_list,
        c2_list=c2_list,
        x0_beta=beta_lsq,
        bounds_beta=(lb, ub),
        Sigma=Sigma,
        sigma_like=None,
        nwalkers=48,
        n_burn=1500,
        n_steps=4000,
        thin=10,
        seed=123,
    )
    beta_mcmc = res_mcmc.x
    Cov_beta_mcmc = res_mcmc.cov  # already returned

    # ---------------------------
    # Derived quantities + % errors
    # ---------------------------
    bt_true = beta_tilde(beta_true)
    bt_lsq = beta_tilde(beta_lsq)
    bt_mcmc = beta_tilde(beta_mcmc)

    dmu_true = beta_true * mu_tot
    dmu_lsq = beta_lsq * mu_tot
    dmu_mcmc = beta_mcmc * mu_tot

    # propagate covariance to Δμ-space
    Cov_dmu_lsq = (mu_tot**2) * Cov_beta_lsq
    Cov_dmu_mcmc = (mu_tot**2) * Cov_beta_mcmc

    eps = 1e-30
    beta_pct_lsq = 100.0 * (beta_lsq - beta_true) / np.maximum(np.abs(beta_true), eps)
    beta_pct_mcmc = 100.0 * (beta_mcmc - beta_true) / np.maximum(np.abs(beta_true), eps)

    dmu_pct_lsq = 100.0 * (dmu_lsq - dmu_true) / np.maximum(np.abs(dmu_true), eps)
    dmu_pct_mcmc = 100.0 * (dmu_mcmc - dmu_true) / np.maximum(np.abs(dmu_true), eps)

    # ---------------------------
    # PLOTS (ONLY AT END)
    # ---------------------------
    # (name, figure) pairs; the file names are the ones the titled figures had
    CP.OUTDIR = FIG_DIR
    figs = []
    for i, (cCD, dc_obs) in enumerate(zip(cCD_list, dc_obs_list)):
        figs.append((f"cylinder_{i + 1}_baseline_coeff_spectrum", plot_rms_spectrum(cCD, n_n, n_m)))
        figs.append((
            f"cylinder_{i + 1}_relative_coeff_spectrum",
            plot_rms_spectrum(
                100 * (dc_obs / (cCD + 1e-14)), n_n, n_m,
                ylabel=r"RMS of $\Delta\mathscr{A}_{mn} / \mathscr{A}_{mn}$, "
                       r"$\Delta\mathscr{B}_{mn} / \mathscr{B}_{mn}$  " + CP.PCT,
            ),
        ))
        figs.append((
            f"cylinder_{i + 1}_absolute_coeff_spectrum",
            plot_rms_spectrum(
                dc_obs, n_n, n_m,
                ylabel=r"$\sqrt{\sum_n (\Delta\mathscr{A}_{mn}^2 + \Delta\mathscr{B}_{mn}^2)}$  [-]",
            ),
        ))
        # plot_rms_spectrum_six_on_one(cCD_list, n_n, n_m,
        #     labels=[f"Cylinder {i+1} (CD)" for i in range(6)],
        #     savepath="spectrum_baseline_6cyl.pdf")

    mascons = np.vstack([r1.reshape(1, 3), r2.reshape(1, 3)])
    fig_shape, _ = plot_shape_and_mascons_matplotlib(  # noqa: F405
        vertices, faces, mascons, face_alpha=0.35,
    )
    figs.append(("eros_shape_fixed_mascons", fig_shape))
    figs.append((
        "mascon_anomaly_recovery",
        plot_mu_comparison(mu_true=dmu_true, mu_lsq=dmu_lsq, mu_mcmc=dmu_mcmc),  # noqa: F405
    ))
    if getattr(res_mcmc, "corner_fig", None) is not None:
        figs.append(("corner", res_mcmc.corner_fig))

    # Save the figures in this script's folder, numbered
    _os.makedirs(FIG_DIR, exist_ok=True)
    for i_fig, (name, fig) in enumerate(figs):
        save_figure(fig, f"{i_fig:02d}_{name}")  # noqa: F405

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
    print("MCMC cost =", res_mcmc.cost)
    print(
        "MCMC sigma_like (None if using Sigma) =", getattr(res_mcmc, "sigma_like", None)
    )

    _print_cov_stats("LSQ (beta)", beta_lsq, Cov_beta_lsq, beta_true)
    _print_cov_stats("MCMC (beta)", beta_mcmc, Cov_beta_mcmc, beta_true)
    _print_cov_stats("LSQ (Δμ)", dmu_lsq, Cov_dmu_lsq, dmu_true)
    _print_cov_stats("MCMC (Δμ)", dmu_mcmc, Cov_dmu_mcmc, dmu_true)

    # plt.show()
