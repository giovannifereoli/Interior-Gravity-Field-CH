"""
Two mascon anomalies under a TAG-like cylinder: forward CH fit, then inversion.

Forward: the field of the constant-density Eros polyhedron plus two point-mass
anomalies (Δmu1, Δmu2 at fixed, known positions) is sampled in a cylinder and
fitted with the raw CH model (common/ch_raw.py).  Inverse: from the CH
coefficients and the known polyhedron, estimate only Δmu1, Δmu2 (positions
fixed, which removes most correlations and label switching), by bounded least
squares and by MCMC (emcee).  Figures go to figures/ch_inversion_2m/.

Interpretation: the polyhedron has a known constant density; the mascons are the
additional mass anomaly (Δmu = G Δm) relative to it.

ch_inversion_2m_multi.py imports this module (from ch_inversion_2m import *).
"""

import numpy as np
from typing import Tuple, Optional

import matplotlib.pyplot as plt
import os as _os, sys as _sys  # shared modules live in <repo>/common
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "common"))
if __name__ == "__main__" and _os.path.isdir(_os.path.join(_ROOT, "common")):
    _os.chdir(_ROOT)  # data paths are relative to the repo root (not in a copy run elsewhere)
import figstyle as FIG  # noqa: E402  shared figure style (MCMC journal look)
from scipy.optimize import least_squares

import mesh_utility
import ch_raw as CH  # shared CH model
import ch_plots as CP  # shared CH figures (house look of the density scripts)

FIG_DIR = "figures/ch_inversion_2m"  # this script's figures


# ======================================================================================
# Cylinder spec + sampling + coordinate transforms
# ======================================================================================


# The CH model, sampling, frames and polyhedron live in common/ch_raw.py; the names
# below are the ones this script (and ch_inversion_2m_multi.py, which imports it) use.
CylinderSpec = CH.Cylinder  # center, radius, height, rotation (local = (p - c) @ R.T), alpha
cart_to_cyl_acc = CH.cart_to_cyl_acc  # (spec, points, acc_cart) -> (a_rho, a_phi, a_z)
mascon_potential_acc = CH.mascon_potential_acc  # (points, r_m, mu, softening) -> V, a
prepare_linear_system_for_cyl_acc = CH.acc_system  # (spec, points, cyl_acc, n_n, n_m) -> A, b
prepare_linear_system_for_cyl_pot = CH.pot_system  # (spec, points, pot, n_n, n_m) -> A, b
zero_B0n = CH.zero_b0n  # (coeffs, n_n): B_0n = 0 in place
eval_poly_gravity = CH.eval_polyhedron  # (vertices, faces, density, points) -> pot, acc


def generate_points_in_cylinder(spec: CylinderSpec, num_points: int, seed: int = 1) -> np.ndarray:
    """Uniform points in the cylinder volume (np.random.default_rng(seed))."""
    return CH.sample_points(spec, num_points, seed=seed, legacy_rng=False)


# ======================================================================================
# Point-mass mascon model
# ======================================================================================


# ======================================================================================
# Cylindrical basis: linear systems + forward eval from coeffs
# ======================================================================================


def cyl_acc_from_coeffs(
    spec: CylinderSpec, points: np.ndarray, coeffs: np.ndarray, n_n: int, n_m: int
) -> np.ndarray:
    """(N, 3) cylindrical acceleration (a_rho, a_phi, a_z) of the CH model `coeffs`."""
    A_acc, _ = prepare_linear_system_for_cyl_acc(
        spec, points, np.zeros((points.shape[0], 3)), n_n, n_m
    )
    pred = A_acc @ coeffs
    return pred.reshape((-1, 3), order="C")


def cyl_pot_from_coeffs(
    spec: CylinderSpec, points: np.ndarray, coeffs: np.ndarray, n_n: int, n_m: int
) -> np.ndarray:
    """(N,) potential of the CH model `coeffs`."""
    A_pot, _ = prepare_linear_system_for_cyl_pot(
        spec, points, np.zeros(points.shape[0]), n_n, n_m
    )
    return A_pot @ coeffs


# ======================================================================================
# Poly gravity evaluation
# ======================================================================================


# ======================================================================================
# (1) FORWARD: poly + TWO fixed-position mascons -> fit cylinder coeffs (LS)
# ======================================================================================


def fit_cylinder_for_poly_plus_2fixedmascons(
    vertices,
    faces,
    density: float,
    spec: CylinderSpec,
    points: np.ndarray,
    n_n: int,
    n_m: int,
    r1: np.ndarray,
    r2: np.ndarray,
    mu1: float,
    mu2: float,
    parallel: bool = False,
    enforce_B0n_flag: bool = True,
    softening: float = 0.0,
):
    """
    Forward problem: CH coefficients of the polyhedron plus two mascon anomalies.

    Args:
        vertices, faces, density: constant-density shape model.
        spec, points: cylinder and its sample points.
        n_n, n_m: truncation.
        r1, r2: (3,) mascon positions.  mu1, mu2: their Δmu.
        parallel: polyhedral evaluation in parallel.
        enforce_B0n_flag: zero B_0n after the fit.
        softening: mascon softening length.

    Returns:
        dict: coeffs, the polyhedral and total potential/acceleration at the points,
        mu_true, r1, r2.
    """
    # poly (constant density)
    pot_poly, acc_poly = eval_poly_gravity(
        vertices, faces, density, points, parallel=parallel
    )

    # mascon anomalies (Δmu wrt constant-density poly)
    pot1, acc1 = mascon_potential_acc(points, r1, mu1, softening=softening)
    pot2, acc2 = mascon_potential_acc(points, r2, mu2, softening=softening)

    pot_tot = pot_poly + pot1 + pot2
    acc_tot = acc_poly + acc1 + acc2

    cyl_acc_tot = cart_to_cyl_acc(spec, points, acc_tot)

    A_acc, b_acc = prepare_linear_system_for_cyl_acc(
        spec, points, cyl_acc_tot, n_n, n_m
    )
    A_pot, b_pot = prepare_linear_system_for_cyl_pot(spec, points, pot_tot, n_n, n_m)

    aug_A = np.vstack([A_acc, A_pot])
    aug_b = np.hstack([b_acc, b_pot])

    coeffs, *_ = np.linalg.lstsq(aug_A, aug_b, rcond=None)
    if enforce_B0n_flag:
        zero_B0n(coeffs, n_n=n_n)

    # also return some truth fields for plotting
    return dict(
        coeffs=coeffs,
        pot_poly=pot_poly,
        acc_poly=acc_poly,
        pot_tot=pot_tot,
        acc_tot=acc_tot,
        mu_true=np.array([mu1, mu2], float),
        r1=r1,
        r2=r2,
    )


# ======================================================================================
# (2) INVERSE: given coeffs + known poly, estimate ONLY mu1, mu2 (LS + MCMC)
# ======================================================================================


def estimate_2mus_from_coeffs_lsq(
    coeffs: np.ndarray,
    vertices,
    faces,
    density: float,
    spec: CylinderSpec,
    points: np.ndarray,
    n_n: int,
    n_m: int,
    r1: np.ndarray,
    r2: np.ndarray,
    x0_mu: np.ndarray,  # (2,) initial guess [mu1, mu2]
    bounds_mu: Tuple[np.ndarray, np.ndarray],  # (lb, ub) each (2,)
    parallel: bool = False,
    softening: float = 0.0,
    use_potential: bool = True,
    w_acc: float = 1.0,
    w_pot: float = 1.0,
):
    """
    Inverse problem by bounded least squares (trust-region reflective): Δmu1, Δmu2 of two mascons at the known positions
    r1, r2, from the CH coefficients `coeffs` and the known polyhedron.

    The data are the CH field minus the polyhedral field at `points` (cylindrical
    acceleration, plus the potential if use_potential), weighted by w_acc, w_pot.
    Returns the scipy least_squares result (x = [Δmu1, Δmu2]).
    """
    # target from coeffs
    cyl_acc_target = cyl_acc_from_coeffs(spec, points, coeffs, n_n, n_m)
    pot_target = (
        cyl_pot_from_coeffs(spec, points, coeffs, n_n, n_m) if use_potential else None
    )

    # known poly
    pot_poly, acc_poly = eval_poly_gravity(
        vertices, faces, density, points, parallel=parallel
    )
    cyl_acc_poly = cart_to_cyl_acc(spec, points, acc_poly)

    # residual field attributed to anomalies (mascons)
    cyl_acc_resid = cyl_acc_target - cyl_acc_poly
    pot_resid = (pot_target - pot_poly) if use_potential else None

    def fun(mu_vec):
        """Weighted residual: mascon field minus the data."""
        mu1, mu2 = float(mu_vec[0]), float(mu_vec[1])
        pot1, acc1 = mascon_potential_acc(points, r1, mu1, softening=softening)
        pot2, acc2 = mascon_potential_acc(points, r2, mu2, softening=softening)

        pot_m = pot1 + pot2
        acc_m = acc1 + acc2
        cyl_acc_m = cart_to_cyl_acc(spec, points, acc_m)

        r_acc = (cyl_acc_m - cyl_acc_resid).reshape(-1, order="C") * w_acc
        if use_potential:
            r_pot = (pot_m - pot_resid) * w_pot
            return np.hstack([r_acc, r_pot])
        return r_acc

    lb, ub = bounds_mu
    res = least_squares(
        fun,
        x0=x0_mu,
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
    return res


def estimate_2mus_from_coeffs_mcmc(
    coeffs: np.ndarray,
    vertices,
    faces,
    density: float,
    spec: CylinderSpec,
    points: np.ndarray,
    n_n: int,
    n_m: int,
    r1: np.ndarray,
    r2: np.ndarray,
    x0_mu: np.ndarray,  # (2,)
    bounds_mu: Tuple[np.ndarray, np.ndarray],  # (lb, ub) each (2,)
    parallel: bool = False,
    softening: float = 0.0,
    use_potential: bool = True,
    w_acc: float = 1.0,
    w_pot: float = 1.0,
    sigma_like: Optional[float] = None,  # if None, auto from RMS
    nwalkers: int = 48,
    n_burn: int = 1500,
    n_steps: int = 4000,
    thin: int = 10,
    seed: int = 123,
):
    """
    Inverse problem by MCMC (emcee ensemble sampler): Δmu1, Δmu2 of two mascons at the known positions
    r1, r2, from the CH coefficients `coeffs` and the known polyhedron.

    The data are the CH field minus the polyhedral field at `points` (cylindrical
    acceleration, plus the potential if use_potential), weighted by w_acc, w_pot.
    Flat prior inside bounds_mu with Δmu > 0; Gaussian likelihood of width
    sigma_like (default 1% of the data RMS); nwalkers walkers started around x0_mu,
    n_burn burn-in steps, then n_steps kept, thinned by `thin`.

    Returns:
        SimpleNamespace: x (posterior median), cov, cost (at the MAP sample),
        samples, log_prob, sampler, corner_fig (house-style corner plot),
        sigma_like, mu_map.
    """
    from types import SimpleNamespace


    try:
        import emcee
    except Exception as e:
        raise ImportError("emcee is required: pip install emcee") from e

    # target from coeffs
    cyl_acc_target = cyl_acc_from_coeffs(spec, points, coeffs, n_n, n_m)
    pot_target = (
        cyl_pot_from_coeffs(spec, points, coeffs, n_n, n_m) if use_potential else None
    )

    # known poly
    pot_poly, acc_poly = eval_poly_gravity(
        vertices, faces, density, points, parallel=parallel
    )
    cyl_acc_poly = cart_to_cyl_acc(spec, points, acc_poly)

    # residual field attributed to anomalies
    cyl_acc_resid = cyl_acc_target - cyl_acc_poly
    pot_resid = (pot_target - pot_poly) if use_potential else None

    y_acc = cyl_acc_resid.reshape(-1, order="C")
    if use_potential:
        y = np.hstack([w_acc * y_acc, w_pot * pot_resid])
    else:
        y = w_acc * y_acc

    lb, ub = np.asarray(bounds_mu[0], float), np.asarray(bounds_mu[1], float)

    def log_prior(mu_vec):
        """Flat inside the bounds, Δmu > 0; -inf outside."""
        mu_vec = np.asarray(mu_vec, float)
        if np.any(mu_vec < lb) or np.any(mu_vec > ub):
            return -np.inf
        # enforce positivity (also via bounds, but keep explicit)
        if mu_vec[0] <= 0.0 or mu_vec[1] <= 0.0:
            return -np.inf
        return 0.0

    def model_vec(mu_vec):
        """Weighted mascon field, stacked as the data y."""
        mu1, mu2 = float(mu_vec[0]), float(mu_vec[1])
        pot1, acc1 = mascon_potential_acc(points, r1, mu1, softening=softening)
        pot2, acc2 = mascon_potential_acc(points, r2, mu2, softening=softening)

        pot_m = pot1 + pot2
        acc_m = acc1 + acc2
        cyl_acc_m = cart_to_cyl_acc(spec, points, acc_m)

        m_acc = cyl_acc_m.reshape(-1, order="C")
        if use_potential:
            return np.hstack([w_acc * m_acc, w_pot * pot_m])
        return w_acc * m_acc

    # likelihood scale
    if sigma_like is None:
        y_rms = np.sqrt(np.mean(y**2)) + 1e-30
        sigma_like = 0.01 * y_rms  # knob
    inv_sigma2 = 1.0 / (sigma_like**2)

    def log_prob(mu_vec):
        """Log posterior: prior + Gaussian log likelihood."""
        lp = log_prior(mu_vec)
        if not np.isfinite(lp):
            return -np.inf
        r = model_vec(mu_vec) - y
        return lp - 0.5 * np.sum(r * r) * inv_sigma2

    ndim = 2
    rng = np.random.default_rng(seed)

    # init walkers around x0_mu
    scale = np.array([0.2 * max(x0_mu[0], 1e-16), 0.2 * max(x0_mu[1], 1e-16)], float)
    scale = np.maximum(scale, np.array([1e-12, 1e-12]))
    p0 = x0_mu[None, :] + rng.normal(size=(nwalkers, ndim)) * scale[None, :]

    # clip to bounds + positivity
    for i in range(nwalkers):
        p0[i] = np.minimum(np.maximum(p0[i], lb), ub)
        p0[i, 0] = max(p0[i, 0], 1e-12)
        p0[i, 1] = max(p0[i, 1], 1e-12)

    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)

    sampler.run_mcmc(p0, n_burn, progress=True)
    sampler.reset()
    sampler.run_mcmc(None, n_steps, progress=True)

    samples = sampler.get_chain(flat=True, thin=thin)
    logp = sampler.get_log_prob(flat=True, thin=thin)

    mu_hat = np.median(samples, axis=0)
    cov_hat = np.cov(samples, rowvar=False)

    i_map = int(np.argmax(logp))
    mu_map = samples[i_map]
    r_map = model_vec(mu_map) - y
    cost_hat = 0.5 * float(np.sum(r_map**2))

    # corner plot in the house look (common/ch_plots.py), not the `corner` package's
    corner_fig = CP.corner_plot(samples, [r"\Delta\mu_1", r"\Delta\mu_2"], unit=r"LU$^3$/TU$^2$")

    return SimpleNamespace(
        x=mu_hat,
        cov=cov_hat,
        cost=cost_hat,
        success=True,
        message="MCMC posterior median estimate (mu1, mu2 only)",
        samples=samples,
        log_prob=logp,
        sampler=sampler,
        corner_fig=corner_fig,
        sigma_like=sigma_like,
        mu_map=mu_map,
    )


# ======================================================================================
# Plot helpers (called ONLY at the end)
# ======================================================================================


def rms_spectrum_by_order(coeffs: np.ndarray, n_n: int, n_m: int) -> np.ndarray:
    """(n_m,) sqrt(sum_n A_mn^2 + B_mn^2) per order m."""
    A, B = CH.unpack(coeffs, n_n, n_m)
    return np.sqrt(np.sum(A * A + B * B, axis=1))


def save_figure(fig, name: str):
    """
    Save `fig` as CP.OUTDIR/<name>.pdf at its printed width: 2-D figures cropped by
    CP.finish, 3-D scenes by the crop their plot function stored (fig.crop_3d).
    """
    crop = getattr(fig, "crop_3d", None)
    if crop is not None:
        FIG.save(fig, CP._out(f"{name}.pdf"), bbox_inches=crop)
    else:
        CP.finish(fig, f"{name}.pdf")


def _pow10(values) -> Tuple[int, str]:
    """(k, '10^k') with 10^k the leading power of ten of |values| (for axis labels)."""
    v = np.max(np.abs(np.asarray(values, float)))
    k = int(np.floor(np.log10(v))) if v > 0 else 0
    return k, rf"$10^{{{k}}}$"


def plot_rms_spectrum(coeffs: np.ndarray, n_n: int, n_m: int, title: str = "",
                      ylabel: str = r"$\sqrt{\sum_n (\mathscr{A}_{mn}^2 + \mathscr{B}_{mn}^2)}$  [-]"):
    """
    RMS coefficient spectrum against the order m (log scale), density look. `title`
    is not drawn (the figures carry none); callers name the file after it.
    """
    m = np.arange(n_m)
    rms = rms_spectrum_by_order(coeffs, n_n, n_m)
    fig, ax = plt.subplots(figsize=CP.WIDE, layout="constrained")
    CP.spectrum_lines(ax, m, [(rms, None)])
    CP.order_axis(ax, n_m)
    ax.set_ylabel(ylabel)
    return fig


def recovery_bars(truth, lsq, mcmc, ticklabels, ylabel, unit=""):
    """
    True, least-squares and MCMC-median values side by side per parameter: bars in
    DARK grey / BLUE / VERMILLION with white edges (density/global_pt2 bar look),
    power of ten in the axis label, key above.
    """
    vals = [np.asarray(v, float) for v in (truth, lsq, mcmc)]
    k, p10 = _pow10(np.concatenate(vals))
    fig, ax = plt.subplots(figsize=CP.PANEL, layout="constrained")
    x = np.arange(len(vals[0]))
    w = 0.26
    for j, (v, lab, col) in enumerate(zip(vals, ("True", "LSQ", "MCMC Median"),
                                          ("0.45", FIG.BLUE, FIG.VERMILLION))):
        ax.bar(x + (j - 1) * w, v / 10.0**k, w, color=col, edgecolor="w", lw=0.3, zorder=3, label=lab)
    ax.axhline(0.0, color="0.4", lw=0.5, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(ticklabels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylabel(f"{ylabel}  [{p10}{unit}]" if k else f"{ylabel}  [{unit or '-'}]")
    CP.ygrid(ax)
    FIG.legend_above(ax, ncol=3, fontsize=FIG.FS_NOTE, handlelength=1.0)
    return fig


def plot_mu_comparison(mu_true: np.ndarray, mu_lsq: np.ndarray, mu_mcmc: np.ndarray):
    """Bars of the true, least-squares and MCMC-median Δmu1, Δmu2."""
    return recovery_bars(mu_true, mu_lsq, mu_mcmc, [r"$\Delta\mu_1$", r"$\Delta\mu_2$"],
                         r"Anomaly $\Delta\mu$", r" LU$^3$/TU$^2$")


def plot_residual_norms(
    spec: CylinderSpec,
    points: np.ndarray,
    cyl_acc_resid: np.ndarray,
    cyl_acc_model: np.ndarray,
):
    """
    Histograms (log bins, counts) of |a_res| (CH minus polyhedral acceleration, the
    anomalies' field) and of the post-fit mismatch |a_model - a_res| (cylindrical
    components): light tint, darker outline, key above.
    """
    nr = np.linalg.norm(cyl_acc_resid, axis=1)
    nm = np.linalg.norm(cyl_acc_model - cyl_acc_resid, axis=1)
    both = np.concatenate([nr[nr > 0], nm[nm > 0]])
    bins = np.logspace(np.log10(both.min() * 0.8), np.log10(both.max() * 1.25), 41)

    fig, ax = plt.subplots(figsize=CP.PANEL, layout="constrained")
    h1 = FIG.hist_step(ax, nr[nr > 0], bins, FIG.BLUE)
    h2 = FIG.hist_step(ax, nm[nm > 0], bins, FIG.VERMILLION, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel("Acceleration Norm  [LU/TU$^2$]")
    ax.set_ylabel(f"Sample Points  (of {len(nr)})  [-]")
    CP.ygrid(ax)
    FIG.legend_above(
        ax, [h1, h2],
        [r"Anomaly Field $\|\mathbf{a}_{\mathrm{res}}\|$",
         r"Post-Fit $\|\mathbf{a}_{\mathrm{model}}-\mathbf{a}_{\mathrm{res}}\|$"],
        ncol=1, fontsize=FIG.FS_NOTE,
    )
    return fig


def plot_shape_and_mascons_matplotlib(
    vertices: np.ndarray,
    faces: np.ndarray,
    mascon_positions: np.ndarray,  # (K,3)
    title: str = "Shape model + mascons",
    face_alpha: float = 0.35,
    mascon_size: int = 22,
    decimate_faces: int = 1,
    width: float = 0.6 * CP.TEXTWIDTH,
):
    """
    The shape model as a translucent stone mesh with the fixed mascons inside it
    (white-edged VERMILLION markers, numbered), MCMC/density 3-D look.  The crop
    to the printed `width` is stored in fig.crop_3d (save_figure uses it).

    vertices: (Nv,3)
    faces: (Nf,3) indices into vertices OR (Nf,?) first 3 used
    mascon_positions: (K,3)
    title: not drawn (callers name the file after it).
    decimate_faces: unused (kept for old calls: only front faces are drawn anyway).
    """
    V = np.asarray(vertices, float)
    F = np.asarray(faces, int)
    if F.shape[1] > 3:
        F = F[:, :3]
    M = np.asarray(mascon_positions, float)

    fig = plt.figure(figsize=(4.0, 3.0))
    ax = FIG.new_3d(fig, [0.0, 0.0, 1.0, 0.88])
    ax.add_collection3d(FIG.stone_mesh(V, F, alpha=face_alpha))
    ax.scatter(M[:, 0], M[:, 1], M[:, 2], s=mascon_size, color=FIG.VERMILLION, edgecolors="w",
               linewidths=0.5, depthshade=False, zorder=5, label="Fixed Mascons")
    for i, p in enumerate(M):
        ax.text(*p, f"  {i + 1}", fontsize=FIG.FS_NOTE, color=FIG.DARK, zorder=6, va="center")
    ax.auto_scale_xyz(V[:, 0], V[:, 1], V[:, 2])
    ax.set_aspect("equal")
    FIG.style_3d(ax, labels=CP.XYZ_LABELS)
    leg = fig.legend(loc="lower center", fontsize=FIG.FS_NOTE, frameon=False, borderaxespad=0)

    def attach(bb):
        W, H = fig.get_size_inches()
        leg.set_bbox_to_anchor(((bb.x0 + 0.5 * bb.width) / W, (bb.y1 + 0.02) / H), transform=fig.transFigure)

    fig.crop_3d = FIG.fit_3d(fig, ax, width, attach, decorations=[leg])
    return fig, ax


# ======================================================================================
# Main
# ======================================================================================

if __name__ == "__main__":
    # ---------------------------
    # Load mesh (EROS)
    # ---------------------------
    vertices, faces = mesh_utility.read_pk_file("meshes/eros.pk")
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    DENSITY = 1.0  # constant-density poly baseline

    # ---------------------------
    # Cylinder (your same geometry)
    # ---------------------------
    spec = CylinderSpec(
        center=np.array([0.0, 0.0, 0.28]),
        radius=0.10,
        height=0.50,
        rotation=np.eye(3),
        alpha=100.0,
    )

    # ---------------------------
    # Sampling points in cylinder
    # ---------------------------
    NUM_POINTS = 1200
    points = generate_points_in_cylinder(spec, NUM_POINTS, seed=1)

    # ---------------------------
    # Cyl basis truncation
    # ---------------------------
    n_n, n_m = 25, 25

    # ---------------------------
    # FIXED mascon positions (you choose; must be inside body)
    # ---------------------------
    r1 = np.array([0.35, -0.02, 0.05])
    r2 = np.array([0.10, 0.18, 0.02])

    # TRUE anomalies (Δmu wrt constant-density poly)
    mu_true = np.array([5e-9, 2e-9], float)  # tune to your LU/TU scaling
    mu1_true, mu2_true = float(mu_true[0]), float(mu_true[1])

    # ---------------------------
    # (1) Forward: synth field poly + anomalies -> fit cylinder coeffs
    # ---------------------------
    fwd = fit_cylinder_for_poly_plus_2fixedmascons(
        vertices,
        faces,
        DENSITY,
        spec,
        points,
        n_n,
        n_m,
        r1=r1,
        r2=r2,
        mu1=mu1_true,
        mu2=mu2_true,
        parallel=False,
        enforce_B0n_flag=True,
        softening=0.0,
    )
    coeffs = fwd["coeffs"]

    # ---------------------------
    # (2a) Inverse LSQ: estimate mu1, mu2 only
    # ---------------------------
    x0_mu = np.array([1e-9, 1e-9])  # initial guess for anomalies
    lb = np.array([0.0, 0.0])
    ub = np.array([1e-6, 1e-6])
    res_lsq = estimate_2mus_from_coeffs_lsq(
        coeffs,
        vertices,
        faces,
        DENSITY,
        spec,
        points,
        n_n,
        n_m,
        r1=r1,
        r2=r2,
        x0_mu=x0_mu,
        bounds_mu=(lb, ub),
        parallel=False,
        softening=0.0,
        use_potential=True,
        w_acc=1.0,
        w_pot=1.0,
    )
    mu_lsq = res_lsq.x

    # ---------------------------
    # (2b) Inverse MCMC: posterior on mu1, mu2
    #      start from LSQ estimate (good)
    # ---------------------------
    res_mcmc = estimate_2mus_from_coeffs_mcmc(
        coeffs,
        vertices,
        faces,
        DENSITY,
        spec,
        points,
        n_n,
        n_m,
        r1=r1,
        r2=r2,
        x0_mu=mu_lsq,
        bounds_mu=(lb, ub),
        parallel=False,
        softening=0.0,
        use_potential=True,
        w_acc=1.0,
        w_pot=1.0,
        sigma_like=None,
        nwalkers=48,
        n_burn=1500,
        n_steps=4000,
        thin=10,
        seed=123,
    )
    mu_mcmc = res_mcmc.x

    # ---------------------------
    # Build fields for plotting residuals (acc-only mismatch histogram)
    # ---------------------------
    # residual field attributed to anomalies:
    cyl_acc_target = cyl_acc_from_coeffs(spec, points, coeffs, n_n, n_m)
    pot_poly, acc_poly = eval_poly_gravity(
        vertices, faces, DENSITY, points, parallel=False
    )
    cyl_acc_poly = cart_to_cyl_acc(spec, points, acc_poly)
    cyl_acc_resid = cyl_acc_target - cyl_acc_poly

    # model using recovered mu (MCMC median)
    pot1h, acc1h = mascon_potential_acc(points, r1, mu_mcmc[0], softening=0.0)
    pot2h, acc2h = mascon_potential_acc(points, r2, mu_mcmc[1], softening=0.0)
    cyl_acc_model = cart_to_cyl_acc(spec, points, acc1h + acc2h)

    # ==================================================================================
    # PLOTS (ONLY HERE)
    # ==================================================================================
    figs = []

    CP.OUTDIR = FIG_DIR
    figs.append(plot_rms_spectrum(coeffs, n_n, n_m))
    figs.append(
        plot_mu_comparison(
            mu_true=np.array([mu1_true, mu2_true]), mu_lsq=mu_lsq, mu_mcmc=mu_mcmc
        )
    )
    figs.append(plot_residual_norms(spec, points, cyl_acc_resid, cyl_acc_model))

    if res_mcmc.corner_fig is not None:
        figs.append(res_mcmc.corner_fig)

    # Save the figures in this script's folder
    _os.makedirs(FIG_DIR, exist_ok=True)
    for name, fig in zip(["rms_spectrum", "mu_comparison", "residual_norms", "corner"], figs):
        save_figure(fig, name)

    # Print summary
    print("\n=== TRUE Δmu ===", np.array([mu1_true, mu2_true]))
    print("=== LSQ  Δmu ===", mu_lsq)
    print("=== MCMC Δmu ===", mu_mcmc)
    print("LSQ cost =", res_lsq.cost)
    print("MCMC cost =", res_mcmc.cost, " (using MAP sample)")
    print("MCMC sigma_like =", res_mcmc.sigma_like)

    plt.show()
