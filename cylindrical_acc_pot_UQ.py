import numpy as np
from scipy.special import jv as BesselJ, jvp as BesselJp, jn_zeros
from scipy.integrate import solve_ivp
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.linalg import cholesky, qr
import matplotlib as mpl
from datetime import datetime
# (corner plot drawn in plot_uq_corner; the corner package is no longer needed)
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
from polyhedral_gravity import Polyhedron, PolyhedronIntegrity, GravityEvaluable
import mesh_utility
from joblib import Parallel, delayed
from tqdm import tqdm
from scipy.integrate import solve_ivp
from scipy.stats import chi2
from datetime import datetime
from matplotlib.ticker import ScalarFormatter
import figstyle as FIG  # shared figure style (MCMC journal look)

# Set LaTeX formatting
COLOR_PALETTE = [
    FIG.VERMILLION,  # vermillion
    FIG.ORANGE,  # orange
    FIG.BLUE,  # blue
    FIG.SKY,  # sky blue
    FIG.PURPLE,  # reddish purple
    FIG.VIOLET,  # deep violet
    FIG.WINE,  # wine
    FIG.YELLOW,  # yellow
    FIG.DARK,  # near-black
    FIG.GREEN,  # bluish green
    FIG.GREY,  # grey
]


# Define constants and cylinder parameters
CYLINDER_CENTER = np.array([0.0, 0.0, 0.28])
CYLINDER_RADIUS = 0.1
CYLINDER_ROTATION = np.eye(3)
ALPHA = 100

# TODO: When propagating with rotation different from I, check all the transformations


def compute_A_and_sensitivities(
    rho, phi, z, m_vals, j_mn, A_coeff, B_coeff, alpha, Rstar
):
    """
    Compute cylindrical Jacobian A_cyl and per-coefficient sensitivities for acceleration components.
    """
    # Compute misc terms
    R_alpha = alpha * Rstar
    arg_Bessel = (j_mn * rho) / R_alpha
    exp_term = np.exp(-j_mn * z / R_alpha)
    Jm = BesselJ(m_vals, arg_Bessel)
    Jm_p = BesselJp(m_vals, arg_Bessel, 1)
    Jm_pp = BesselJp(m_vals, arg_Bessel, 2)
    cos_mphi = np.cos(m_vals * phi)
    sin_mphi = np.sin(m_vals * phi)

    # Compute misc terms (2)
    dPhi_dphi = np.sum(
        exp_term * Jm * m_vals * (-A_coeff * sin_mphi + B_coeff * cos_mphi)
    )

    # Compute second derivatives wrt state
    # Jr first row
    d2_drho2 = np.sum(
        exp_term
        * (j_mn / R_alpha) ** 2
        * Jm_pp
        * (A_coeff * cos_mphi + B_coeff * sin_mphi)
    )
    d2_dphi_drho = np.sum(
        exp_term
        * (j_mn / R_alpha)
        * Jm_p
        * m_vals
        * (-A_coeff * sin_mphi + B_coeff * cos_mphi)
    )
    d2_dz_drho = -np.sum(
        (j_mn / R_alpha) ** 2
        * exp_term
        * Jm_p
        * (A_coeff * cos_mphi + B_coeff * sin_mphi)
    )

    # Jr second row
    d2_dphi2 = -np.sum(
        exp_term * Jm * (m_vals**2) * (A_coeff * cos_mphi + B_coeff * sin_mphi)
    )

    # Jr third row
    d2_dz_dphi = np.sum(
        (j_mn / R_alpha)
        * exp_term
        * Jm
        * m_vals
        * (A_coeff * sin_mphi - B_coeff * cos_mphi)
    )

    d2_dz2 = np.sum(
        (j_mn / R_alpha) ** 2
        * exp_term
        * Jm
        * (A_coeff * cos_mphi + B_coeff * sin_mphi)
    )

    A_cyl = np.array(
        [
            [d2_drho2, d2_dphi_drho, d2_dz_drho],
            [
                d2_dphi_drho / (rho) - dPhi_dphi / (rho**2),
                d2_dphi2 / (rho),
                d2_dz_dphi / (rho),
            ],
            [d2_dz_drho, d2_dz_dphi, d2_dz2],
        ]
    )

    sens = {
        "a_rho_A": exp_term * (j_mn / R_alpha) * Jm_p * cos_mphi,
        "a_rho_B": exp_term * (j_mn / R_alpha) * Jm_p * sin_mphi,
        "a_phi_A": -(1 / (rho)) * exp_term * Jm * m_vals * sin_mphi,
        "a_phi_B": (1 / (rho)) * exp_term * Jm * m_vals * cos_mphi,
        "a_z_A": -(j_mn / R_alpha) * exp_term * Jm * cos_mphi,
        "a_z_B": -(j_mn / R_alpha) * exp_term * Jm * sin_mphi,
    }

    return A_cyl, sens


def cylindrical_to_cartesian_jacobian(A_cyl, a_cyl, phi):
    """
    Transform 3x3 cylindrical Jacobian and acceleration into Cartesian Jacobian.
    """
    T = np.array(
        [[np.cos(phi), np.sin(phi), 0], [-np.sin(phi), np.cos(phi), 0], [0, 0, 1]]
    )
    T_T = T.T
    a_phi = a_cyl[1]
    T_tensor = a_phi * np.array(
        [[-np.sin(phi), np.cos(phi), 0], [-np.cos(phi), -np.sin(phi), 0], [0, 0, 0]]
    )
    return CYLINDER_ROTATION @ (T_tensor + T_T @ A_cyl) @ T @ CYLINDER_ROTATION.T


def rotate_sensitivity_cylindrical(J_theta_cyl, phi):
    """
    Rotate a (3xK) cylindrical sensitivity matrix into Cartesian coordinates.
    """
    T = np.array(
        [[np.cos(phi), np.sin(phi), 0], [-np.sin(phi), np.cos(phi), 0], [0, 0, 1]]
    )
    return CYLINDER_ROTATION @ T.T @ J_theta_cyl


def compute_acceleration(position, fitted_params, n_n, n_m, j_mn_cache):
    """
    Compute acceleration in Cartesian coordinates at a given position.
    """
    # Transform to cylindrical coordinates
    pt = np.array(position)
    transformed_point = (pt - CYLINDER_CENTER) @ CYLINDER_ROTATION.T
    rho = np.linalg.norm(transformed_point[:2])
    phi = np.arctan2(transformed_point[1], transformed_point[0])
    z = transformed_point[2]

    # Expand m and n values
    m_vals = np.repeat(np.arange(n_m), n_n)  # Each m value repeated n_n times
    j_mn = j_mn_cache  # np.array([jn_zeros(m, n + 1)[-1] for m in range(n_m) for n in range(n_n)])
    A_coeff = fitted_params[
        0::2
    ]  # NOTE: taking every second element starting from index 0
    B_coeff = fitted_params[
        1::2
    ]  # NOTE: taking every second element starting from index 1

    # Compute misc terms
    a_cyl = np.zeros(3)
    R_alpha = ALPHA * CYLINDER_RADIUS
    arg_Bessel = (j_mn * rho) / R_alpha
    exp_term = np.exp(-j_mn * z / R_alpha)
    Jm = BesselJ(m_vals, arg_Bessel)
    Jm_p = BesselJp(m_vals, arg_Bessel, 1)
    cos_mphi = np.cos(m_vals * phi)
    sin_mphi = np.sin(m_vals * phi)

    # Cylindrical acceleration components
    a_cyl[0] = np.sum(
        exp_term * (j_mn / R_alpha) * Jm_p * (A_coeff * cos_mphi + B_coeff * sin_mphi)
    )
    a_cyl[1] = np.sum(
        (1 / (rho))
        * exp_term
        * Jm
        * m_vals
        * (-A_coeff * sin_mphi + B_coeff * cos_mphi)
    )
    a_cyl[2] = np.sum(
        -(j_mn / R_alpha) * exp_term * Jm * (A_coeff * cos_mphi + B_coeff * sin_mphi)
    )

    # Transform back to Cartesian coordinates
    # NOTE: @ R because is a row vector!
    a_rho, a_phi, a_z = a_cyl
    a_x = a_rho * np.cos(phi) - a_phi * np.sin(phi)
    a_y = a_rho * np.sin(phi) + a_phi * np.cos(phi)
    a_z = a_z
    accel_cart = np.array([a_x, a_y, a_z]) @ CYLINDER_ROTATION

    return accel_cart


def compute_dynamical_matrix(position, fitted_params, n_n, n_m, j_mn_cache):
    """
    Compute the dynamical matrix A for the state [position, velocity, coefficients].
    """
    # Transform to cylindrical coordinates
    pt = np.array(position)
    transformed_point = (pt - CYLINDER_CENTER) @ CYLINDER_ROTATION.T
    rho = np.linalg.norm(transformed_point[:2])
    phi = np.arctan2(transformed_point[1], transformed_point[0])
    z = transformed_point[2]

    # Expand m and n values
    m_vals = np.repeat(np.arange(n_m), n_n)
    j_mn = j_mn_cache
    A_coeff = fitted_params[0::2]
    B_coeff = fitted_params[1::2]

    # Compute misc terms
    a_cyl = np.zeros(3)
    fac = ALPHA * CYLINDER_RADIUS
    x = (j_mn * rho) / fac
    exp_term = np.exp(-j_mn * z / fac)
    Jm = BesselJ(m_vals, x)
    Jm_p = BesselJp(m_vals, x, 1)
    cos_mphi = np.cos(m_vals * phi)
    sin_mphi = np.sin(m_vals * phi)

    # Cylindrical acceleration components
    a_cyl[0] = np.sum(
        exp_term * (j_mn / fac) * Jm_p * (A_coeff * cos_mphi + B_coeff * sin_mphi)
    )
    a_cyl[1] = np.sum(
        (1 / (rho))
        * exp_term
        * Jm
        * m_vals
        * (-A_coeff * sin_mphi + B_coeff * cos_mphi)
    )
    a_cyl[2] = np.sum(
        -(j_mn / fac) * exp_term * Jm * (A_coeff * cos_mphi + B_coeff * sin_mphi)
    )

    # Compute cylindrical Jacobian and rotate
    A_cyl, sens_cyl = compute_A_and_sensitivities(
        rho, phi, z, m_vals, j_mn, A_coeff, B_coeff, ALPHA, CYLINDER_RADIUS
    )
    J_cart = cylindrical_to_cartesian_jacobian(A_cyl, a_cyl, phi)

    # Compute coefficients sensitivity matrix and rotate
    J_theta_cyl = np.vstack(
        [
            np.hstack([sens_cyl["a_rho_A"], sens_cyl["a_rho_B"]]),
            np.hstack([sens_cyl["a_phi_A"], sens_cyl["a_phi_B"]]),
            np.hstack([sens_cyl["a_z_A"], sens_cyl["a_z_B"]]),
        ]
    )
    J_theta_cart = rotate_sensitivity_cylindrical(J_theta_cyl, phi)

    # Assemble full dynamical matrix
    K = 2 * n_n * n_m
    A = np.zeros((6 + K, 6 + K))
    A[0:3, 3:6] = np.eye(3)
    A[3:6, 0:3] = J_cart
    A[3:6, 6:] = J_theta_cart

    return A


def propagate_state_and_stm(initial_state, fitted_params, n_n, n_m, t_span):
    """
    Propagate the state and STM using a single call to solve_ivp.
    """
    # Initial state and STM
    n_state = 6 + 2 * n_n * n_m
    stm0 = np.eye(n_state).ravel()
    y0 = np.hstack((initial_state, stm0))

    # Integrate the combined state and STM
    sol = solve_ivp(
        fun=lambda t, y: _dynamics_full(
            t, y, n_state, fitted_params, n_n, n_m, j_mn_cache
        ),
        t_span=(t_span[0], t_span[-1]),
        y0=y0,
        t_eval=t_span,
        method="RK45",
        rtol=1e-10,
        atol=1e-10,
    )

    # Extract results
    Y = sol.y
    states = Y[:n_state, :]
    stms = Y[n_state:, :].reshape((n_state, n_state, len(t_span)))

    return sol.t, states, stms


def plot_cov_ellipses(fig, mean, cov, color, nsig=1.0):
    # Plot covariance ellipses on corner plot
    ndim = len(mean)
    axes = np.array(fig.axes).reshape((ndim, ndim))

    # Loop over each subplot
    for i in range(ndim):
        for j in range(i):
            ax = axes[i, j]
            sub_mean = [mean[j], mean[i]]
            sub_cov = cov[np.ix_([j, i], [j, i])]

            vals, vecs = np.linalg.eigh(sub_cov)
            order = vals.argsort()[::-1]
            vals, vecs = vals[order], vecs[:, order]
            angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))

            width, height = 4 * nsig * np.sqrt(vals)

            ell = patches.Ellipse(
                xy=sub_mean,
                width=width,
                height=height,
                angle=angle,
                edgecolor=color,
                fc="none",
                lw=1.4,
                ls="--",
                zorder=10,  # Draw on top
            )
            ax.add_patch(ell)


def _dynamics_full(t, y, n_state, fitted_params, n_n, n_m, j_mn_cache):
    """
    Returns the time-derivative of [state; STM] for solve_ivp.
    """
    # Unpack state and STM
    state = y[:n_state]
    stm_mat = y[n_state:].reshape((n_state, n_state))
    pos = state[0:3]
    vel = state[3:6]

    # Compute acceleration and dynamical matrix
    a = compute_acceleration(pos, fitted_params, n_n, n_m, j_mn_cache)
    A = compute_dynamical_matrix(pos, fitted_params, n_n, n_m, j_mn_cache)
    state_dot = np.hstack((vel, a, np.zeros(2 * n_n * n_m)))
    stm_dot = (A @ stm_mat).ravel()

    return np.hstack((state_dot, stm_dot))


# ============================================================
# FIGURES (MCMC repository style, drawn at the printed size of the chapter:
# sn-jnl \textwidth = 372 TeX pt)
# ============================================================
TEXTWIDTH = 372 / 72.27  # [in]
HPD_MASSES = np.array([0.393, 0.865, 0.989])  # 2-D 1, 2, 3 sigma
HPD_FILLS = [FIG.tint(FIG.BLUE, a) for a in (0.16, 0.38, 0.68)]


def _ellipse_2d(mean2, cov2, radius, n=181):
    """Boundary {x : (x - m)^T C^{-1} (x - m) = radius^2}, shape (2, n)."""
    t = np.linspace(0.0, 2.0 * np.pi, n)
    vals, vecs = np.linalg.eigh(cov2)
    circ = np.vstack([np.cos(t), np.sin(t)])
    return mean2[:, None] + radius * (vecs @ (np.sqrt(np.clip(vals, 0.0, None))[:, None] * circ))


def _whitened_density(P2, bins=40, smooth=1.3):
    """Smoothed 2-D density of P2 (N, 2) on a grid, histogrammed in pair-whitened
    coordinates so near-degenerate pairs stay smooth; with its HPD_MASSES levels."""
    from scipy.ndimage import gaussian_filter

    m2 = P2.mean(0)
    Lc = np.linalg.cholesky(np.cov(P2, rowvar=False))
    U = np.linalg.solve(Lc, (P2 - m2).T).T
    r = 1.15 * max(4.0, float(np.percentile(np.abs(U), 99.95)))
    H, ex, ey = np.histogram2d(U[:, 0], U[:, 1], bins=bins, range=[[-r, r], [-r, r]])
    H = gaussian_filter(H, smooth)
    cu, cv = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])
    GU, GV = np.meshgrid(cu, cv, indexing="ij")
    GX = m2[0] + Lc[0, 0] * GU
    GY = m2[1] + Lc[1, 0] * GU + Lc[1, 1] * GV
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    lev = np.sort([h[min(np.searchsorted(c, m), h.size - 1)] for m in HPD_MASSES])
    return GX, GY, H, lev


def _pow10(sigmas):
    """Power of ten of a group of axes: the one of its largest 1-sigma."""
    return int(np.floor(np.log10(np.max(sigmas))))


def plot_uq_corner(mc_samples, mc_mean, srif_mean, srif_cov):
    """
    Final-state Monte Carlo (polyhedral) vs SRIF covariance (CH), as the MCMC repository's
    corner plots: highest-density regions of the samples (1, 2, 3 sigma) and the SRIF
    1, 2, 3 sigma ellipses, in deviations from the SRIF mean.
    """
    nd = mc_samples.shape[1]
    sd = np.sqrt(np.diag(srif_cov))
    kp, kv = _pow10(sd[:3]), _pow10(sd[3:])
    scale = 10.0 ** -np.array([kp] * 3 + [kv] * 3)
    X = (mc_samples - srif_mean) * scale
    mcm = (mc_mean - srif_mean) * scale
    C = srif_cov * np.outer(scale, scale)
    s = np.sqrt(np.diag(C))
    syms = [r"\delta x", r"\delta y", r"\delta z", r"\delta v_x", r"\delta v_y", r"\delta v_z"]
    lo = np.minimum(np.percentile(X, 0.05, axis=0), -3.6 * s)
    hi = np.maximum(np.percentile(X, 99.95, axis=0), 3.6 * s)

    W = 0.95 * TEXTWIDTH
    fig, axes = plt.subplots(nd, nd, figsize=(W, W))
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.085, top=0.955, wspace=0.07, hspace=0.07)
    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if j > i:
                ax.set_axis_off()
                continue
            ax.set_xlim(lo[j], hi[j])
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3, symmetric=True))
            ax.tick_params(labelsize=FIG.FS_SMALL, length=2.0, pad=1.5)
            if i == j:  # ---- marginal
                ax.hist(X[:, i], bins=40, range=(lo[i], hi[i]), density=True,
                        histtype="stepfilled", color=HPD_FILLS[0], lw=0)
                ax.hist(X[:, i], bins=40, range=(lo[i], hi[i]), density=True,
                        histtype="step", color=FIG.BLUE, lw=0.7)
                xx = np.linspace(lo[i], hi[i], 300)
                ax.plot(xx, np.exp(-0.5 * (xx / s[i]) ** 2) / (np.sqrt(2 * np.pi) * s[i]),
                        color=FIG.VERMILLION, lw=0.9)
                ax.axvline(0.0, color=FIG.VERMILLION, lw=0.8)
                ax.axvline(mcm[i], color=FIG.BLUE, lw=0.8, ls="--")
                ax.set_ylim(bottom=0.0)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                q16, q50, q84 = np.percentile(X[:, i], [16, 50, 84])
                ax.set_title(rf"${syms[i]} = {q50:.2f} \pm {0.5 * (q84 - q16):.2f}$",
                             loc="left", fontsize=FIG.FS_SMALL, pad=2)
            else:  # ---- joint (x: j, y: i)
                ax.set_ylim(lo[i], hi[i])
                ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, symmetric=True))
                GX, GY, H, lev = _whitened_density(X[:, [j, i]])
                lev = np.r_[lev, H.max() * 1.0001]
                ax.contourf(GX, GY, H, levels=lev, colors=HPD_FILLS, zorder=1)
                ax.contour(GX, GY, H, levels=lev[:-1], colors=FIG.BLUE, linewidths=0.4, zorder=2)
                C2 = C[np.ix_([j, i], [j, i])]
                for rad in (1.0, 2.0, 3.0):
                    e = _ellipse_2d(np.zeros(2), C2, rad)
                    ax.plot(e[0], e[1], color=FIG.VERMILLION, lw=0.6, zorder=3)
                ax.plot(0.0, 0.0, ls="none", marker="s", ms=2.6, mfc=FIG.VERMILLION,
                        mec="w", mew=0.3, zorder=4)
                ax.plot(mcm[j], mcm[i], ls="none", marker="D", ms=2.8, mfc="w",
                        mec=FIG.BLUE, mew=0.7, zorder=5)
            if i < nd - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(rf"${syms[j]}$", fontsize=FIG.FS_TEXT, labelpad=1)
            if j > 0 and i != j:
                ax.set_yticklabels([])
            elif j == 0 and i > 0:
                ax.set_ylabel(rf"${syms[i]}$", fontsize=FIG.FS_TEXT, labelpad=1)
    fig.align_ylabels(axes[:, 0])
    fig.align_xlabels(axes[-1, :])

    handles = [
        patches.Patch(fc=HPD_FILLS[1], ec=FIG.BLUE, lw=0.5,
                      label=r"Polyhedral MC (1$\sigma$, 2$\sigma$, 3$\sigma$)"),
        Line2D([], [], ls="--", color=FIG.BLUE, lw=0.8, marker="D", ms=3, mfc="w",
               mec=FIG.BLUE, mew=0.7, label="Polyhedral MC Mean"),
        Line2D([], [], color=FIG.VERMILLION, lw=0.8,
               label=r"Cylindrical Harmonics SRIF (1$\sigma$, 2$\sigma$, 3$\sigma$)"),
        Line2D([], [], color=FIG.VERMILLION, lw=0.8, marker="s", ms=3, mec="w", mew=0.3,
               label="Cylindrical Harmonics SRIF Mean"),
    ]
    top_right = axes[0, -1].get_position()
    fig.legend(handles=handles, loc="upper right",
               bbox_to_anchor=(top_right.x1, top_right.y1), fontsize=FIG.FS_NOTE)
    fig.text(
        top_right.x1, axes[2, -1].get_position().y1,
        "Axis units (from the SRIF mean):\n"
        rf"$\delta x$, $\delta y$, $\delta z$ [$10^{{{kp}}}$ LU]" + "\n"
        rf"$\delta v_x$, $\delta v_y$, $\delta v_z$ [$10^{{{kv}}}$ LU/s]",
        ha="right", va="top", fontsize=FIG.FS_NOTE, linespacing=1.5,
    )
    fig.savefig(f"Images/fig_corner_MC_vs_LinCov_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")


def plot_nees_histogram(nees_values, chi2_lower, chi2_upper, alpha=0.05):
    """NEES of the Monte Carlo final states against the SRIF covariance, with the
    chi-square interval (printed at 0.8 \textwidth)."""
    fig, ax = plt.subplots(figsize=(0.8 * TEXTWIDTH, 2.3), layout="constrained")
    ax.axvspan(chi2_lower, chi2_upper, color=FIG.SPAN, lw=0, zorder=0,
               label=rf"{(1 - alpha) * 100:.0f}$\%$ $\chi^2$ Interval "
                     rf"[{chi2_lower:.3f}, {chi2_upper:.3f}]")
    for b in (chi2_lower, chi2_upper):
        ax.axvline(b, color="0.45", lw=0.6, ls=":", zorder=0.5)
    _, bins, _ = ax.hist(nees_values, bins=50, density=True, histtype="stepfilled",
                         color=FIG.tint(FIG.BLUE, 0.35), lw=0, label="NEES Samples", zorder=1)
    ax.hist(nees_values, bins=bins, density=True, histtype="step", color=FIG.BLUE, lw=0.7,
            zorder=1.5)
    mean_nees, median_nees = np.mean(nees_values), np.median(nees_values)
    ax.axvline(mean_nees, color=FIG.VERMILLION, lw=1.1, zorder=2,
               label=f"Mean NEES = {mean_nees:.2f}")
    ax.axvline(median_nees, color=FIG.GREEN, lw=1.1, ls="--", zorder=2,
               label=f"Median NEES = {median_nees:.2f}")
    ax.set_xlim(0.0, bins[-1])
    ax.set_ylim(0.0, None)
    ax.set_xlabel("NEES [-]")
    ax.set_ylabel("Probability Density [-]")
    ax.grid(True, axis="y")
    h, l = ax.get_legend_handles_labels()
    order = [1, 0, 2, 3]  # samples first
    ax.legend([h[k] for k in order], [l[k] for k in order], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=FIG.FS_NOTE, columnspacing=1.2)
    fig.savefig(f"Images/NEES_histogram_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")


if __name__ == "__main__":
    # Load fitted parameters
    fitted_params = np.load("fitted_params_both.npy")
    full_cov_params = np.load("covariance_matrix.npy")
    full_cov_params[full_cov_params < 1e-30] = 1e-128  # For B_0n coefficients
    print("Loaded fitted parameters from 'fitted_params_both.npy'")

    n_n, n_m = 25, 25
    j_mn_cache = np.array(
        [jn_zeros(m, n + 1)[-1] for m in range(n_m) for n in range(n_n)]
    )
    initial_position = np.array([-0.0545118663, -0.0608104828, 0.729726385])
    initial_velocity = np.array([9.74202292e-07, 1.09203903e-06, -7.28180036e-06])
    initial_coeffs = fitted_params
    initial_state = np.hstack((initial_position, initial_velocity, initial_coeffs))

    # Initialize covariance matrix
    n_state = 6 + 2 * n_n * n_m
    P0 = np.zeros((n_state, n_state))
    P0[:3, :3] = np.eye(3) * (1e-3) ** 2  # Position variance: 1e-3 LU
    P0[3:6, 3:6] = np.eye(3) * (1e-6) ** 2  # Velocity variance: 1e-6 LU/s
    P0[6:, 6:] = np.diag(np.diag(full_cov_params))

    stop_at_percent = 0.5  # NOTE: to remain in linear regime!
    t_span = np.linspace(0, stop_at_percent * 55000, 100)  # 1 Hz sampling

    t, state, stm = propagate_state_and_stm(
        initial_state, fitted_params, n_n, n_m, t_span
    )

    # Initialize square root information matrix using solve, not inv
    print("Propagating and updating SRIF covariance matrix...")

    # Initialize SRIF variables
    n_state = P0.shape[0]
    n_steps = len(t)

    # Initialize square root information matrix
    R_sqrt = cholesky(np.linalg.inv(P0[:6, :6]), lower=False)

    STM_tm = np.eye(6)
    P = np.empty((6, 6, n_steps))
    P[:, :, 0] = P0[:6, :6]

    # Precompute identity matrix
    I_n = np.eye(6)

    for i in tqdm(range(1, n_steps), desc="SRIF", ncols=80):
        # Compute the STM for the current step
        Phi = stm[:6, :6, i] @ np.linalg.inv(STM_tm)
        STM_tm = stm[:6, :6, i]

        # Prediction step
        pred_matrix = R_sqrt @ np.linalg.inv(Phi)
        _, RQ = qr(pred_matrix, mode="economic")
        R_sqrt = RQ[:n_state, :n_state]

        # Covariance reconstruction
        RtR = R_sqrt.T @ R_sqrt
        P[:, :, i] = np.linalg.inv(RtR)

    print("Propagation covariance completed.")

    # Parameters
    N_samples = 10000  # Monte Carlo sample count
    MC_w_polyhedral = True
    rng = np.random.default_rng(42)
    n_state = initial_state.shape[0]

    # Sample initial conditions from P0
    initial_samples = rng.multivariate_normal(initial_state, P0, N_samples)

    # Allocate array for final states
    final_states = np.zeros((N_samples, n_state))

    if MC_w_polyhedral == True:
        # Polyhedral Model Initialization
        # Meshes from https://github.com/darioizzo/geodesyNets/tree/master/3dmeshes
        vertices, faces = mesh_utility.read_pk_file("3dmeshes/eros.pk")
        vertices, faces = np.array(vertices), np.array(faces)

        # Define asteroid density
        DENSITY = 1.0

        # Initialize the polyhedron object
        eros = Polyhedron(
            polyhedral_source=(vertices, faces),
            density=DENSITY,
            integrity_check=PolyhedronIntegrity.DISABLE,
        )

        # Create an evaluable object for gravity calculations
        evaluable_eros = GravityEvaluable(eros)

        # Polyhedral Acceleration Function
        def acceleration_poly(position):
            _, acceleration, _ = evaluable_eros(
                computation_points=position, parallel=False
            )
            return acceleration

        # Trajectory Propagation Function
        def propagate_trajectory(
            initial_position, initial_velocity, acceleration_func, t_span, method="RK45"
        ):
            def dynamics(t, state):
                position = state[:3]
                velocity = state[3:]
                acceleration = acceleration_func(position)
                if np.any(np.isnan(acceleration)):
                    return np.full(6, np.nan)  # Return NaN for invalid acceleration
                return np.hstack((velocity, acceleration))

            initial_state = np.hstack((initial_position, initial_velocity))

            sol = solve_ivp(
                dynamics,
                t_span=(t_span[0], t_span[-1]),
                y0=initial_state,
                method=method,
                t_eval=t_span,
                rtol=1e-10,
                atol=1e-10,
            )
            return sol.t, sol.y

        # Monte Carlo Propagation
        def propagate_single_sample(i, sample_state, t_span):
            # Extract position and velocity (first 6 components)
            initial_state = sample_state[:6]
            initial_position = initial_state[:3]
            initial_velocity = initial_state[3:6]

            # Propagate trajectory
            _, state_mc = propagate_trajectory(
                initial_position=initial_position,
                initial_velocity=initial_velocity,
                acceleration_func=acceleration_poly,
                t_span=t_span,
                method="RK45",
            )

            return state_mc[:, -1]  # Return final state (6D)

        # Propagate each sample in parallel
        print("Running Monte Carlo propagation with polyhedral gravity model...")
        n_state_mc = 6  # State size for polyhedral model (position and velocity only)
        final_states = np.zeros((N_samples, n_state_mc))
        results = Parallel(n_jobs=-1, backend="loky")(
            delayed(propagate_single_sample)(i, initial_samples[i], t_span)
            for i in tqdm(range(N_samples), desc="Monte Carlo (Polyhedral)")
        )
        for i, result in enumerate(results):
            final_states[i] = result

    else:
        # Function to propagate a single Monte Carlo sample
        def propagate_single_sample(i, sample_state, fitted_params, n_n, n_m, t_span):
            t_mc, state_mc, _ = propagate_state_and_stm(
                sample_state, fitted_params, n_n, n_m, t_span
            )
            return state_mc[:, -1]

        # Propagate each sample in parallel
        print("Running Monte Carlo propagation with cylindrical harmonics...")
        final_states = np.zeros((N_samples, n_state))
        results = Parallel(n_jobs=-1, backend="loky")(
            delayed(propagate_single_sample)(
                i, initial_samples[i], fitted_params, n_n, n_m, t_span
            )
            for i in tqdm(range(N_samples), desc="Monte Carlo (Cylindrical Harmonics)")
        )
        for i, result in enumerate(results):
            final_states[i] = result
    print("Monte Carlo propagation completed.")

    """
    import numpy as np
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from tqdm import tqdm

    # Function to plot cylinder
    def plot_cylinder(
        ax, center, radius, height=1.0, rotation=np.eye(3), color="gray", alpha=0.3
    ):
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(-height / 2, height / 2, 2)
        U, V = np.meshgrid(u, v)
        X = radius * np.cos(U)
        Y = radius * np.sin(U)
        Z = V

        # Apply rotation
        xyz = np.vstack([X.ravel(), Y.ravel(), Z.ravel()])
        xyz_rot = rotation @ xyz
        X_rot = xyz_rot[0].reshape(X.shape) + center[0]
        Y_rot = xyz_rot[1].reshape(Y.shape) + center[1]
        Z_rot = xyz_rot[2].reshape(Z.shape) + center[2]

        ax.plot_surface(X_rot, Y_rot, Z_rot, color=color, alpha=alpha)

    # Initialize figure
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlabel("X [LU]")
    ax.set_ylabel("Y [LU]")
    ax.set_zlabel("Z [LU]")

    # Plot cylinder
    plot_cylinder(
        ax,
        CYLINDER_CENTER,
        CYLINDER_RADIUS,
        height=0.56,
        rotation=CYLINDER_ROTATION,
        alpha=0.2,
    )

    # Real-time Monte Carlo propagation
    N_plot = min(100, N_samples)  # Limit number of trajectories for plotting speed
    for i in tqdm(range(N_plot), desc="Monte Carlo Real-Time"):
        sample_state = initial_samples[i]
        t_mc, state_mc = propagate_trajectory(
            initial_position=sample_state[:3],
            initial_velocity=sample_state[3:6],
            acceleration_func=acceleration_poly,
            t_span=t_span,
        )
        ax.plot(state_mc[0], state_mc[1], state_mc[2], lw=1, alpha=0.6, color="blue")
        plt.pause(0.01)

    plt.show()
    """

    # Compute empirical mean and covariance
    final_mean_mc = np.mean(final_states, axis=0)
    final_cov_mc = np.cov(final_states.T)

    # Extract SRIF final state and covariance
    final_mean_srif = state[:, -1]
    final_cov_srif = P[:, :, -1]

    # Plotting results
    compare_idx = np.arange(6)
    labels = [
        r"$x (LU)$",
        r"$y (LU)$",
        r"$z (LU)$",
        r"$v_x (LU/s)$",
        r"$v_y (LU/s)$",
        r"$v_z (LU/s)$",
    ]
    print("\n===== Final State Statistics Comparison =====")
    print(f"{'State':6}  |  {'Mean MC':>15}  |  {'Mean SRIF':>15}")
    print("-" * 45)
    for i, label in enumerate(labels):
        print(
            f"{label:6}  |  {final_mean_mc[i]:+15.3e}  |  {final_mean_srif[i]:+15.3e}"
        )

    print("\nStandard deviations (1σ):")
    print(f"{'State':6}  |  {'Sigma MC':>15}  |  {'Sigma SRIF':>15}")
    print("-" * 45)
    for i, label in enumerate(labels):
        sigma_mc = np.sqrt(final_cov_mc[i, i])
        sigma_srif = np.sqrt(final_cov_srif[i, i])
        print(f"{label:6}  |  {sigma_mc:15.2e}  |  {sigma_srif:15.2e}")

    final_mc_samples = final_states[:, compare_idx]
    srif_mean_plot = final_mean_srif[compare_idx]
    srif_cov_plot = final_cov_srif[np.ix_(compare_idx, compare_idx)]

    # Plot the Monte Carlo samples against the SRIF covariance
    mc_mean_plot = final_mean_mc[compare_idx]
    plot_uq_corner(final_mc_samples, mc_mean_plot, srif_mean_plot, srif_cov_plot)
    plt.show()

    # Extract 6D state (position + velocity) at final time
    mc_final_6d = final_states[:, :6]  # shape: (N_samples, 6)
    srif_mean_6d = state[:6, -1]  # shape: (6,)
    srif_cov_6d = P[:6, :6, -1]  # shape: (6,6)

    # Compute NEES
    inv_cov = np.linalg.inv(srif_cov_6d)
    diffs = mc_final_6d - srif_mean_6d[None, :]
    nees_values = np.einsum("ij,jk,ik->i", diffs, inv_cov, diffs)

    # Print NEES statistics
    print("\n===== NEES Statistics =====")
    print(f"Mean NEES: {np.mean(nees_values):.3f}")
    print(f"Median NEES: {np.median(nees_values):.3f}")
    print(f"Min NEES: {np.min(nees_values):.3f}")
    print(f"Max NEES: {np.max(nees_values):.3f}")
    print(f"Standard Deviation: {np.std(nees_values):.3f}")

    # Chi-square 95% confidence bounds for 6 DOF
    alpha = 0.05
    dof = 6
    chi2_lower = chi2.ppf(alpha / 2, dof)
    chi2_upper = chi2.ppf(1 - alpha / 2, dof)
    print(
        f"95% confidence bounds (chi2, DOF={dof}): {chi2_lower:.3f} - {chi2_upper:.3f}"
    )

    # NEES test
    mean_nees = np.mean(nees_values)
    if chi2_lower <= mean_nees <= chi2_upper:
        print(
            f"NEES test PASSED: mean NEES = {mean_nees:.3f} within 95% chi2 bounds ({chi2_lower:.3f}, {chi2_upper:.3f})"
        )
    else:
        print(
            f"NEES test FAILED: mean NEES = {mean_nees:.3f} outside 95% chi2 bounds ({chi2_lower:.3f}, {chi2_upper:.3f})"
        )

    # Plot NEES histogram
    plot_nees_histogram(nees_values, chi2_lower, chi2_upper, alpha)
    plt.show()
