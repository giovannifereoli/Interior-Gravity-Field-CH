"""
ch_normalized.py — normalized cylindrical-harmonic (CH) basis, a Kaula-type
prior, and the CH observable of the GLOBAL pt1 / pt2 density scripts with its
simulated orbit-determination (OD) covariance.

Normalized basis (α = 100: the physical choice, never lowered)
----------------------------------------------------------------
    φ̃_mn = J_m(k_mn ρ) e^(−k_mn z) {cos mφ, sin mφ} / N_mn,   k_mn = j_mn/(αR)
    N_mn = |J_{m+1}(j_mn)| / √(2 − δ_m0)

Each column has unit RMS over the αR disk (Lommel), with the same (2 − δ_m0)
factor fully-normalized SH carry.  The band is every mode with kR ≤ KR_MAX for
m < M_MAX (11 714 columns at α = 100).

Prior ("Kaula law for the plane")
---------------------------------
    P_mn = (K²/α²) e^(−2k·d0) (kR)^(−γ) w_m(k·r_s)
    w_0 = J_0² + J_1²,   w_m = J_m² − J_{m−1} J_{m+1}   (Σ ε_m w_m = 1)

The power falls with k (depth d0, slope γ) and is shared among the orders m as
for sources spread over a disk of radius r_s.  θ = (log K², log d0, γ, log r_s,
log nugget).  For the density scripts θ is fitted, by pooled marginal
likelihood, to a POPULATION of a-priori anomaly fields, never to the truth.

The CH observable and its covariance (NormalizedCH)
----------------------------------------------------
Coefficients.  The normalized coefficients of a field sampled at the cylinder
points are its prior-weighted representation c̃ = P Φ̃ᵀ (Φ̃PΦ̃ᵀ + ν)⁻¹ y on
the acceleration rows (OD senses g, not U), ν a numerical floor: a fixed
linear map M, the normalized counterpart of the truncated-SVD Φ⁺.

Covariance.  Simulated, not computed by a filter: one σ per coefficient,

    σ_mn = σ_eff / ‖φ̃_mn‖,

‖φ̃_mn‖ the norm of the mode's acceleration over the sample points — noise
over the mode's sensitivity to the data, the same form as the SH rule
σ_n ∝ (r/R*)^n / √((n+1)(2n+1)) (noise over an SH mode's acceleration on the
orbit sphere).  It rises with k (e^(−kz) attenuation) and with m (J_m is
small near the axis), while the prior falls: the two cross at the resolution
limit, as SH error and Kaula spectra do.  A coefficient is DELIVERED when
σ_mn < σ_prior,mn (σ_post/σ_prior < 1/√2, cov_analysis_SRIF.py's "resolved"
rule); the rest stay at their prior and are not handed over.  The block the
density scripts use is (M A, σ) for the delivered coefficients, with the
data-only σ (no prior in it), so the prior is not counted twice.

Diagonal is a modelling choice: over one patch single normalized coefficients
are strongly correlated.  σ_eff is therefore an effective level, calibrated
once against a real covariance analysis (see the density scripts).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize, minimize_scalar
from scipy.special import jn_zeros, jv, jvp

ALPHA = 100.0  # the physical choice; never lowered here
KR_MAX = 12.0  # spectral band kept: k ≤ KR_MAX / R  (n_max ∝ α)
M_MAX = 16  # azimuthal orders 0..M_MAX-1
R_REF = 0.12  # reference length of (kR)^(−γ); a constant factor K² absorbs
NUGGET_MIN = 1e-10  # relative variance floor of noiseless fits
PRIOR_MAXITER = 300  # marginal-likelihood evaluations of the population fit

# θ = (log K², log d0, γ, log r_s, log nugget); nugget is a variance RELATIVE to
# each block's RMS², so U and g rows get the same fractional misfit allowance.
THETA_LO = np.array([-40.0, np.log(1e-3), -1.0, np.log(1e-2), np.log(NUGGET_MIN)])
THETA_HI = np.array([10.0, np.log(1.0), 6.0, np.log(10.0), 0.0])
THETA0 = np.array([np.log(1e-3), np.log(0.06), 1.0, np.log(0.2), np.log(NUGGET_MIN)])
FREE_KAULA = np.array([0, 1, 2, 3])  # K², d0, γ, r_s
FREE_FLAT = np.array([0])  # K²


# ═══════════════════════════════════════════════════════════════════════════
# THE NORMALIZED BASIS
# ═══════════════════════════════════════════════════════════════════════════


def mode_table(alpha, kr_max=KR_MAX, m_max=M_MAX):
    """Bessel zeros j_mn ≤ α·kr_max, per order: a fixed band in k for every α.
    One jn_zeros call per m (G.cyl_basis calls it once per (m, n))."""
    out = []
    for m in range(m_max):
        nz = int(alpha * kr_max / np.pi + m / 2 + 3)
        j = jn_zeros(m, nz)
        out.append(j[j <= alpha * kr_max])
    return out


def normalization(m, j):
    """Unit RMS of J_m(k ρ){cos,sin}(mφ) over the αR disk."""
    return np.abs(jv(m + 1, j)) * (1.0 if m == 0 else 1.0 / np.sqrt(2.0))


def basis_block(m, j, alpha, cyl, obs):
    """
    Normalized order-m columns at `obs`, stacked [U; ax; ay; az] in the global
    frame exactly like G.cyl_basis (cos columns, then sin; m = 0 has no sin
    column — it is identically zero, and G.cyl_basis carries it as a zero
    column).  Returns (B (4N, n_cols), k per column).
    """
    tp = (obs - cyl.center) @ cyl.rot()
    rho, phi, z = np.hypot(tp[:, 0], tp[:, 1]), np.arctan2(tp[:, 1], tp[:, 0]), tp[:, 2]
    k = j / (alpha * cyl.radius)
    N = normalization(m, j)
    x = np.outer(rho, k)
    ez = np.exp(-np.outer(z, k))
    Jm = jv(m, x) * ez / N
    dJ = jvp(m, x) * ez / N
    c, s = np.cos(m * phi)[:, None], np.sin(m * phi)[:, None]
    cp, sp = np.cos(phi)[:, None], np.sin(phi)[:, None]
    cols = []
    for tc, ts in ((c, s), (s, -c))[: 1 if m == 0 else 2]:
        a_r = k * dJ * tc
        a_f = -(m / (rho[:, None] + 1e-14)) * Jm * ts
        a_z = -k * Jm * tc
        ax, ay = a_r * cp - a_f * sp, a_r * sp + a_f * cp
        loc = np.stack([ax, ay, a_z], axis=-1) @ cyl.rot().T
        cols.append(np.vstack([Jm * tc, loc[..., 0], loc[..., 1], loc[..., 2]]))
    return np.hstack(cols), np.tile(k, len(cols))


def build_blocks(alpha, cyl, obs):
    """One (B, k) block per order m: B is (4N, n_cols) in [U; ax; ay; az]."""
    return [basis_block(m, j, alpha, cyl, obs) for m, j in enumerate(mode_table(alpha))]


def g_rows(blocks, n):
    """The acceleration rows of every block (drops the N potential rows)."""
    return [(B[n:], k) for B, k in blocks]


# ═══════════════════════════════════════════════════════════════════════════
# THE PRIOR AND THE DUAL SOLVE
# ═══════════════════════════════════════════════════════════════════════════


def order_share(m, x):
    """w_m(x): share of order m for sources uniform in a disk of radius r_s."""
    if m == 0:
        return jv(0, x) ** 2 + jv(1, x) ** 2
    return np.maximum(jv(m, x) ** 2 - jv(m - 1, x) * jv(m + 1, x), 0.0)


def kaula_prior(theta, m, k, alpha, R=R_REF):
    lK, ld, g, lr = theta[:4]
    return (
        np.exp(lK) / alpha**2 * np.exp(-2.0 * k * np.exp(ld)) * (k * R) ** (-g)
        * order_share(m, k * np.exp(lr))
    )


def flat_prior(theta, m, k, alpha, R=R_REF):
    """White prior (equal variance per normalized mode) — the minimum-norm fit."""
    return np.full_like(k, np.exp(theta[0]) / alpha**2)


def prior_gram(blocks, P):
    """K_p = Φ̃ P Φ̃ᵀ, accumulated one order at a time."""
    return sum((B * p) @ B.T for (B, _), p in zip(blocks, P))


def row_scale(y):
    n = len(y) // 4
    return np.repeat([np.sqrt(np.mean(y[i * n : (i + 1) * n] ** 2)) for i in range(4)], n)


class DualFit:
    """c = P Φ̃ᵀ (Φ̃ P Φ̃ᵀ + Σ_n)⁻¹ y, by blocks of columns (one per order m)."""

    def __init__(self, blocks, y, theta, prior=kaula_prior, alpha=ALPHA, nugget_row=None):
        self.blocks, self.y, self.theta, self.prior, self.alpha = blocks, y, theta, prior, alpha
        self.P = [prior(theta, m, k, alpha) for m, (_, k) in enumerate(blocks)]
        K = prior_gram(blocks, self.P)
        w = row_scale(y) if nugget_row is None else nugget_row
        nug, d = max(np.exp(theta[4]), NUGGET_MIN), np.diag_indices_from(K)
        for _ in range(6):
            Kj = K.copy()
            Kj[d] += nug * w**2
            try:
                self.cf = cho_factor(Kj, lower=True, overwrite_a=True)
                break
            except np.linalg.LinAlgError:
                nug *= 10.0
        else:
            raise np.linalg.LinAlgError("Φ̃PΦ̃ᵀ not positive definite at any nugget")
        self.nugget = nug
        self.w = cho_solve(self.cf, y)

    def nlml(self):
        return 0.5 * self.y @ self.w + np.log(np.diag(self.cf[0])).sum()

    def predict(self, blocks_test):
        return sum((Bt * p) @ (B.T @ self.w) for (Bt, _), (B, _), p in zip(blocks_test, self.blocks, self.P))

    def coefficients(self):
        return [p * (B.T @ self.w) for (B, _), p in zip(self.blocks, self.P)]

    def posterior_ratio(self):
        """σ_post/σ_prior per coefficient: 1 = data say nothing, → 0 = resolved."""
        Lc = self.cf[0]
        out = []
        for (B, _), p in zip(self.blocks, self.P):
            X = solve_triangular(Lc, B, lower=True)
            out.append(np.sqrt(np.clip(1.0 - p * (X**2).sum(0), 0.0, 1.0)))
        return out


def fit_hyper(blocks, y, prior, theta0, free, maxiter=500, alpha=ALPHA, nugget_row=None):
    """Maximize the marginal likelihood over the `free` entries of θ.  With
    `nugget_row` = the per-row noise σ and θ[4] = 0, K carries the actual
    sample-noise covariance instead of a relative nugget."""
    theta0 = np.array(theta0, float)

    def full(t):
        th = theta0.copy()
        th[free] = np.clip(t, THETA_LO[free], THETA_HI[free])
        return th

    def f(t):
        try:
            return DualFit(blocks, y, full(t), prior, alpha=alpha, nugget_row=nugget_row).nlml()
        except np.linalg.LinAlgError:
            return 1e30

    r = minimize(f, theta0[free], method="Nelder-Mead",
                 options=dict(maxiter=maxiter, maxfev=maxiter, xatol=1e-3, fatol=1e-3))
    return full(r.x), r


def fit_population_prior(blocks, Y, alpha=ALPHA, theta0=THETA0, maxiter=PRIOR_MAXITER,
                         nugget=NUGGET_MIN, free=FREE_KAULA):
    """
    Kaula hyperparameters from a POPULATION of fields, not from the truth.

    Y (n_rows, n_draws): one noiseless anomaly field per column, on the rows of
    `blocks`.  Maximizes the pooled marginal likelihood
        Σ_d ½ y_dᵀ K⁻¹ y_d + (n_draws/2) log det K,   K = Φ̃PΦ̃ᵀ + nugget·I
    over the `free` entries of θ (default K², d0, γ, r_s; FREE_FLAT = the
    amplitude only, the shape held at theta0) on unit-RMS data, then restores
    the scale in K².
    """
    sc = float(np.sqrt(np.mean(Y**2)))
    Ys = Y / sc
    nd = Ys.shape[1]
    free = np.asarray(free)
    th0 = np.array(theta0, float)  # K² entry: the start, in unit-RMS units

    def full(t):
        th = th0.copy()
        th[free] = np.clip(t, THETA_LO[free], THETA_HI[free])
        return th

    if list(free) == [0]:
        # amplitude only: K = K²·K_s + nugget with the shape's K_s fixed, so one
        # eigendecomposition gives the likelihood in closed form for every K²
        th = th0.copy()
        th[0] = 0.0
        lam, U = np.linalg.eigh(
            prior_gram(blocks, [kaula_prior(th, m, k, alpha) for m, (_, k) in enumerate(blocks)])
        )
        lam = np.clip(lam, 0.0, None)
        q = np.sum((U.T @ Ys) ** 2, axis=1)

        def g(la):
            v = np.exp(la) * lam + nugget
            return 0.5 * np.sum(q / v) + 0.5 * nd * np.sum(np.log(v))

        r = minimize_scalar(g, bounds=(THETA_LO[0], THETA_HI[0]), method="bounded",
                            options=dict(xatol=1e-4))
        th[0] = r.x + 2.0 * np.log(sc)
        th[4] = np.log(NUGGET_MIN)
        return th, r

    def f(t):
        th = full(t)
        K = prior_gram(blocks, [kaula_prior(th, m, k, alpha) for m, (_, k) in enumerate(blocks)])
        K[np.diag_indices_from(K)] += nugget
        try:
            cf = cho_factor(K, lower=True, overwrite_a=True)
        except np.linalg.LinAlgError:
            return 1e30
        return 0.5 * np.sum(Ys * cho_solve(cf, Ys)) + nd * np.log(np.diag(cf[0])).sum()

    r = minimize(f, th0[free], method="Nelder-Mead",
                 options=dict(maxiter=maxiter, maxfev=maxiter, xatol=1e-3, fatol=1e-3))
    th = full(r.x)
    th[0] += 2.0 * np.log(sc)
    th[4] = np.log(NUGGET_MIN)
    return th, r


# ═══════════════════════════════════════════════════════════════════════════
# THE CH OBSERVABLE AND ITS SIMULATED COVARIANCE
# ═══════════════════════════════════════════════════════════════════════════


class NormalizedCH:
    """
    One cylinder's normalized CH observable: which coefficients are delivered,
    the map from field samples to them, and their σ.

    cyl, obs    the cylinder and its N sample points
    Y           (3N, n_draws) population of anomaly ACCELERATION fields at obs
                (fits the prior; never the truth)
    sigma_eff   effective noise level [acceleration units]: σ_mn = σ_eff/‖φ̃_mn‖

    Attributes
      op          (r, 4N) map from a [U; ax; ay; az] field vector to the r
                  delivered coefficients (zero on the U rows)
      sigma       (r,) their 1σ (data only)
      m, kR       (r,) order and k·R of each delivered coefficient
      m_all, kR_all, sig_prior_all, sig_data_all   the same for every column
      theta       Kaula hyperparameters (population fit of the `free` ones)
    """

    def __init__(self, cyl, obs, Y, sigma_eff, alpha=ALPHA, theta0=THETA0,
                 maxiter=PRIOR_MAXITER, keep_basis=False, free=FREE_KAULA):
        n = len(obs)
        self.n, self.alpha = n, alpha
        blocks = g_rows(build_blocks(alpha, cyl, obs), n)
        self.theta, self.prior_fit = fit_population_prior(
            blocks, Y, alpha, theta0, maxiter, free=free
        )
        P = [kaula_prior(self.theta, m, k, alpha) for m, (_, k) in enumerate(blocks)]
        K = prior_gram(blocks, P)
        K[np.diag_indices_from(K)] += NUGGET_MIN * np.mean(np.diag(K))
        cf = cho_factor(K, lower=True, overwrite_a=True)
        B = np.hstack([b for b, _ in blocks])
        p = np.concatenate(P)
        self.m_all = np.concatenate([np.full(len(k), m) for m, (_, k) in enumerate(blocks)])
        self.kR_all = np.concatenate([k for _, k in blocks]) * cyl.radius
        self.sig_prior_all = np.sqrt(p)
        self.sens_all = np.linalg.norm(B, axis=0)
        self.n_coef = B.shape[1]
        self._B, self._p, self._cf = (B, p, cf) if keep_basis else (None, None, None)
        self.set_level(sigma_eff, B, p, cf)

    def set_level(self, sigma_eff, B=None, p=None, cf=None):
        """(Re)select the delivered coefficients at noise level `sigma_eff`."""
        B = self._B if B is None else B
        p = self._p if p is None else p
        cf = self._cf if cf is None else cf
        if B is None:
            raise ValueError("built without keep_basis: the level is fixed")
        self.sigma_eff = float(sigma_eff)
        self.sig_data_all = self.sigma_eff / self.sens_all
        keep = self.sig_data_all < self.sig_prior_all
        self.keep = keep
        X = cho_solve(cf, B[:, keep])  # (3N, r)
        self.op = np.zeros((int(keep.sum()), 4 * self.n))
        self.op[:, self.n:] = p[keep][:, None] * X.T
        self.sigma = self.sig_data_all[keep]
        self.m, self.kR = self.m_all[keep], self.kR_all[keep]
        self.n_delivered = int(keep.sum())
        return self

    def sig_post_all(self):
        """Simulated posterior σ of every coefficient: (1/σ_prior² + 1/σ_data²)^(−1/2)."""
        return 1.0 / np.sqrt(1.0 / self.sig_prior_all**2 + 1.0 / self.sig_data_all**2)
