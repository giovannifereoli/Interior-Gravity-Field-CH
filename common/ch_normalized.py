"""
ch_normalized.py — normalized cylindrical-harmonic (CH) basis and STEP 1 of the
GLOBAL pt1 / pt2 density scripts: the simulated OD solution for the CH
coefficients of one cylinder.

The two steps
-------------
  STEP 1 (simulated OD, this module): acceleration samples g at N points,
         white noise σ_g on each component  →  CH coefficients ĉ and their
         full covariance Σ_c (least squares).
  STEP 2 (the density scripts): ĉ, Σ_c  →  mascon masses / positions.

Normalized basis (α = 100: the physical choice, never lowered)
----------------------------------------------------------------
    φ̃_mn = J_m(k_mn ρ) e^(−k_mn z) {cos mφ, sin mφ} / N_mn,   k_mn = j_mn/(αR)
    N_mn = |J_{m+1}(j_mn)| / √(2 − δ_m0)

Each column has unit RMS over the αR disk (Lommel), with the same (2 − δ_m0)
factor fully-normalized SH carry.

Field truncation (the CH counterpart of truncating SH at degree L)
-------------------------------------------------------------------
Like any harmonic series, the CH series is cut at a finite set of modes.  The
cut has to hold for the field the OD actually sees — the WHOLE acceleration in
the cylinder, body included, not only the anomaly — because a real OD with CH
dynamics would carry whatever the set drops as unmodelled acceleration.  It
runs along the two indices.

  kR — at α = 100 consecutive radial modes differ in k by π/(αR), ~30× finer
       than a cylinder of radius R can tell apart: neighbouring modes look the
       same over the data, and keeping them all gives coefficients the data
       cannot separate (condition ~1e16).  So per order the set takes the
       Bessel zero nearest α·kR for kR in KR_SET: two smooth modes (kR = 0.25,
       0.5) that carry the body's field, then one per unit step up to 8 for the
       near-surface structure.  α = 100 and the normalization are unchanged.
  m  — orders 0 … M_MAX − 1.

Criterion: the step-1 fit of the noise-free TOTAL field (body + anomalies),
predicted at 3000 held-out points in the cylinder, must miss the acceleration
by < 1% of |g| everywhere.  Worst over pt1's cylinder and pt2's six, N = 500
samples each:

    set                         coeffs   max |Δg|/|g|   99th pct   condition
    m < 3, kR = 1…8                40       106 %         41 %       4e3
    m < 4, kR = ¼, ½, 1…8          70       1.8 %         0.8 %      7e6
    m < 5, kR = ¼, ½, 1…8          90       1.2 %         0.3 %      3e8
    m < 6, kR = ¼, ½, 1…8         110       0.53 %        0.13 %     1e10  ← this set
    m < 6, kR = ½, 1…8             99        25 %         3.6 %      4e7

Without kR = ¼ the body's field is lost (the last row).  With this set the
dropped total field is ≤ 0.21 σ_g and the dropped anomaly field ≤ 0.014 σ_g;
the largest misses sit at the bottom rim of the cylinder, where the samples
are sparsest (at N = 200 the same set reaches 1.6 %).  The density scripts
recompute this check every run (their `step1_check`, TABLE S1, figure
*_step1_check.pdf).

Coefficients and covariance
---------------------------
With B = U S Vᵀ the (3N, n_c) normalized columns at the samples (acceleration
rows only — OD senses g, not U):

    ĉ = V S⁻¹ Uᵀ g,     Σ_c = σ_g² V S⁻² Vᵀ.

Step 2 fits the mascons to ĉ with the full Σ_c (generalized least squares).
It does so through the whitened coefficients w = S Vᵀ ĉ / σ_g = Uᵀ g / σ_g,
whose covariance is the identity: `op` maps a field vector to w, `sigma` is 1.
`to_coef` maps w back to ĉ and `coef_sigma` = √diag Σ_c, for the figures.
"""

from __future__ import annotations

import numpy as np
from scipy.special import jn_zeros, jv, jvp

ALPHA = 100.0  # the physical choice; never lowered here
M_MAX = 6  # azimuthal orders 0..M_MAX-1 (field truncation, see above)
KR_SET = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)  # one radial mode per k·R


# ═══════════════════════════════════════════════════════════════════════════
# THE NORMALIZED BASIS
# ═══════════════════════════════════════════════════════════════════════════


def mode_set(alpha=ALPHA, m_max=None, kr_set=None):
    """Per order m: the Bessel zeros j_mn nearest α·kR for every kR in kr_set
    (the module's M_MAX, KR_SET unless given)."""
    m_max = M_MAX if m_max is None else m_max
    targets = alpha * np.asarray(KR_SET if kr_set is None else kr_set, float)
    out = []
    for m in range(m_max):
        j = jn_zeros(m, int(targets.max() / np.pi + m / 2 + 3))
        out.append(np.unique(j[np.argmin(np.abs(j[:, None] - targets[None, :]), axis=0)]))
    return out


def normalization(m, j):
    """Unit RMS of J_m(k ρ){cos,sin}(mφ) over the αR disk."""
    return np.abs(jv(m + 1, j)) * (1.0 if m == 0 else 1.0 / np.sqrt(2.0))


def basis_block(m, j, alpha, cyl, obs):
    """
    Normalized order-m columns at `obs`, stacked [U; ax; ay; az] in the global
    frame (cos columns, then sin; m = 0 has no sin column — it is identically
    zero).  Returns (B (4N, n_cols), k per column).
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


def design(cyl, obs, alpha=ALPHA):
    """Acceleration rows (3N, n_c) of the whole set at `obs`, plus each
    column's order m and wavenumber k."""
    n = len(obs)
    blocks = [basis_block(m, j, alpha, cyl, obs) for m, j in enumerate(mode_set(alpha))]
    B = np.hstack([b[n:] for b, _ in blocks])
    m = np.concatenate([np.full(len(k), m) for m, (_, k) in enumerate(blocks)])
    return B, m, np.concatenate([k for _, k in blocks])


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — THE SIMULATED OD SOLUTION FOR ONE CYLINDER
# ═══════════════════════════════════════════════════════════════════════════


class CHSolution:
    """
    Least-squares CH coefficients of one cylinder's acceleration samples.

    cyl, obs    the cylinder and its N sample points
    sigma_g     white noise per acceleration component [acceleration units]

    Attributes
      op          (n_c, 4N) field vector [U; ax; ay; az] → whitened
                  coefficients w (step 2's data, covariance = identity)
      sigma       (n_c,) ones
      to_coef     (n_c, n_c) w → ĉ
      coef_sigma  (n_c,) √diag Σ_c
      cond        condition number of B
      m, kR       (n_c,) order and k·R of each coefficient
    """

    def __init__(self, cyl, obs, sigma_g, alpha=ALPHA):
        n = len(obs)
        self.cyl, self.n, self.alpha, self.sigma_g = cyl, n, alpha, float(sigma_g)
        B, self.m, k = design(cyl, obs, alpha)
        U, s, Vt = np.linalg.svd(B, full_matrices=False)
        self.op = np.hstack([np.zeros((len(s), n)), U.T / self.sigma_g])
        self.sigma = np.ones(len(s))
        self.to_coef = (Vt.T / s) * self.sigma_g
        self.coef_sigma = np.linalg.norm(self.to_coef, axis=1)
        self.cond = float(s[0] / s[-1])
        self.kR = k * cyl.radius
        self.n_coef = B.shape[1]

    def coefficients(self, field):
        """ĉ of a field vector [U; ax; ay; az] at the samples (noise-free)."""
        return self.to_coef @ (self.op @ field)

    def accel(self, c, pts):
        """Acceleration (M, 3) of coefficients c at points pts."""
        return (design(self.cyl, pts, self.alpha)[0] @ c).reshape(3, -1).T
