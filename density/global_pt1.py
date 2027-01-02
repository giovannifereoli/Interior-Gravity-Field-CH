"""
Interior-density recovery: Spherical Harmonics vs Spherical + Cylindrical Harmonics
===================================================================================
Author: Giovanni Fereoli / experiment build

Question
--------
Can SH + CH recover INTERIOR density better than SH alone, because cylindrical
harmonics sit close to the surface and carry localized information that global
spherical harmonics smear out?

Model — a SCALED CONSTANT-DENSITY BULK plus localized anomalies
---------------------------------------------------------------
The interior is not a cloud of mascons summing to the total mass; it is the
shape model's constant-density polyhedron, scaled by β̃, plus a few mascons
carrying the departures from homogeneity:

    U_T(r) = β̃ · U_CD(r) + Σ_j β_j · U_pt(r; p_j),     β_j = m_j / M* ,

with M* = GM known from tracking (= 1 in normalized units).  The mass budget
fixes the bulk scale outright, β̃ = 1 − Σ_j β_j, so β̃ is NOT an independent
unknown, total mass is exact by construction, and the old "Σβ = 1 known to σ_M"
pseudo-observation disappears.  The estimated vector is β = {β_j}: positive is
an over-dense concentration, negative a deficit.  Only m_j = Δρ_j v_j enters the
field, so the mass FRACTION, not the density contrast, is identifiable.

Substituting β̃ isolates the discrepancy the estimator actually fits,

    ΔU(r) = U_T(r) − U_CD(r) = Σ_j β_j [ U_pt(r; p_j) − U_CD(r) ] ,

so every design column is a CONTRAST against the homogeneous body.  Eros here
carries one shallow anomaly under the +z pole (the CH target, whose position is
recovered too) and two deep ones in the lobes.

Mechanism
---------
A deep anomaly is a low-degree feature that SH constrains well.  A small
near-surface anomaly writes mostly into HIGH-degree coefficients, truncated and
noisy from orbit, so SH is nearly blind to it and it stays degenerate with the
bulk.  Interior CH converge inside the Brillouin sphere down to the surface,
where exterior SH diverges; low-altitude data over a cylinder above the anomaly
injects exactly the local information SH lacks.

Both observables are LINEAR in β, so mass recovery is a linear Gaussian inverse
problem with an exact posterior covariance.  Position is nonlinear, handled by a
linearized (Fisher) covariance.

Truth / units
-------------
Eros shape (`meshes/eros.pk`), normalized units (LU), M* = 1.  Bulk observables
are computed once to machine precision: Stokes coefficients by exact tetrahedral
quadrature of the solid harmonics (the integrand is a polynomial), near-surface
field by polyhedral_gravity.

Two observables (both fitted as DISCREPANCIES from the constant-density model)
------------------------------------------------------------------------------
  A (SH)    : fully-normalized C̄_nm, S̄_nm, degree 1..L_SH, from tracking.  No
              total-mass row — the budget is structural, β̃ = 1 − Σβ.  Degree 1
              is the centre-of-mass offset from the centre of figure (the bulk
              centroid sits at the origin), i.e. Σ β_j p_j up to normalization.
  B (SH+CH) : plus the CH coefficients of the near-surface field in a
              cylinder above the anomaly, in two steps.  STEP 1 (simulated
              OD, ch_normalized.CHSolution): the acceleration at N points with
              white noise σ_g → least-squares NORMALIZED CH coefficients (α =
              100, m < 6, one radial mode per kR = ¼, ½, 1…8: 110) and their
              full covariance.  The set fits the TOTAL field to < 1% of |g|
              everywhere in the cylinder (`step1_check`, TABLE S1, fig 4c).
              STEP 2 (here): the mascons fitted to those coefficients with that
              covariance.

Noise (see NOISE MODEL)
-----------------------
ONE back-of-envelope Doppler OD budget for both blocks: σ_v per count of Δt
turned into acceleration estimates over track segments as long as the altitude.
SH: the tracking time at the SH_R_HOME_KM home orbit → σ(C̄nm) per degree
(diagonal on a uniformly covered sphere).  CH: OD_N_PASS low passes 3 km over
each cylinder → white σ_g on the samples.  EQUAL TIME: the SH block is credited
with OD_HOME_DAYS plus the whole duration of every sortie the CH block flies, so
SH alone and SH+CH spend the same days tracking.  Neither depends on the truth.  The analytic
covariance and the Monte-Carlo fits are fed the SAME (A, σ) blocks, so they
describe one estimator.

Experiments
-----------
  1. MASS FRACTION.  Posterior σ on each β_j and on the derived β̃, in all three
     observation models: the global field alone, the near-surface patch alone,
     and the joint fit.  The third model is what the pair is for; the SECOND is
     what makes the pair interpretable, because it separates "the patch adds
     information" from "the patch is simply better data" — see the reach map,
     where SH is a broad flat field and CH one sharp peak.
  2. POSITION.  The near-surface anomaly's location, linearized covariance.

  Limitation, stated rather than hidden: experiment 1 holds the positions at
  the truth and experiment 2 holds the masses at the truth.  A survey knows
  neither, so both are conditional (optimistic) answers.  TABLE 2b puts (β, p)
  in one Fisher at the nominal interior and prints the free/known inflation.

  Truth sizes are bounded by Eros' measured COM−COF offset (13–52 m, NEAR):
  |Σ β_j p_j| ≤ COM_COF_MAX, which caps the anomalies at a few tenths of a per
  cent of M*.

Formulae
--------
SH (exterior) unit-mass Stokes basis, mass at (r,φ,λ), ref radius R*:
    {C̄,S̄}_nm = (1/(2n+1)) (r/R*)^n P̄_nm(sinφ) {cos,sin}(mλ)
CH (interior) basis in a cylinder (axis ẑ, radius R_cyl, extension α):
    U_mn = J_m(k_mn ρ) e^{-k_mn z} {cos,sin}(mφ),   k_mn = j_{m,n}/(α R_cyl)
Point mass at p:  U = Gm/|x-p|,  g = -Gm (x-p)/|x-p|³   (G = 1 in LU).
Constant-density bulk, unit mass:
    C̄_nm = (1/((2n+1) Vol)) ∫_body (r/R*)^n P̄_nm cos mλ dV.
"""

from __future__ import annotations
import os, math, io, time, warnings, unicodedata, contextlib
from dataclasses import dataclass
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import os as _os, sys as _sys  # shared modules live in <repo>/common
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "common"))
if __name__ == "__main__" and _os.path.isdir(_os.path.join(_ROOT, "common")):
    _os.chdir(_ROOT)  # data paths are relative to the repo root (not in a copy run elsewhere)
import figstyle as FIG  # shared figure style (MCMC journal look)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
from scipy.optimize import least_squares

import ch_normalized as CHN  # normalized CH basis + step 1 (simulated OD) of the CH block

import mesh_utility

try:
    import trimesh

    _HAVE_TRIMESH = True
except Exception:
    _HAVE_TRIMESH = False

try:
    from polyhedral_gravity import Polyhedron, PolyhedronIntegrity, GravityEvaluable

    _HAVE_PG = True
except Exception:
    _HAVE_PG = False


# ── plotting ────────────────────────────────────────────────────────────────
# Okabe-Ito, the standard colour-vision-deficiency-safe qualitative palette.
# The previous set paired #E6001A with #1a9641 — red against green, which is
# exactly the pair deuteranopes and protanopes cannot separate, and those two
# carried "SH+CH" and "truth draws" in adjacent plot elements.  Order here is
# by ROLE, not by hue, so every existing COLOR[i] keeps its meaning:
#   0 vermillion   the CH / "with cylinder" case
#   1 orange       truth markers, second configuration
#   2 blue         the SH-only baseline
#   3 bluish green third configuration, truth draws
#   4 purple       spare / accents
#   5 sky blue     sixth series (the CH patch curves in pt2 fig 5)
COLOR = [FIG.VERMILLION, FIG.ORANGE, FIG.BLUE, FIG.GREEN, FIG.PURPLE, FIG.SKY]
# ── the observation models, named once ──────────────────────────────────────
# Every table column, every curve and every Monte-Carlo output in this file is
# keyed by one of these, and pt2 keys its own (longer) list the same way.  The
# THIRD case is the one that makes the other two legible: SH+CH beating SH says
# the patch adds something, but only CH ALONE says what the patch is — a
# local instrument that outperforms the entire global field where it looks and
# loses to it everywhere else.  Reading the pair without it invites the wrong
# conclusion, that CH is simply better data.
SH_ONLY, CH_ONLY, SH_CH = "SH", "CH", "SH + CH"
CASES = (SH_ONLY, CH_ONLY, SH_CH)
# SH keeps the blue it has always had (the "no cylinder" baseline) and SH+CH the
# vermillion ("with cylinder").  CH-only has been through the palette: the
# Okabe-Ito purple read as pink against the vermillion, and the green read as
# green.  It now takes a DEEP VIOLET, which is dark and saturated enough not to
# be confused with either the mid blue or the vermillion, and is separable under
# the common colour-vision deficiencies (it differs from both in lightness as
# well as in hue, so it survives greyscale too).
CH_VIOLET = FIG.VIOLET
CASE_COLOR = {SH_ONLY: COLOR[2], CH_ONLY: CH_VIOLET, SH_CH: COLOR[0]}
CASE_MARKER = {SH_ONLY: "o", CH_ONLY: "^", SH_CH: "s"}
CASE_LS = {SH_ONLY: "-", CH_ONLY: ":", SH_CH: "--"}
# Dash pattern per model for the PREDICTED covariance ellipses, which are all
# drawn black (colour there means the cloud a model produced, not the model).
LS_OF_CASE = {SH_ONLY: "-", CH_ONLY: "-.", SH_CH: ":"}


def case_blocks(A_sh, sig_sh, A_ch, sig_ch):
    """
    The three observation models, as the (design, sigma) block lists every
    estimator in this file consumes.  One definition, so the mass fit, the
    position fit, the detection sweep and the L_SH sweep cannot drift apart on
    what "CH only" means.
    """
    return {
        SH_ONLY: [(A_sh, sig_sh)],
        CH_ONLY: [(A_ch, sig_ch)],
        SH_CH: [(A_sh, sig_sh), (A_ch, sig_ch)],
    }


# structural elements (cylinder outlines and their labels), kept clear of the
# data colours above
ACCENT = FIG.WINE
# Filename stem for every figure this module writes.  A variant script can
# reassign it so its figures land beside these instead of overwriting them.
PREFIX = "global_"
FIG_DIR = "figures/global_pt1"  # this script's figures
# Figure style (fonts, sizes, colours, grids) comes from figstyle, shared with every
# script of the repository and with the MCMC repository: figures are drawn at their
# printed size (FIG.COL_W / FIG.TXT_W) with 7-8 pt Computer Modern text.
# USE_TEX mirrors figstyle's renderer (FIGSTYLE_TEX=1 selects real LaTeX).
USE_TEX = FIG.USE_TEX
# Legacy multiplier of explicit text sizes, kept at 1 for modules that still read it.
FONT_SCALE = 1.0

G = 1.0  # gravitational constant in normalized units
G_SI = 6.67430e-11  # polyhedral_gravity works in SI; divided out to get G = 1
SEP = "=" * 70
# Lowest SH degree observed.  Degree 1 (C̄10, C̄11, S̄11) is the centre-of-mass
# offset from the origin — the centre of FIGURE for the constant-density bulk —
# so it measures Σ β_j p_j directly.  OD + landmark navigation delivers it.
SH_LMIN = 1


# NOTE: incosistency on how MC is used and results plotted. ls_fit_once used just in mc. avoid montecarlo come one over noise..
# also how analytical covafiance, fisher prior, MC inconsitnet..
# NOTE: avoid MC at all if it is on realization measurement....
# NOTE: maybe figure 2 emulatye figure 3 and put the sweep on its own...

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 0 — SHAPE
# ═══════════════════════════════════════════════════════════════════════════


def load_eros(path="meshes/eros.pk"):
    V, F = mesh_utility.read_pk_file(path)
    V, F = np.asarray(V, float), np.asarray(F, int)
    tm = trimesh.Trimesh(V, F, process=False) if _HAVE_TRIMESH else None
    R_brillouin = float(np.linalg.norm(V, axis=1).max())
    return V, F, tm, R_brillouin


def inside_body(tm, V, F, P):
    """Boolean mask: which points are inside the closed shape."""
    if tm is not None:
        return tm.contains(P)
    # crude fallback: inside the mean radius (only used if trimesh missing)
    return np.linalg.norm(P, axis=1) < np.linalg.norm(V, axis=1).mean()


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — SPHERICAL-HARMONIC (Stokes) OBSERVABLE
# ═══════════════════════════════════════════════════════════════════════════


def fully_normalized_legendre_v(nmax: int, x) -> np.ndarray:
    """Vectorized `fully_normalized_legendre`: same recursions, (nmax+1, nmax+1, N)."""
    x = np.atleast_1d(np.asarray(x, float))
    P = np.zeros((nmax + 1, nmax + 1, x.size))
    P[0, 0] = 1.0
    if nmax == 0:
        return P
    sx = np.sqrt(np.maximum(0.0, 1.0 - x * x))
    for m in range(1, nmax + 1):
        f = math.sqrt((2.0 * m + 1.0) / (2.0 * m))
        if m == 1:
            # the (2 - delta_0m) step: geodesy Pbar_11 = sqrt(3) sx, not
            # sqrt(3/2) sx.  Without it every m > 0 is short by sqrt(2) and the
            # addition theorem fails, so the coefficients are not 4pi-normalized.
            f *= math.sqrt(2.0)
        P[m, m] = f * sx * P[m - 1, m - 1]
    for m in range(0, nmax):
        P[m + 1, m] = math.sqrt(2.0 * m + 3.0) * x * P[m, m]
    for m in range(0, nmax + 1):
        for n in range(m + 2, nmax + 1):
            a = math.sqrt(((2 * n + 1) * (2 * n - 1)) / ((n - m) * (n + m)))
            b = math.sqrt(
                ((2 * n + 1) * (n + m - 1) * (n - m - 1))
                / ((2 * n - 3) * (n - m) * (n + m))
            )
            P[n, m] = a * x * P[n - 1, m] - b * P[n - 2, m]
    return P


def fully_normalized_legendre(nmax: int, x: float) -> np.ndarray:
    """
    Scalar case of `fully_normalized_legendre_v`, as (nmax+1, nmax+1).

    A wrapper, not a second implementation: the two carried the same three
    recursions line for line, differing only in `math` vs `np`.  Two copies of
    a normalization recursion is exactly where a silent convention bug hides —
    the sqrt(2) at m = 1 had to be patched in both, and a future edit to one
    would not have shown up until the coefficients were wrong.
    """
    return fully_normalized_legendre_v(nmax, x)[..., 0]


def sh_stokes_basis(pts, Lmin, Lmax, Rref):
    """
    Vectorized `sh_stokes_of_point`: row i is the unit-mass Stokes signature of a
    point mass at pts[i], in the SAME coefficient order.  (N, n_coeff)
    """
    pts = np.atleast_2d(np.asarray(pts, float))
    r = np.linalg.norm(pts, axis=1)
    lam = np.arctan2(pts[:, 1], pts[:, 0])
    Pb = fully_normalized_legendre_v(Lmax, pts[:, 2] / r)
    # cos/sin(m*lam) depend on m alone, but the loop below visits each m once
    # per degree n >= m, so the inner trig was being recomputed up to Lmax times
    # over.  Building the tables once is bit-identical (same arguments, same
    # function) and is ~30% of this routine, which the position fit calls once
    # per residual evaluation.  NOTE: (r/Rref)**n stays inside the loop with a
    # PYTHON int exponent — hoisting it as x ** arange(...) takes a different
    # numpy code path and shifts the last bits of the coefficients.
    ml = np.arange(Lmax + 1)[:, None] * lam[None, :]
    cosm, sinm = np.cos(ml), np.sin(ml)
    out = np.empty((r.size, sum(2 * (n + 1) for n in range(Lmin, Lmax + 1))))
    k = 0
    for n in range(Lmin, Lmax + 1):
        # 1/(2n+1) is the addition-theorem factor in the standard (4pi-
        # normalized, geodesy/OD) definition of a Stokes coefficient
        rr = (r / Rref) ** n / (2 * n + 1)
        for m in range(0, n + 1):
            base = rr * Pb[n, m]
            out[:, k] = base * cosm[m]
            k += 1
            out[:, k] = base * sinm[m]
            k += 1
    return out


def sh_stokes_of_point(p, Lmin, Lmax, Rref):
    """
    Unit-mass fully-normalized Stokes coefficients of a point mass at p.

    A wrapper on `sh_stokes_basis`, not a second implementation.  Both carried
    the same loop and the same 1/(2n+1) addition-theorem factor, and that factor
    is precisely what was once missing from this file — a convention living in
    two places is a convention that will eventually disagree with itself.
    """
    return sh_stokes_basis(np.asarray(p, float)[None, :], Lmin, Lmax, Rref)[0]


def A_stokes(positions, Lmin, Lmax, Rref):
    """Design matrix: mascon masses -> Stokes coefficients (n_coeff, n_mascon)."""
    return sh_stokes_basis(np.asarray(positions, float), Lmin, Lmax, Rref).T


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — CYLINDRICAL-HARMONIC (near-surface) OBSERVABLE
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Cylinder:
    center: np.ndarray  # base center [x,y,z]
    radius: float
    height: float
    alpha: float = 100.0  # Bessel extension (interior CH)
    R: np.ndarray = None  # rotation (axis alignment); identity if None

    def rot(self):
        return np.eye(3) if self.R is None else self.R


def cylinder_points(cyl: Cylinder, n=300, seed=3):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    rr = np.sqrt(rng.uniform(0, cyl.radius**2, n))
    zz = rng.uniform(0, cyl.height, n)
    loc = np.column_stack([rr * np.cos(th), rr * np.sin(th), zz])
    return loc @ cyl.rot().T + cyl.center


def point_mass_field(p, obs):
    """Unit-mass potential and acceleration of a point at p, stacked [U; ax; ay; az]."""
    d = obs - p
    r = np.linalg.norm(d, axis=1)
    U = G / r
    acc = -G * d / r[:, None] ** 3
    return np.concatenate([U, acc[:, 0], acc[:, 1], acc[:, 2]])


def A_field(positions, obs):
    """Design matrix: mascon masses -> near-surface field [U;ax;ay;az] (4N, n_mascon)."""
    return np.column_stack([point_mass_field(p, obs) for p in positions])


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2b — THE CONSTANT-DENSITY BULK (the polyhedron carries the mass)
# ═══════════════════════════════════════════════════════════════════════════
# The interior is NOT a cloud of mascons summing to the total mass.  It is the
# constant-density SHAPE MODEL scaled by β̃, plus N localized mascons carrying
# the departures from homogeneity,
#
#     U_T(r) = β̃ · U_CD(r) + Σ_j β_j · U_pt(r; p_j),      β_j = m_j / M* ,
#
# and the budget β̃ M* + Σ_j m_j = M* fixes the bulk scale outright, β̃ = 1 − Σβ.
# So β̃ is NOT an independent unknown, the total mass is M* by construction, and
# the old "Σ f = 1 known to σ_M" pseudo-observation is gone with it; what is left
# to estimate is β = {β_j}.  Substituting β̃ isolates the discrepancy between the
# measured field and the constant-density model,
#
#     ΔU(r) = U_T(r) − U_CD(r) = Σ_j β_j [ U_pt(r; p_j) − U_CD(r) ] ,
#
# which is what every design matrix below is: column j is a CONTRAST, the
# signature of taking β_j out of the homogeneous body and concentrating it at
# p_j.  β_j > 0 is a local excess, β_j < 0 a deficit; only the product
# m_j = Δρ_j v_j is identifiable, so the FRACTION, not the density contrast, is
# the estimated parameter.
#
# Both pieces of U_CD are computed once from the shape, to machine precision:
#   Stokes     — the integrand (r/R*)^n P̄_nm(sinφ){cos,sin}(mλ) is a solid
#                harmonic, a homogeneous POLYNOMIAL of degree n, so a tetrahedral
#                Gauss rule of degree ≥ n is exact (no model error).
#   near-field — polyhedral_gravity (Werner–Scheeres), which converges right down
#                to the surface where the SH series does not.


def _gauss01(n):
    """n-point Gauss–Legendre nodes/weights mapped to [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


@dataclass
class Bulk:
    """
    Constant-density polyhedron normalized to UNIT total mass (G = 1, M* = 1).

    `stokes()` and `field()` return the observables of the WHOLE bulk at unit
    mass; the model uses them scaled by β̃ = 1 − Σβ.  Both are cached, because
    the network experiments ask for the same cylinders over and over.
    """

    V: np.ndarray
    F: np.ndarray

    def __post_init__(self):
        self.V = np.asarray(self.V, float)
        self.F = np.asarray(self.F, int)
        a, b, c = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
        # signed volume of the tetrahedron (origin, a, b, c) — the sum is the
        # polyhedron volume for any closed, consistently wound mesh
        self._tet = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
        self.volume = float(self._tet.sum())
        self._sh, self._fd, self._ev = {}, {}, None

    # ── near-surface field ─────────────────────────────────────────────────
    def field(self, obs):
        """
        [U; ax; ay; az] of the unit-mass constant-density body at `obs` — the
        same stacking and sign convention (U > 0, a = +∇U) as `point_mass_field`
        and `cyl_basis`, so bulk, mascons and CH basis share one space.
        """
        obs = np.atleast_2d(np.asarray(obs, float))
        key = obs.tobytes()
        if key not in self._fd:
            if self._ev is None:
                if not _HAVE_PG:
                    raise RuntimeError(
                        "polyhedral_gravity is required for the constant-density "
                        "bulk field (pip install polyhedral-gravity)"
                    )
                self._ev = GravityEvaluable(
                    Polyhedron(
                        polyhedral_source=(self.V, self.F),
                        density=1.0 / self.volume,  # unit total mass
                        integrity_check=PolyhedronIntegrity.DISABLE,
                    )
                )
            res = self._ev(computation_points=obs, parallel=True)
            U = np.array([r[0] for r in res]) / G_SI  # SI G divided out → G = 1
            g = np.array([r[1] for r in res]) / G_SI
            self._fd[key] = np.concatenate([U, g[:, 0], g[:, 1], g[:, 2]])
        return self._fd[key]

    # ── Stokes coefficients ────────────────────────────────────────────────
    # The Stokes coefficients can be computed by a brute-force tetrahedral quadrature of the solid harmonics, but Werner (1997) gives a recurrence that is faster and more numerically stable.  Anyway, they are both exact!
    def stokes_werner(self, Lmin, Lmax, Rref, chunk=200_000):
        """
        Fully-normalized Stokes coefficients of the unit-mass constant-density
        polyhedron, following Werner (1997).

        The polyhedron is decomposed into signed tetrahedra
        (origin, v0, v1, v2). For each tetrahedron, the normalized solid-harmonic
        integrands are generated recursively as homogeneous trinomials in the
        local simplex coordinates, then integrated analytically:

            ∫_simplex X^i Y^j Z^k dX dY dZ
                = i! j! k! / (n + 3)!,
                i + j + k = n.

        The final coefficients are normalized by the total polyhedron volume,
        corresponding to a unit-mass constant-density body.

        Werner's recurrences are:

            c̄00 = 1
            s̄00 = 0

            [c̄11]   1/(Rref*sqrt(3)) [x]
            [s̄11] =                      [y]

            [c̄nn]                    2n-1
            [s̄nn] = -------------------------- [x  -y] [c̄n-1,n-1]
                        Rref*sqrt(2n(2n+1)) [y   x] [s̄n-1,n-1]

            [c̄n,n-1]   2n-1    z
            [s̄n,n-1] = -------- --- [c̄n-1,n-1]
                        sqrt(2n+1) Rref

        and, for m < n-1,

            [c̄nm] = A_nm (z/Rref) [c̄n-1,m]
                    - B_nm (r/Rref)^2 [c̄n-2,m]

            [s̄nm] = A_nm (z/Rref) [s̄n-1,m]
                    - B_nm (r/Rref)^2 [s̄n-2,m]

        with

            A_nm = (2n-1) sqrt(
                        (2n-1) /
                        ((2n+1)(n+m)(n-m))
                    )

            B_nm = sqrt(
                        (2n-3)(n+m-1)(n-m-1) /
                        ((2n+1)(n+m)(n-m))
                    ).

        The trinomial integration is the analytic Lien-Kajiya integral used by
        Werner (1997). Signed tetrahedral Jacobians preserve the orientation of
        the polyhedron, including concave bodies.
        """
        # Own cache key: `stokes` and this method used to share one, so
        # whichever ran first silently answered for the other — harmless only
        # while both stay exact, and an untestable cross-check otherwise.
        key = ("werner", Lmin, Lmax, round(float(Rref), 12))
        if key in self._sh:
            return self._sh[key]

        Rref = float(Rref)
        if Lmin < 0 or Lmax < Lmin:
            raise ValueError("require 0 <= Lmin <= Lmax")
        if not np.isfinite(Rref) or Rref <= 0.0:
            raise ValueError("Rref must be finite and positive")
        if chunk <= 0:
            raise ValueError("chunk must be positive")

        import math

        # ------------------------------------------------------------------
        # Homogeneous monomial lists.
        #
        # mons[n] contains all (i,j,k) with i+j+k=n.
        # ------------------------------------------------------------------
        mons = {
            n: [(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]
            for n in range(Lmax + 1)
        }

        # ------------------------------------------------------------------
        # Index maps for multiplying a degree-n polynomial by X, Y, Z.
        # ------------------------------------------------------------------
        mul_xyz = {}
        for n in range(Lmax):
            dst = {ijk: q for q, ijk in enumerate(mons[n + 1])}

            ix = np.array(
                [dst[(i + 1, j, k)] for i, j, k in mons[n]],
                dtype=np.intp,
            )
            iy = np.array(
                [dst[(i, j + 1, k)] for i, j, k in mons[n]],
                dtype=np.intp,
            )
            iz = np.array(
                [dst[(i, j, k + 1)] for i, j, k in mons[n]],
                dtype=np.intp,
            )

            mul_xyz[n] = (ix, iy, iz)

        # ------------------------------------------------------------------
        # Index maps for multiplying by
        #
        #     r^2 = qXX X^2 + qYY Y^2 + qZZ Z^2
        #             + qXY XY + qXZ XZ + qYZ YZ.
        # ------------------------------------------------------------------
        qmons = (
            (2, 0, 0),
            (0, 2, 0),
            (0, 0, 2),
            (1, 1, 0),
            (1, 0, 1),
            (0, 1, 1),
        )

        mul_r2 = {}
        for n in range(max(0, Lmax - 1)):
            dst = {ijk: q for q, ijk in enumerate(mons[n + 2])}
            mul_r2[n] = [
                np.array(
                    [
                        dst[
                            (
                                i + dq[0],
                                j + dq[1],
                                k + dq[2],
                            )
                        ]
                        for i, j, k in mons[n]
                    ],
                    dtype=np.intp,
                )
                for dq in qmons
            ]

        # ------------------------------------------------------------------
        # Exact simplex moments:
        #
        #     ∫ X^i Y^j Z^k dX dY dZ = i!j!k!/(n+3)!
        # ------------------------------------------------------------------
        simplex_moments = {}
        for n in range(Lmax + 1):
            denom = float(math.factorial(n + 3))
            simplex_moments[n] = np.array(
                [
                    (math.factorial(i) * math.factorial(j) * math.factorial(k) / denom)
                    for i, j, k in mons[n]
                ],
                dtype=float,
            )

        # ------------------------------------------------------------------
        # Accumulated global coefficients.
        #
        # Assumed ordering:
        #   [C00, S00, C10, S10, C11, S11, C20, S20, ...]
        #
        # If sh_stokes_of_point uses a different packing, only this final
        # packing section needs to change.
        # ------------------------------------------------------------------
        accumulated = {}

        V = self.V
        F = self.F

        for s0 in range(0, len(F), chunk):
            sl = slice(s0, min(s0 + chunk, len(F)))

            # Tetrahedron vertices:
            #   origin, a, b, c
            a = V[F[sl, 0]]
            b = V[F[sl, 1]]
            c = V[F[sl, 2]]

            nt = len(a)

            # J maps local simplex coordinates (X,Y,Z) to physical (x,y,z):
            #
            # [x]   [x1 x2 x3] [X]
            # [y] = [y1 y2 y3] [Y]
            # [z]   [z1 z2 z3] [Z]
            #
            # Each row is therefore the coefficient vector of x,y,z.
            J = np.stack((a, b, c), axis=2)  # (nt, 3, 3)
            detJ = 6.0 * self._tet[sl]  # signed det(J)

            lin_x = J[:, 0, :]
            lin_y = J[:, 1, :]
            lin_z = J[:, 2, :]

            # r^2 = x^2 + y^2 + z^2 as a quadratic in X,Y,Z.
            q = np.empty((nt, 6), dtype=float)
            q[:, 0] = lin_x[:, 0] ** 2 + lin_y[:, 0] ** 2 + lin_z[:, 0] ** 2  # X^2
            q[:, 1] = lin_x[:, 1] ** 2 + lin_y[:, 1] ** 2 + lin_z[:, 1] ** 2  # Y^2
            q[:, 2] = lin_x[:, 2] ** 2 + lin_y[:, 2] ** 2 + lin_z[:, 2] ** 2  # Z^2
            q[:, 3] = 2.0 * (
                lin_x[:, 0] * lin_x[:, 1]
                + lin_y[:, 0] * lin_y[:, 1]
                + lin_z[:, 0] * lin_z[:, 1]
            )  # XY
            q[:, 4] = 2.0 * (
                lin_x[:, 0] * lin_x[:, 2]
                + lin_y[:, 0] * lin_y[:, 2]
                + lin_z[:, 0] * lin_z[:, 2]
            )  # XZ
            q[:, 5] = 2.0 * (
                lin_x[:, 1] * lin_x[:, 2]
                + lin_y[:, 1] * lin_y[:, 2]
                + lin_z[:, 1] * lin_z[:, 2]
            )  # YZ

            def mul_linear(poly, linear, degree):
                """Multiply degree-(n) polynomial by a linear form."""
                out = np.zeros((nt, len(mons[degree + 1])), dtype=float)
                ix, iy, iz = mul_xyz[degree]

                out[:, ix] += poly * linear[:, 0, None]
                out[:, iy] += poly * linear[:, 1, None]
                out[:, iz] += poly * linear[:, 2, None]
                return out

            def mul_r_squared(poly, degree):
                """Multiply a degree-n polynomial by r^2."""
                out = np.zeros((nt, len(mons[degree + 2])), dtype=float)

                for t, idx in enumerate(mul_r2[degree]):
                    out[:, idx] += poly * q[:, t, None]

                return out

            def integrate(poly, degree):
                """Exact integral of a degree-n trinomial over each tetrahedron."""
                return detJ * (poly @ simplex_moments[degree])

            # ==============================================================
            # Werner recursion
            #
            # prev2 = degree n-2
            # prev  = degree n-1
            # curr  = degree n
            # ==============================================================

            prev2 = {
                0: (
                    np.ones((nt, 1), dtype=float),
                    np.zeros((nt, 1), dtype=float),
                )
            }

            # Degree 0
            if Lmin <= 0:
                c0 = integrate(prev2[0][0], 0).sum()
                s0 = integrate(prev2[0][1], 0).sum()
                accumulated[(0, 0)] = (
                    accumulated.get((0, 0), (0.0, 0.0))[0] + c0,
                    accumulated.get((0, 0), (0.0, 0.0))[1] + s0,
                )

            if Lmax >= 1:
                # ----------------------------------------------------------
                # n = 1
                #
                # c10 = z / (sqrt(3) Rref)
                # s10 = 0
                #
                # c11 = x / (sqrt(3) Rref)
                # s11 = y / (sqrt(3) Rref)
                #
                # The c10 relation is the n=1 sub-diagonal case.
                # ----------------------------------------------------------
                c10 = mul_linear(
                    prev2[0][0],
                    lin_z / (Rref * np.sqrt(3.0)),
                    0,
                )
                s10 = np.zeros_like(c10)

                c11 = mul_linear(
                    prev2[0][0],
                    lin_x / (Rref * np.sqrt(3.0)),
                    0,
                )
                s11 = mul_linear(
                    prev2[0][0],
                    lin_y / (Rref * np.sqrt(3.0)),
                    0,
                )

                prev = {
                    0: (c10, s10),
                    1: (c11, s11),
                }

                if Lmin <= 1:
                    accumulated[(1, 0)] = (
                        accumulated.get((1, 0), (0.0, 0.0))[0]
                        + integrate(c10, 1).sum(),
                        accumulated.get((1, 0), (0.0, 0.0))[1]
                        + integrate(s10, 1).sum(),
                    )
                    accumulated[(1, 1)] = (
                        accumulated.get((1, 1), (0.0, 0.0))[0]
                        + integrate(c11, 1).sum(),
                        accumulated.get((1, 1), (0.0, 0.0))[1]
                        + integrate(s11, 1).sum(),
                    )

                # ----------------------------------------------------------
                # n >= 2
                # ----------------------------------------------------------
                for n in range(2, Lmax + 1):
                    curr = {}

                    cdiag_prev, sdiag_prev = prev[n - 1]

                    # ------------------------------------------------------
                    # Diagonal: m = n
                    #
                    # [c_nn]   (2n-1)/(R sqrt(2n(2n+1))) [ x -y ] [c]
                    # [s_nn]                                      [ y  x ] [s]
                    # ------------------------------------------------------
                    fdiag = (2.0 * n - 1.0) / (
                        Rref * np.sqrt(2.0 * n * (2.0 * n + 1.0))
                    )

                    cdiag = mul_linear(
                        cdiag_prev,
                        lin_x * fdiag,
                        n - 1,
                    ) - mul_linear(
                        sdiag_prev,
                        lin_y * fdiag,
                        n - 1,
                    )

                    sdiag = mul_linear(
                        sdiag_prev,
                        lin_x * fdiag,
                        n - 1,
                    ) + mul_linear(
                        cdiag_prev,
                        lin_y * fdiag,
                        n - 1,
                    )

                    curr[n] = (cdiag, sdiag)

                    # ------------------------------------------------------
                    # Sub-diagonal: m = n-1
                    # ------------------------------------------------------
                    fsub = (2.0 * n - 1.0) / (Rref * np.sqrt(2.0 * n + 1.0))

                    csub = mul_linear(
                        cdiag_prev,
                        lin_z * fsub,
                        n - 1,
                    )
                    ssub = mul_linear(
                        sdiag_prev,
                        lin_z * fsub,
                        n - 1,
                    )

                    curr[n - 1] = (csub, ssub)

                    # ------------------------------------------------------
                    # Vertical coefficients: m < n-1
                    # ------------------------------------------------------
                    for m in range(n - 1):
                        c_prev, s_prev = prev[m]
                        c_prev2, s_prev2 = prev2[m]

                        A_nm = (2.0 * n - 1.0) * np.sqrt(
                            (2.0 * n - 1.0) / ((2.0 * n + 1.0) * (n + m) * (n - m))
                        )

                        B_nm = np.sqrt(
                            ((2.0 * n - 3.0) * (n + m - 1.0) * (n - m - 1.0))
                            / ((2.0 * n + 1.0) * (n + m) * (n - m))
                        )

                        z_term_c = mul_linear(
                            c_prev,
                            lin_z * (A_nm / Rref),
                            n - 1,
                        )
                        z_term_s = mul_linear(
                            s_prev,
                            lin_z * (A_nm / Rref),
                            n - 1,
                        )

                        r2_term_c = mul_r_squared(c_prev2, n - 2)
                        r2_term_s = mul_r_squared(s_prev2, n - 2)

                        ccur = z_term_c - (B_nm / Rref**2) * r2_term_c
                        scur = z_term_s - (B_nm / Rref**2) * r2_term_s

                        curr[m] = (ccur, scur)

                    # ------------------------------------------------------
                    # Integrate this degree immediately; no need to retain
                    # older levels beyond the two required by the recurrence.
                    # ------------------------------------------------------
                    if Lmin <= n <= Lmax:
                        for m, (c_poly, s_poly) in curr.items():
                            c_val = integrate(c_poly, n).sum()
                            s_val = integrate(s_poly, n).sum()

                            old_c, old_s = accumulated.get(
                                (n, m),
                                (0.0, 0.0),
                            )

                            accumulated[(n, m)] = (
                                old_c + c_val,
                                old_s + s_val,
                            )

                    prev2, prev = prev, curr

        # ------------------------------------------------------------------
        # Normalize by total volume.
        # Werner's equation has rho/M = 1/V for constant density.
        # ------------------------------------------------------------------
        if self.volume == 0.0:
            raise ValueError("polyhedron volume is zero")

        inv_volume = 1.0 / self.volume

        # ------------------------------------------------------------------
        # Pack in the assumed sh_stokes_of_point ordering.
        # ------------------------------------------------------------------
        result = []
        for n in range(Lmin, Lmax + 1):
            for m in range(n + 1):
                c_val, s_val = accumulated[(n, m)]
                result.extend(
                    (
                        c_val * inv_volume,
                        s_val * inv_volume,
                    )
                )

        result = np.asarray(result, dtype=float)
        self._sh[key] = result
        return result

    def stokes(self, Lmin, Lmax, Rref, chunk=200_000):
        """
        Fully-normalized Stokes coefficients of the unit-mass constant-density
        polyhedron, in the ordering of `sh_stokes_of_point`:

            C̄_nm = (1/((2n+1) Vol)) ∫_body (r/R*)^n P̄_nm(sinφ) cos mλ dV

        Each tetrahedron (origin, v0, v1, v2) uses a Duffy-mapped tensor Gauss
        rule; the integrand is a polynomial of degree ≤ Lmax and the map
        contributes (1−u)²(1−v), so `ng` points per direction integrate degree
        2·ng−1 ≥ Lmax+2 EXACTLY.  Signed volumes keep the decomposition valid
        for a concave body whatever the origin.
        """
        key = (Lmin, Lmax, round(float(Rref), 12))
        if key in self._sh:
            return self._sh[key]
        ng = max(3, (Lmax + 4) // 2)
        u, wu = _gauss01(ng)
        UU, VV, WW = np.meshgrid(u, u, u, indexing="ij")
        Wq = (
            wu[:, None, None]
            * wu[None, :, None]
            * wu[None, None, :]
            * (1.0 - UU) ** 2
            * (1.0 - VV)
        ).ravel()
        l1 = UU.ravel()
        l2 = (VV * (1.0 - UU)).ravel()
        l3 = (WW * (1.0 - UU) * (1.0 - VV)).ravel()
        a, b, c = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
        acc, step = None, max(1, chunk // len(Wq))
        for s0 in range(0, len(self.F), step):
            sl = slice(s0, s0 + step)
            pts = (
                a[sl][:, None, :] * l1[None, :, None]
                + b[sl][:, None, :] * l2[None, :, None]
                + c[sl][:, None, :] * l3[None, :, None]
            )  # (n_tet, n_quad, 3)
            B = sh_stokes_basis(pts.reshape(-1, 3), Lmin, Lmax, Rref)
            w = (6.0 * self._tet[sl][:, None] * Wq[None, :]).ravel()
            acc = w @ B if acc is None else acc + w @ B
        self._sh[key] = acc / self.volume
        return self._sh[key]


def bulk_fraction(beta):
    """β̃ = 1 − Σβ : the fraction of M* left in the homogeneous polyhedron."""
    return 1.0 - float(np.sum(beta))


def A_stokes_contrast(positions, bulk, Lmin, Lmax, Rref):
    """
    Design matrix of the SH DISCREPANCY, ΔCS = A β.  Column j is
    [ Stokes of a unit mass at p_j ] − [ Stokes of the same mass spread through
    the body ] — the signature of a density CONTRAST, not of mass in vacuum.
    """
    return (
        A_stokes(positions, Lmin, Lmax, Rref) - bulk.stokes(Lmin, Lmax, Rref)[:, None]
    )


def A_field_contrast(positions, bulk, obs):
    """Same contrast, in the near-surface field [U; ax; ay; az]:  Δfield = A β."""
    return A_field(positions, obs) - bulk.field(obs)[:, None]


def sh_coefficients_total(beta, positions, bulk, Lmin, Lmax, Rref):
    """
    Stokes coefficients of the FULL truth  β̃·CD + Σ β_j pt_j.

    "Full" is the point: this is the MEASURED quantity, bulk included (the
    spectra plot it).  Its counterpart `A_stokes_contrast` carries only the
    discrepancy, which is what gets FITTED.
    """
    return (
        bulk.stokes(Lmin, Lmax, Rref)
        + A_stokes_contrast(positions, bulk, Lmin, Lmax, Rref) @ beta
    )


def field_samples_total(beta, positions, bulk, obs):
    """
    Near-surface field samples [U; ax; ay; az] of the FULL truth
    β̃·CD + Σ β_j pt_j — samples, not coefficients; see `ch_coefficients_total`.
    """
    return bulk.field(obs) + A_field_contrast(positions, bulk, obs) @ beta


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 — OBSERVATION WEIGHTS, INFORMATION / COVARIANCE
# ═══════════════════════════════════════════════════════════════════════════
# Every block reaches the mass fit as (A, σ): a design and one σ per datum,
# diagonal.  The SH block is the Stokes coefficients with the σ of the NOISE
# MODEL; the CH block is step 1's whitened coefficients (σ = 1, the full
# covariance already folded in).  The Fisher matrix, the Monte-Carlo fits and
# the position covariance all read the same blocks, so they describe one
# estimator.


def _col(sig):
    """σ as a column so `A / _col(σ)` whitens rows for scalar OR per-row σ."""
    s = np.asarray(sig, float)
    return s if s.ndim == 0 else s[:, None]


def fisher_mass_fractions(blocks, prior_sigma=1.0):
    """
    Fisher information for the anomaly mass-fraction vector β, built from the
    SAME (A, σ) coefficient blocks the Monte-Carlo fit uses:

        F = Σ_blocks  A_wᵀ A_w ,     A_w = A / σ   (row-wise; σ may be a vector)

    so the analytic covariance and the actual fits describe one and the same
    estimator.  Every design matrix must be a contrast one
    (`A_stokes_contrast`, `A_ch_contrast`).  There is no total-mass block: the
    budget β̃ = 1 − Σβ is structural, not a pseudo-observation.  A weak Gaussian
    prior keeps everything finite.
    """
    n = blocks[0][0].shape[1]
    Fi = np.eye(n) / prior_sigma**2
    for A, sig in blocks:
        Aw = A / _col(sig)
        Fi = Fi + Aw.T @ Aw
    return Fi


def posterior_sigma(C):
    """Per-parameter 1σ from a covariance: sqrt of its diagonal."""
    return np.sqrt(np.diag(C))


# `fisher_mass_fractions` seeds its information with I/prior_sigma², so an
# under-determined case still inverts.  This names that seed so the L_SH sweep
# can ask how far a posterior has moved off it: R = sigma / PRIOR_SIGMA.
PRIOR_SIGMA = 1.0

# The position twin of PRIOR_SIGMA — a weak Gaussian seed on every coordinate,
# about the body's half-length — and the R at or above which a sigma counts as
# prior-dominated.  Same values as pt2, so the two sweeps flag on one rule.
# It seeds every position covariance that is REPORTED (TABLE 2, PART 2, the
# sweep): the fits are boxed to the body and this is that box's Gaussian
# stand-in, so prediction and realization describe the same estimator.
POS_PRIOR_SIGMA = 1.0  # LU
# The same prior as a 3-D DISTANCE.  Every position sigma this study REPORTS is
# a norm (`posterior_norm`), so R = sigma / prior has to divide like by like —
# against the per-coordinate prior it would read sqrt(3) too small and flag
# prior-dominated cases as informative ones.
POS_PRIOR_NORM = math.sqrt(3.0) * POS_PRIOR_SIGMA
PRIOR_RATIO_THRESHOLD = 0.95  # flag less than or equal to 5% sigma reduction


def posterior_rms(C):
    """
    One isotropic 1σ from a covariance: sqrt(trace(C)/n).  REFERENCE ONLY —
    nothing calls it, because every position this study reports is a norm; it
    stays to name what `posterior_norm` is the sqrt(n) multiple OF.

    The scalar summary for a VECTOR parameter — the position, where three
    components share one physical meaning and a single number is what gets
    quoted.  `posterior_sigma` is the counterpart for the mass fractions, which
    are separate physical quantities and are reported one by one.
    """
    return float(np.sqrt(np.trace(C) / len(C)))


def posterior_norm(C):
    """
    The same covariance as one 3-D DISTANCE: sqrt(trace(C)) = sqrt(n)·`posterior_rms`.

    `posterior_rms` is per coordinate; the Monte Carlo measures |p̂ − p|, a
    norm over all three.  Tables that put the two side by side must quote the
    norm, or the analytic column sits a factor sqrt(3) low for no physical
    reason.
    """
    return float(np.sqrt(np.trace(C)))


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 — THE ANOMALIES (contrasts on top of the constant-density bulk)
# ═══════════════════════════════════════════════════════════════════════════

# Eros' measured centre-of-mass / centre-of-figure offset bounds how lopsided
# the interior can be: 13 m (Konopliv et al. 2002, along z) to 52 m (Thomas et
# al. 2002), with Miller et al. 2002 at ~30 m.  The bulk centroid is the origin,
# so the anomalies' dipole Σ β_j p_j IS that offset, and an interior we call
# Eros-like must keep it under the upper value.  1 LU = 20.413 km, the
# normalization of the mesh: R_B = 0.860 LU is its 17.6-km largest radius and
# V = 0.2913 LU³ its 2.5e3 km³ (meshes/Eros_50k.obj, in km).
LU_KM = 20.413
COM_COF_MAX = 0.052 / LU_KM  # LU  (= 2.5e-3)


def com_offset(beta, P):
    """|Σ β_j p_j| — the COM−COF offset the anomalies imply [LU]."""
    return float(np.linalg.norm(np.asarray(beta) @ np.asarray(P)))


# ═══════════════════════════════════════════════════════════════════════════
# NOISE MODEL — one Doppler budget for both blocks
# ═══════════════════════════════════════════════════════════════════════════
# Both blocks get their noise from the SAME OD budget, so the SH-vs-CH
# comparison is not set by two different noise conventions.
#
# NOMINAL, OD_MODEL = "counts" (the COUNTS MODEL note below): every Doppler
# count is a datum, the velocity accumulated along the simulated track, for SH
# (2.9-h arcs of the home orbit) and CH (the crossings of the cylinder) alike.
# The SEGMENT RULE that follows (OD_MODEL = "segments") is the older,
# back-of-envelope version, kept for comparison: X-band
# Doppler (σ_v per count of Δt) is turned into acceleration estimates, one per
# segment of track of length h, the altitude above the mass: the field at
# altitude h carries no structure much shorter than h, so the acceleration is
# taken as constant over such a segment (`doppler_accel_sigma`):
#     τ   = h / v                       time on one segment
#     σ_a = √12 σ_v √Δt / τ^(3/2)       least-squares slope of the τ/Δt Doppler
#                                       counts: the line-of-sight acceleration
#                                       (Muller & Sjogren 1968 mapped the lunar
#                                       mascons this way); OD_SIGMA_SA added in
#                                       quadrature, the unmodelled-acceleration floor
# and the information of all the estimates is spread evenly over what the
# block measures.
#
#   SH  the home orbit, circular at r_h = SH_R_HOME_KM (`sh_budget`), tracked
#       for D = OD_HOME_DAYS + OD_N_PASS·Σ T_sortie over the cylinders: EQUAL
#       TIME.  Every low pass is one sortie, an ellipse from the home orbit
#       down to r_p and back (`sortie_orbit`, period T_sortie), and the CH
#       block keeps only the 2R/v it spends over its cylinder.  The rest of
#       the sortie is tracked too and is credited to SH as home-orbit time, so
#       SH alone and SH+CH cost the same days of tracking (pt1: 7 + 16.5 d;
#       pt2's six cylinders: 7 + 111.5 d).  h = r_h − R* (the altitude above the
#       Brillouin sphere, the closest the orbit comes to the mass),
#       v = √(GM/r_h), n_est = D/τ estimates.  On a uniformly covered sphere least squares is diagonal in
#       the fully-normalized C̄nm (`sh_noise`):
#           σ(C̄nm) = √3 σ_a / (√n_est · a_n),
#           a_n = (GM/r_h²) (R*/r_h)^n √((n+1)(2n+1)),
#       a_n the RMS acceleration of a unit C̄nm over the sphere (radial (n+1)²,
#       tangential n(n+1)).
#   CH  OD_N_PASS low passes over each cylinder on sorties from the home orbit
#       (`od_accel_budget`).  As SH has many orbits at one distance, the
#       spacecraft here flies at every height: the same number of passes at
#       each periapsis height h between CH_H_MIN_KM and the cylinder top H
#       above its base (`pass_heights`).  A pass at h: periapsis
#       r_p = cylinder base radius + h, apoapsis r_h, v the periapsis speed
#       √(2GM r_h / (r_p (r_h + r_p))); it crosses the cylinder (2R) in 2R/ℓ
#       segments of length ℓ = min(h, 2R): h, the scale of the signal at that
#       height, unless the cylinder is narrower, when the one segment the pass
#       spends inside it is all the cylinder gets.  Its information is
#           I(h) = (2R/ℓ) / σ_a(ℓ/v)²   (`pass_information`, ~h² below 2R),
#       and the passes together give N_pass ⟨I⟩, ⟨⟩ the mean over h.  The
#       samples are drawn uniformly over the cross-section and in height with
#       density ∝ I(h) (`ch_sample_points`): not uniform in the volume, but
#       each carries the same share, so one white noise holds for all 3N
#       components (the same information as uniform heights, each with the
#       noise of its own passes),
#           σ_g = √(3 N / (N_pass ⟨I⟩)),
#       so the total does not depend on N.  STEP 1 (ch_normalized.CHSolution)
#       turns the samples into least-squares normalized CH coefficients (α =
#       100, m < 6, kR = ¼, ½, 1…8: 110 coefficients, which fit the TOTAL field
#       to < 1% where the data are — `step1_check`, TABLE S1) with their
#       full covariance Σ_c = σ_g² (BᵀB)⁻¹.  STEP 2 fits the mascons to them
#       with Σ_c, through the whitened coefficients (unit covariance), so every
#       σ below is a full-covariance one.  On pt1's cylinder step 2 gives the
#       same mass σ as a fit to the samples themselves.
#
# The SH budget assumes uniform coverage of the sphere at one distance; the CH
# one passes at every height above CH_H_MIN_KM, both with all three components.  Landmarks
# and ranging are left out.  Neither σ depends on the truth.
GM_EROS_SI = 4.4621e5  # m³/s² (Miller et al. 2002)
UGAL = 1.0e-8 / (GM_EROS_SI / (LU_KM * 1e3) ** 2)  # 1 µGal in GLOBAL acceleration units
SH_R_HOME_KM = 50.0  # home orbit radius: NEAR's 50-km mapping orbit (it also flew 35 km)
OD_HOME_DAYS = 7.0  # days at the home orbit BEFORE the sorties (SH gets the sortie days too)
OD_SIGMA_V = 3.0e-5  # m/s per 60-s count: NEAR's X-band Doppler, 0.03 mm/s rms (Miller+ 2002)
OD_DT_COUNT = 60.0  # s, Doppler count length
N_PASS_HEIGHTS = 400  # quadrature nodes over the periapsis heights [CH_H_MIN_KM, H]
CH_H_MIN_KM = 1.0  # lowest pass, km above the cylinder base (OSIRIS-REx Recon flew 0.25–1 km)
OD_N_PASS = 30  # low passes over each cylinder
OD_SIGMA_SA = 1.0e-8  # m/s², unmodelled-acceleration floor: NEAR's small-force level.
# One mission, NEAR at Eros: its 50-km orbit, its Doppler and its small-force
# level (OSIRIS-REx's 1e-9, the best flown, is a TABLE 7 row).  On the 50-km SH
# segment (3.0 h) σ_a = 1.0 µGal (Doppler 0.071, floor 1.0); on a CH low-pass
# segment 7.5–14 µGal, Doppler only.  The floor is the white floor on τ that carries
# the information of a small-force error correlated over T_c, σ_c √(2 T_c/τ)
# (σ_c √(T_c/τ) for independent batches): OSIRIS-REx (Scheeres+ 2019),
# 5e-13 km/s² in 12-h batches -> 1e-9.  NEAR (Miller+ 2002): solar pressure 5 %
# a priori, T_c = 12 h, on 3–10e-8 m/s² (B ≈ 44 kg/m², Scheeres+ 2003) ->
# 0.4–1.4e-8 (the TABLE 7 "NEAR SRP" row); its stochastic accelerations,
# 1e-12 km/s², T_c = 1 d -> 4e-9.  Hayabusa2 (Yamamoto+ 2020): solar-pressure
# scale factor 1.13 ± 0.16.  Gains depend only on σ_a,SH / σ_a,CH.
# COUNTS MODEL (OD_MODEL = "counts", the nominal): no segments.  Every Doppler count is a
# datum: the velocity the arc has accumulated, δv(t) = ∫ g dt along the
# simulated track (body rotation included), with a free velocity offset and a
# constant unmodelled acceleration (prior OD_SIGMA_SA) per arc; the linear
# information of the coefficients after marginalizing both.  The arcs are as
# long as the kinematic (no orbit feedback) approximation allows,
# (GM/r³) T²/2 ≤ ARC_FEEDBACK: 2.9 h on the 50-km orbit (SH, random orbit
# planes, uniform coverage); the whole crossing of the cylinder (CH).  For a
# field constant over an arc it reduces to the segment rule with τ = T.
OD_MODEL = "counts"  # or "segments", the rule of the NOISE MODEL note
OMEGA_EROS = 2.0 * np.pi / (5.270 * 3600.0)  # rad/s, spin about +z
ARC_FEEDBACK = 0.2  # largest (GM/r³) T²/2 of an arc
N_SIM_PASSES = 600  # simulated passes per cylinder, scaled to OD_N_PASS
N_SIM_ARCS_SH = 200  # simulated home-orbit arcs, scaled to the days tracked
DT_SUB_CH = 5.0  # s, integration step along a pass
_CH_MODELS = {}
_COUNT_PARTS = {}
# the constants a budget sweep may change (`budget_override`); ch_model_for keys
# its cache on them, since σ_g and the whitening operator depend on every one
BUDGET_KEYS = ("SH_R_HOME_KM", "OD_HOME_DAYS", "OD_SIGMA_V", "OD_DT_COUNT",
               "OD_N_PASS", "OD_SIGMA_SA", "CH_H_MIN_KM", "OD_MODEL")


@contextlib.contextmanager
def budget_override(**kw):
    """Run a block with some OD budget constants changed (BUDGET_KEYS only),
    restoring them afterwards, also on error."""
    g = globals()
    bad = set(kw) - set(BUDGET_KEYS)
    if bad:
        raise KeyError(f"not a budget constant: {sorted(bad)}")
    old = {k: g[k] for k in kw}
    g.update(kw)
    try:
        yield
    finally:
        g.update(old)


def doppler_accel_sigma(h_m, v):
    """One acceleration estimate over a track segment h_m [m] at speed v [m/s]:
    (σ_a with the floor, τ, the Doppler part alone), SI."""
    tau = h_m / v
    s_dop = math.sqrt(12.0) * OD_SIGMA_V * math.sqrt(OD_DT_COUNT) / tau**1.5
    return math.hypot(s_dop, OD_SIGMA_SA), tau, s_dop


def pass_heights(cyl):
    """Periapsis heights above the cylinder base [m] the low passes fly at:
    midpoint nodes over [CH_H_MIN_KM, H]."""
    h0, H = CH_H_MIN_KM * 1e3, cyl.height * LU_KM * 1e3
    return h0 + (H - h0) * (np.arange(N_PASS_HEIGHTS) + 0.5) / N_PASS_HEIGHTS


def sortie_orbit(cyl, h):
    """The ellipse of a low pass over `cyl` with periapsis height h [m] above its
    base: periapsis r_p = |centre| + h, apoapsis the home orbit.
    (r_p, r_a, periapsis speed, period), SI; h may be an array."""
    r_p = float(np.linalg.norm(cyl.center)) * LU_KM * 1e3 + np.asarray(h, float)
    r_a = SH_R_HOME_KM * 1e3
    v_p = np.sqrt(2.0 * GM_EROS_SI * r_a / (r_p * (r_a + r_p)))
    period = 2.0 * np.pi * np.sqrt((0.5 * (r_p + r_a)) ** 3 / GM_EROS_SI)
    return r_p, r_a, v_p, period


def pass_information(cyl, h):
    """Acceleration information one pass at periapsis height h [m] gives the
    cylinder: its 2R/ℓ segments, ℓ = min(h, 2R), each with σ_a at τ = ℓ/v."""
    R = cyl.radius * LU_KM * 1e3
    _, _, v, _ = sortie_orbit(cyl, h)
    seg = np.minimum(h, 2.0 * R)
    s_dop = math.sqrt(12.0) * OD_SIGMA_V * math.sqrt(OD_DT_COUNT) / (seg / v) ** 1.5
    return (2.0 * R / seg) / (s_dop**2 + OD_SIGMA_SA**2)


def ch_sample_points(cyl, n=500, seed=3):
    """Step 1's samples: uniform over the cross-section, and in height with the
    density of the passes' information (`pass_information`) over CH_H_MIN_KM…H,
    so each carries the same share and one σ_g holds (see the NOISE MODEL note).
    Counts model: uniform in height instead, as the passes are."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    rr = np.sqrt(rng.uniform(0, cyl.radius**2, n))
    h = pass_heights(cyl)
    w = pass_information(cyl, h)
    cdf = np.concatenate([[0.0], np.cumsum(w) / np.sum(w)])
    h0, H = CH_H_MIN_KM / LU_KM, cyl.height  # LU
    edges = h0 + (H - h0) * np.arange(len(h) + 1) / len(h)
    u = rng.uniform(0, 1, n)
    # counts model: the passes cover every height alike, so the samples do too
    zz = h0 + (H - h0) * u if OD_MODEL == "counts" else np.interp(u, cdf, edges)
    loc = np.column_stack([rr * np.cos(th), rr * np.sin(th), zz])
    return loc @ cyl.rot().T + cyl.center


def sh_budget(Rref, cyls):
    """The home-orbit budget behind the SH σ (see the NOISE MODEL note), SI.
    EQUAL TIME: the days tracked are OD_HOME_DAYS plus the OD_N_PASS sorties
    flown over every cylinder in `cyls` (pass [] for the home orbit alone)."""
    r_h, Rs = SH_R_HOME_KM * 1e3, Rref * LU_KM * 1e3
    v = math.sqrt(GM_EROS_SI / r_h)
    s_a, tau, _ = doppler_accel_sigma(r_h - Rs, v)
    sortie_days = OD_N_PASS * sum(float(np.mean(sortie_orbit(c, pass_heights(c))[3]))
                                  for c in cyls) / 86400.0
    days = OD_HOME_DAYS + sortie_days
    return dict(r_h=r_h, R=Rs, h_km=(r_h - Rs) / 1e3, v=v, tau=tau, sigma_a=s_a,
                sigma_a_ugal=s_a / 1e-8, days=days, sortie_days=sortie_days,
                n_cyl=len(cyls), n_est=days * 86400.0 / tau)


def sh_degrees(n_coef, Lmin=SH_LMIN):
    """Degree of every packed coefficient [C̄n0, S̄n0, C̄n1, S̄n1, …] from Lmin."""
    deg = np.concatenate([np.full(2 * (n + 1), n) for n in range(Lmin, Lmin + 64)])
    return deg[: int(n_coef)]


def sh_noise(n_coef, Rref, *, cyls, Lmin=SH_LMIN):
    """σ of every packed SH coefficient, from the home-orbit Doppler budget:
    √3 σ_a / (√n_est · a_n) (see the NOISE MODEL note).  `cyls` are the
    cylinders whose sorties add to the SH tracking time (equal time)."""
    if OD_MODEL == "counts":
        return sh_noise_counts(n_coef, Rref, cyls=cyls, Lmin=Lmin)
    b = sh_budget(Rref, cyls)
    n = sh_degrees(n_coef, Lmin).astype(float)
    a_n = GM_EROS_SI / b["r_h"] ** 2 * (b["R"] / b["r_h"]) ** n * np.sqrt((n + 1) * (2 * n + 1))
    return math.sqrt(3.0) * b["sigma_a"] / (math.sqrt(b["n_est"]) * a_n)


def od_accel_budget(cyl, n_pts):
    """
    White noise per acceleration component at the cylinder's n_pts samples,
    from Doppler over OD_N_PASS low passes (see the NOISE MODEL note).
    Returns a dict in SI and µGal; 'sigma_g' is in GLOBAL units.
    """
    R = cyl.radius * LU_KM * 1e3
    h = pass_heights(cyl)
    r_p, _, v, period = sortie_orbit(cyl, h)
    info = pass_information(cyl, h)  # per pass, at each height (same number at each)
    s_g = math.sqrt(3.0 * n_pts / (OD_N_PASS * float(np.mean(info))))
    return dict(R_km=R / 1e3, H_km=cyl.height * LU_KM, h_min_km=CH_H_MIN_KM,
                r_p_km=(float(r_p[0]) / 1e3, float(r_p[-1]) / 1e3),
                v=(float(v[0]), float(v[-1])),
                period_h=float(np.mean(period)) / 3600.0,
                cap_km=2.0 * R / 1e3,
                info_cap_frac=float(np.sum(info[h >= 2.0 * R]) / np.sum(info)),
                sigma_g_ugal=s_g / 1e-8, n_pts=int(n_pts), n_pass=OD_N_PASS,
                sigma_g=s_g / 1e-8 * UGAL)


def ch_model_for(cyl, obs):
    """Step 1 for one cylinder (cached): its simulated OD solution for the CH
    coefficients, with the Doppler budget that set σ_g."""
    Rk = None if cyl.R is None else tuple(np.round(np.asarray(cyl.R), 12).ravel())
    key = (tuple(np.round(np.asarray(cyl.center), 12)), cyl.radius, cyl.height, cyl.alpha,
           Rk, obs.shape, round(float(np.sum(obs)), 12),
           tuple(globals()[k] for k in BUDGET_KEYS))
    if key not in _CH_MODELS:
        bud = od_accel_budget(cyl, len(obs))
        chm = CHN.CHSolution(cyl, obs, bud["sigma_g"], alpha=cyl.alpha)
        chm.budget = bud
        if OD_MODEL == "counts":
            counts_whiten(chm, ch_counts_fisher(cyl))
        _CH_MODELS[key] = chm
    return _CH_MODELS[key]


def _rz(theta):
    """Rotations about +z by the angles theta, (S, 3, 3)."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros((len(theta), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    return R


def arc_seconds(r_m):
    """Longest arc of the counts model at distance r_m [m]: (GM/r³) T²/2 = ARC_FEEDBACK."""
    return math.sqrt(2.0 * ARC_FEEDBACK * r_m**3 / GM_EROS_SI)


def _arc_parts(G_in, t):
    """One arc: inertial partials G_in (S, 3, n) [m/s² per coefficient] at the
    uniform times t (S,).  The counts every OD_DT_COUNT measure δv = ∫ g dt; the
    nuisance is a velocity offset (3) and a constant acceleration (3).  Returns
    (HcᵀHc, HcᵀHn, HnᵀHn), unweighted."""
    dt = t[1] - t[0]
    V = np.concatenate([np.zeros((1,) + G_in.shape[1:]),
                        np.cumsum(0.5 * (G_in[1:] + G_in[:-1]) * dt, axis=0)])
    idx = np.arange(0, len(t), max(1, int(round(OD_DT_COUNT / dt))))
    Hc = V[idx].reshape(-1, G_in.shape[2])
    Hn = np.zeros((len(idx), 3, 6))
    for j in range(3):
        Hn[:, j, j], Hn[:, j, 3 + j] = 1.0, t[idx] - t[0]
    Hn = Hn.reshape(-1, 6)
    return Hc.T @ Hc, Hc.T @ Hn, Hn.T @ Hn


def _counts_fisher(parts, scale):
    """Information of the coefficients from the arcs' parts, nuisance
    marginalized, at the current OD_SIGMA_V / OD_SIGMA_SA, times `scale`."""
    A, Bs, Cs = parts
    if OD_SIGMA_SA > 0:
        Pn = np.diag([0.0] * 3 + [(OD_SIGMA_V / OD_SIGMA_SA) ** 2] * 3)
        X = np.linalg.solve(Cs + Pn, np.transpose(Bs, (0, 2, 1)))
        F = A - np.einsum("kni,kij->nj", Bs, X)
    else:  # no floor: the constant acceleration is known (zero)
        X = np.linalg.solve(Cs[:, :3, :3], np.transpose(Bs[:, :, :3], (0, 2, 1)))
        F = A - np.einsum("kni,kij->nj", Bs[:, :, :3], X)
    return scale * 0.5 * (F + F.T) / OD_SIGMA_V**2


def _collect(arcs):
    A, Bs, Cs = None, [], []
    for a, b, c in arcs:
        A = a if A is None else A + a
        Bs.append(b)
        Cs.append(c)
    return A, np.array(Bs), np.array(Cs)


def sh_potential_basis(x, Lmin, Lmax, R):
    """Potential [m²/s²] of every packed unit Stokes coefficient at x [m], (N, n)."""
    r = np.linalg.norm(x, axis=1)
    lam = np.arctan2(x[:, 1], x[:, 0])
    Pb = fully_normalized_legendre_v(Lmax, x[:, 2] / r)
    ml = np.arange(Lmax + 1)[:, None] * lam[None, :]
    cosm, sinm = np.cos(ml), np.sin(ml)
    out = np.empty((len(r), _sh_count(Lmax, Lmin)))
    k = 0
    for n in range(Lmin, Lmax + 1):
        rr = GM_EROS_SI / r * (R / r) ** n
        for m in range(n + 1):
            out[:, k], out[:, k + 1] = rr * Pb[n, m] * cosm[m], rr * Pb[n, m] * sinm[m]
            k += 2
    return out


def sh_accel_basis(x, Lmin, Lmax, R, eps=5.0):
    """Acceleration [m/s²] of every packed unit Stokes coefficient at x [m],
    (N, 3, n), by central differences of the potential."""
    cols = []
    for j in range(3):
        e = np.zeros(3)
        e[j] = eps
        cols.append((sh_potential_basis(x + e, Lmin, Lmax, R)
                     - sh_potential_basis(x - e, Lmin, Lmax, R)) / (2 * eps))
    return np.stack(cols, axis=1)


def _sh_parts(Lmax, Rref, Lmin):
    key = ("sh", Lmax, Lmin, round(float(Rref), 12), SH_R_HOME_KM, OD_DT_COUNT, ARC_FEEDBACK)
    if key not in _COUNT_PARTS:
        for k, v in list(_COUNT_PARTS.items()):  # a larger L holds it
            if k[0] == "sh" and k[1] > Lmax and k[2:] == key[2:]:
                n = _sh_count(Lmax, Lmin)
                _COUNT_PARTS[key] = (v[0][:n, :n], v[1][:, :n], v[2])
                return _COUNT_PARTS[key]
        r = SH_R_HOME_KM * 1e3
        R = Rref * LU_KM * 1e3
        nmot = math.sqrt(GM_EROS_SI / r**3)
        t = np.arange(0.0, arc_seconds(r) + 0.5 * OD_DT_COUNT, OD_DT_COUNT)
        rng = np.random.default_rng(21)
        arcs = []
        for _ in range(N_SIM_ARCS_SH):
            nh = rng.normal(size=3)
            nh /= np.linalg.norm(nh)
            e1 = np.cross(nh, rng.normal(size=3))
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nh, e1)
            ph, th0 = rng.uniform(0, 2 * np.pi, 2)
            ri = r * (np.cos(nmot * t + ph)[:, None] * e1 + np.sin(nmot * t + ph)[:, None] * e2)
            th = th0 + OMEGA_EROS * t
            rb = np.einsum("sij,sj->si", _rz(-th), ri)
            Gi = np.einsum("sij,sjn->sin", _rz(th), sh_accel_basis(rb, Lmin, Lmax, R))
            arcs.append(_arc_parts(Gi, t))
        _COUNT_PARTS[key] = _collect(arcs)
    return _COUNT_PARTS[key]


def sh_counts_fisher(n_coef, Rref, cyls, Lmin=SH_LMIN):
    """SH information of the counts model over the days `sh_budget` credits."""
    L = int(sh_degrees(n_coef, Lmin).max())
    days = sh_budget(Rref, cyls)["days"]
    n_arcs = days * 86400.0 / arc_seconds(SH_R_HOME_KM * 1e3)
    return _counts_fisher(_sh_parts(L, Rref, Lmin), n_arcs / N_SIM_ARCS_SH)[:n_coef, :n_coef]


def sh_noise_counts(n_coef, Rref, *, cyls, Lmin=SH_LMIN):
    """σ of every packed SH coefficient, counts model: the marginal σ of the
    full SH covariance (its correlations are small, TABLE printout).  S̄n0,
    identically zero, takes the σ of C̄n0."""
    F = sh_counts_fisher(n_coef, Rref, cyls, Lmin)
    live = np.diag(F) > 0
    s = np.zeros(n_coef)
    s[live] = np.sqrt(np.diag(np.linalg.inv(F[np.ix_(live, live)])))
    for i in np.flatnonzero(~live):
        s[i] = s[i - 1]
    return s


def _ch_parts(cyl):
    key = ("ch", tuple(np.round(np.asarray(cyl.center), 12)), cyl.radius, cyl.height, cyl.alpha,
           None if cyl.R is None else tuple(np.round(np.asarray(cyl.R), 12).ravel()),
           CH_H_MIN_KM, SH_R_HOME_KM, OD_DT_COUNT)
    if key not in _COUNT_PARTS:
        LU = LU_KM * 1e3
        rot, c0 = cyl.rot(), np.asarray(cyl.center, float) * LU
        Rm, Hm = cyl.radius * LU, cyl.height * LU
        rng = np.random.default_rng(31)
        arcs, step = [], max(1, int(round(OD_DT_COUNT / DT_SUB_CH)))
        for _ in range(N_SIM_PASSES):
            h = rng.uniform(CH_H_MIN_KM * 1e3, Hm)
            b, az = rng.uniform(-Rm, Rm), rng.uniform(0, 2 * np.pi)
            d = rot @ np.array([np.cos(az), np.sin(az), 0.0])
            r0 = c0 + rot @ np.array([-b * np.sin(az), b * np.cos(az), h])
            v = float(sortie_orbit(cyl, h)[2])
            t = np.arange(-3 * Rm / v, 3 * Rm / v + 0.5 * DT_SUB_CH, DT_SUB_CH)
            rb = np.einsum("sij,sj->si", _rz(-OMEGA_EROS * t), r0 + np.outer(t, v * d))
            loc = (rb / LU - cyl.center) @ rot
            ins = (np.hypot(loc[:, 0], loc[:, 1]) <= cyl.radius) & (loc[:, 2] >= 0) \
                & (loc[:, 2] <= cyl.height)
            i0 = int(np.argmin(np.abs(t)))
            lo, hi = i0, i0
            while lo > 0 and ins[lo - 1]:
                lo -= 1
            while hi < len(t) - 1 and ins[hi + 1]:
                hi += 1
            if hi - lo < 2 * step:  # under two counts: no information past the offset
                continue
            sl = slice(lo, hi + 1)
            B = CHN.design(cyl, rb[sl] / LU, cyl.alpha)[0]
            Gb = B.reshape(3, hi - lo + 1, -1).transpose(1, 0, 2) * (GM_EROS_SI / LU**2)
            Gi = np.einsum("sij,sjn->sin", _rz(OMEGA_EROS * t[sl]), Gb)
            arcs.append(_arc_parts(Gi, t[sl]))
        _COUNT_PARTS[key] = _collect(arcs)
    return _COUNT_PARTS[key]


def ch_counts_fisher(cyl):
    """CH information of the counts model: OD_N_PASS passes over `cyl`."""
    return _counts_fisher(_ch_parts(cyl), OD_N_PASS / N_SIM_PASSES)


def counts_whiten(chm, F):
    """Give step 1's solution the counts-model covariance F⁻¹: the whitened
    data w = Λ^½ Qᵀ ĉ (F = Q Λ Qᵀ), ĉ the noise-free fit at the samples."""
    lam, Q = np.linalg.eigh(F)
    lam = np.clip(lam, lam.max() * 1e-15, None)
    c_op = chm.to_coef @ chm.op
    chm.op = (np.sqrt(lam)[:, None] * Q.T) @ c_op
    chm.to_coef = Q / np.sqrt(lam)[None, :]
    chm.coef_sigma = np.sqrt(np.einsum("ij,j,ij->i", Q, 1.0 / lam, Q))
    chm.fisher = F


def _kr_label():
    """KR_SET as it reads in a print: ¼, ½, 1…8."""
    frac = {0.25: "¼", 0.5: "½"}
    lo = [frac.get(k, f"{k:g}") for k in CHN.KR_SET if k < 1]
    hi = [k for k in CHN.KR_SET if k >= 1]
    return ", ".join(lo + [f"{hi[0]:g}…{hi[-1]:g}"])


def sh_budget_report(Rref, sig_sh, Lmin, Lmax, cyls, indent="  "):
    """One paragraph on the SH block: the home-orbit budget and its σ."""
    b = sh_budget(Rref, cyls)
    print(
        f"{indent}SH data: {b['days']:.1f} days at r_h = {SH_R_HOME_KM:g} km  "
        f"(equal time: {OD_HOME_DAYS:g} d home + {b['sortie_days']:.1f} d of the "
        f"{OD_N_PASS * b['n_cyl']} CH sorties)\n{indent}  (Doppler "
        f"{OD_SIGMA_V * 1e3:g} mm/s per {OD_DT_COUNT:g} s; h = r_h − R* = {b['h_km']:.1f} km, "
        f"v = {b['v']:.2f} m/s, τ = h/v = {b['tau']:.0f} s,\n{indent}  σ_a = "
        f"{b['sigma_a_ugal']:.2f} µGal per segment, {b['n_est']:.0f} segments)  →  "
        f"σ(C̄) = {sig_sh[0]:.1e} at degree {Lmin} … {sig_sh[-1]:.1e} at degree {Lmax}"
    )
    if OD_MODEL == "counts":
        T = arc_seconds(SH_R_HOME_KM * 1e3)
        F = sh_counts_fisher(len(sig_sh), Rref, cyls, Lmin)
        live = np.diag(F) > 0
        S = np.linalg.inv(F[np.ix_(live, live)])
        d = np.sqrt(np.diag(S))
        rho = np.abs(S / np.outer(d, d) - np.eye(len(d)))
        print(f"{indent}  COUNTS MODEL (no segments, σ above): every {OD_DT_COUNT:g}-s count, "
              f"{b['days'] * 86400 / T:.0f} arcs of {T / 3600:.1f} h, offset + constant "
              f"acceleration per arc; SH max |ρ| {rho.max():.2f} (marginal σ used)")


def ch_model_report(chm, indent="  "):
    """One paragraph on the CH block: the OD budget and the step-1 solution."""
    b = chm.budget
    print(
        f"{indent}CH data: g at {b['n_pts']} points, white σ_g = {b['sigma_g_ugal']:.0f} µGal "
        f"per component  (Doppler {OD_SIGMA_V * 1e3:g} mm/s per {OD_DT_COUNT:g} s, "
        f"{b['n_pass']} passes, as many at every height from {b['h_min_km']:g} km to the "
        f"{b['H_km']:.2f}-km top:\n"
        f"{indent}  r_p = {b['r_p_km'][0]:.2f}–{b['r_p_km'][1]:.2f} km, apoapsis {SH_R_HOME_KM:g} km, "
        f"v = {b['v'][0]:.2f}–{b['v'][1]:.2f} m/s, mean sortie {b['period_h']:.1f} h; segments "
        f"ℓ = min(h, 2R), 2R = {b['cap_km']:.2f} km; {100 * b['info_cap_frac']:.0f}% of the "
        f"information from passes above 2R; samples ∝ information in height)\n"
        + (f"{indent}  COUNTS MODEL (σ_g above unused): every {OD_DT_COUNT:g}-s count of each "
           f"pass a datum, δv along the track, offset + constant acceleration per pass "
           f"({N_SIM_PASSES} simulated passes scaled to {OD_N_PASS})\n"
           if OD_MODEL == "counts" else "")
        + f"{indent}  step 1 (OD): {chm.n_coef} normalized CH coefficients (α = {chm.alpha:g}, "
        f"m < {CHN.M_MAX}, kR = {_kr_label()}), least squares, "
        f"condition {chm.cond:.1e}; step 2 fits them with their full covariance"
    )


STEP1_TOL = 0.01  # step 1 must fit the total acceleration to < 1% of |g| wherever the passes fly


def step1_check(chm, obs, beta, P, bulk, V, F, tm, n_test=3000, seed=77):
    """
    Is step 1's CH set valid for the field OD actually sees?  Fit the noise-free
    TOTAL field (body + anomalies) at the samples exactly as step 1 does, then
    predict the acceleration at n_test held-out points drawn like the samples,
    where the data are (vacuum only) and compare with the truth there:  e = |g_CH − g| / |g|.  Also the RMS
    field the fit leaves at the samples, total and anomaly-only, in σ_g.
    """
    cyl, n = chm.cyl, len(obs)
    f = field_samples_total(beta, P, bulk, obs)
    c = chm.coefficients(f)
    test = ch_sample_points(cyl, n=n_test, seed=seed)  # drawn like the samples
    test = test[~inside_body(tm, V, F, test)]
    g = field_samples_total(beta, P, bulk, test)[len(test):].reshape(3, -1).T
    e = np.linalg.norm(chm.accel(c, test) - g, axis=1) / np.linalg.norm(g, axis=1)
    fa = A_field_contrast(P, bulk, obs) @ beta
    lost = lambda y: float(
        np.sqrt(np.mean((y[n:] - chm.accel(chm.coefficients(y), obs).T.ravel()) ** 2))
        / chm.sigma_g
    )
    loc = (test - cyl.center) @ cyl.rot()
    return dict(
        err=e, rho=np.hypot(loc[:, 0], loc[:, 1]) / cyl.radius, z=loc[:, 2] / cyl.radius,
        max=float(e.max()), p99=float(np.percentile(e, 99)), rms=float(np.sqrt(np.mean(e**2))),
        lost_total=lost(f), lost_anomaly=lost(fa), n_test=len(test), n_coef=chm.n_coef,
        ok=bool(e.max() < STEP1_TOL),
    )


def step1_table(checks, labels, title="TABLE S1"):
    """Print the step-1 validity check, one row per cylinder."""
    print(
        f"\n  {title} — step 1 validity: CH fit of the TOTAL field, predicted at "
        f"held-out points (tolerance {STEP1_TOL:.0%} of |g|)"
    )
    print(
        f"  {'cylinder':10s} {'coeffs':>6s} {'points':>6s} {'max':>8s} {'99th':>8s} "
        f"{'RMS':>8s} {'lost tot':>9s} {'lost anom':>9s}  verdict"
    )
    for lab, ck in zip(labels, checks):
        print(
            f"  {lab:10s} {ck['n_coef']:6d} {ck['n_test']:6d} {ck['max']:8.2%} "
            f"{ck['p99']:8.2%} {ck['rms']:8.3%} {ck['lost_total']:8.2f}σ "
            f"{ck['lost_anomaly']:8.3f}σ  " + ("valid" if ck["ok"] else "FAILS")
        )


# Candidate step-1 sets for TABLE S1b: (label, M_MAX, KR_SET or None = the adopted one)
CH_SET_CANDIDATES = (
    ("m<3, kR = 1…8", 3, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)),
    ("m<4, KR_SET", 4, None),
    ("m<5, KR_SET", 5, None),
    ("m<6, KR_SET (adopted)", 6, None),
    ("m<6, KR_SET without kR = ¼", 6, tuple(k for k in CHN.KR_SET if k != 0.25)),
)


def ch_set_compare(cyl, obs, beta, P, bulk, V, F, tm, n_test=3000, seed=77):
    """
    TABLE S1b: the step-1 check of `step1_check` for every candidate CH set,
    the same samples and held-out points (drawn like the samples).  One dict
    per set: n_coef, max and 99th percentile of |Δg|/|g|, condition of Ψ.
    """
    f = field_samples_total(beta, P, bulk, obs)
    test = ch_sample_points(cyl, n=n_test, seed=seed)
    test = test[~inside_body(tm, V, F, test)]
    g = field_samples_total(beta, P, bulk, test)[len(test):].reshape(3, -1).T
    m0, k0 = CHN.M_MAX, CHN.KR_SET
    rows = []
    try:
        for lab, mm, kr in CH_SET_CANDIDATES:
            CHN.M_MAX, CHN.KR_SET = mm, (k0 if kr is None else kr)
            chm = CHN.CHSolution(cyl, obs, 1.0, alpha=cyl.alpha)
            e = np.linalg.norm(chm.accel(chm.coefficients(f), test) - g, axis=1) \
                / np.linalg.norm(g, axis=1)
            rows.append(dict(label=lab, n_coef=chm.n_coef, max=float(e.max()),
                             p99=float(np.percentile(e, 99)), cond=chm.cond))
    finally:
        CHN.M_MAX, CHN.KR_SET = m0, k0
    return rows


def ch_set_table(sets, labels):
    """Print TABLE S1b: per candidate set, the worst cylinder of this script."""
    print(
        f"\n  TABLE S1b — candidate CH sets, the step-1 check of TABLE S1 (samples and "
        f"held-out points where the passes fly), worst of: {', '.join(labels)}"
    )
    print(f"  {'set':30s} {'coeffs':>6s} {'max':>8s} {'99th':>8s} {'condition':>10s}")
    for i, (lab, _, _) in enumerate(CH_SET_CANDIDATES):
        r = [rows[i] for rows in sets]
        print(
            f"  {lab:30s} {r[0]['n_coef']:6d} {max(x['max'] for x in r):8.2%} "
            f"{max(x['p99'] for x in r):8.2%} {max(x['cond'] for x in r):10.1e}"
        )


def step1_check_plot(checks, labels, path, colors=None):
    """
    Two panels: (a) e = |g_CH − g| / |g| at every held-out point against its
    height in the cylinder (z/R), (b) the cumulative distribution of e; the
    tolerance as a dashed line in both.  One colour per cylinder.
    """
    colors = colors or [FIG.palette(len(checks))[i] for i in range(len(checks))]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG.TXT_W, 2.4), constrained_layout=True)
    for ck, lab, col in zip(checks, labels, colors):
        a1.scatter(ck["z"], 100 * ck["err"], s=1.5, color=col, alpha=0.5, lw=0,
                   rasterized=True)
        e = np.sort(100 * ck["err"])
        a2.plot(e, np.arange(1, len(e) + 1) / len(e), color=col, lw=1.0, label=lab)
    a1.set_yscale("log")
    a2.set_xscale("log")
    a1.axhline(100 * STEP1_TOL, color=FIG.DARK, ls="--", lw=0.8)
    a2.axvline(100 * STEP1_TOL, color=FIG.DARK, ls="--", lw=0.8)
    a1.set_xlabel(r"Height Above the Cylinder Base $z/R$  [-]")
    pct = r"[$\%$]" if USE_TEX else "[%]"
    a1.set_ylabel(r"$|\Delta g| / |g|$  " + pct)
    a2.set_xlabel(r"$|\Delta g| / |g|$  " + pct)
    a2.set_ylabel("Fraction of Points  [-]")
    a2.set_ylim(0, 1.0)
    if len(checks) > 1:
        a2.legend(loc="lower right", fontsize=FIG.FS_NOTE, frameon=False)
    for ax, t in ((a1, "(a)"), (a2, "(b)")):
        ax.text(0.02, 0.96, t, transform=ax.transAxes, va="top", fontsize=FIG.FS_TEXT)
    _savefig(fig, path)
    return fig


# name, position [LU], truth mass fraction β_j = m_j / M*.  The bulk of the mass
# is NOT here — it is in the constant-density polyhedron, which keeps
# β̃ = 1 − Σβ = 0.996 of M*.  These are the departures from homogeneity:
# β_j > 0 an over-dense concentration, β_j < 0 a mass deficit.  Index 0 is the
# shallow anomaly (the CH target); 1 and 2 sit deep in the two lobes.
# Sized against COM_COF_MAX: these put the COM 1.45e-3 LU = 31 m off the centre
# of figure, inside NEAR's 13-52 m.  The earlier 0.03/0.05/-0.04 put it
# 0.040 LU = 850 m off, which Eros' tracking excludes by a factor of ~16.
# The shallow one sits at z = 0.20 (1.2 km under the pole): at the excess
# ceiling its equivalent sphere has radius a_min = 0.047 LU, and at the earlier
# z = 0.22 the surface was only 0.037 LU above it (TABLE 0: "breaches the
# surface").  At 0.20 the surface is 0.056 LU away, so the point mass is an
# exact stand-in for a buried uniform sphere.
MASCONS = [
    ("Near-Surface Anomaly", np.array([0.00, 0.00, 0.20]), 0.003),
    ("+x Lobe Excess", np.array([0.42, 0.00, 0.00]), 0.002),
    ("-x Lobe Deficit", np.array([-0.45, 0.00, 0.00]), -0.001),
]
assert com_offset([m[2] for m in MASCONS], [m[1] for m in MASCONS]) <= COM_COF_MAX

# The reach maps (fig 3b).  REACH_BETA is the test anomaly's mass fraction for
# the POSITION map — the near-surface target's, so the map under the target
# reproduces its position 1σ (to <1%, grid interpolation), and inside pt2's |β|
# range (0.0015-0.005).  The levels are the maps' contours and the reach
# tables' thresholds, so figure and table agree.  Both maps scale with the OD
# budget's σ; the position map also as 1/REACH_BETA (σ_p ∝ 1/β).
REACH_BETA = abs(MASCONS[0][2])
REACH_LEVELS_MASS = (5e-5, 2e-4, 5e-4)  # σ_β  [-]
REACH_LEVELS_POS = (5e-4, 5e-3, 5e-2)  # position 1σ  [LU]


# ── vocabulary ──────────────────────────────────────────────────────────────
# Three tiers of mass, and every name below says which one it means:
#   MASCONS  the localized anomalies.  `beta_true` / `betas` / `beta` are their
#            fractions beta_j = m_j/M*, `P` their positions.  Signed: + is an
#            excess, - a deficit.
#   BULK     the constant-density polyhedron.  The object is `bulk`; the share
#            of the mass left in it is `beta_bulk` = 1 - sum(beta).
#   TOTAL    bulk + mascons, i.e. what an instrument actually measures.  The
#            `*_total` functions return it; `A_*_contrast` return the mascon
#            part alone (the discrepancy against the bulk), which is what is
#            FITTED.  sigma is built from the TOTAL, because precision follows
#            the size of what is measured, not of what is being solved for.


def mascon_arrays():
    """names, positions, truth mass FRACTIONS β (not ratios summing to one)."""
    names = [m[0] for m in MASCONS]
    P = np.array([m[1] for m in MASCONS])
    beta = np.array([m[2] for m in MASCONS])
    return names, P, beta


# Largest density contrast an EXCESS can plausibly carry, as a fraction of the
# bulk density.  Against Eros' 2.67 g/cc it is bracketed by what the material
# can be: a solid ordinary-chondrite block (3.4 g/cc, pores squeezed out) gives
# only Δρ/ρ ≈ 0.27, while solid FeNi (7.8 g/cc) gives Δρ/ρ ≈ 1.92 — so ~2 is the
# hard ceiling, not a free choice.  Deficits have no such ceiling: their floor is
# total vacuum, Δρ/ρ = −1 exactly, which is why they are handled separately.
# NOTE: EXCESS_CONTRAST is a free parameter of the admissibility tests,
# here I'm allowing 3 times the bulk density, which is arbitrary.

EXCESS_CONTRAST = 2.00


def admissible_radius(beta, bulk_frac, volume, contrast=EXCESS_CONTRAST):
    """
    Smallest equivalent sphere [LU] that makes a point anomaly β physical.

    Nothing constrains the SIGN of β: it is a CONTRAST against the constant-
    density bulk, so a void or porous patch is negative BY CONSTRUCTION — a mass
    deficit, not an unphysical mass.  What must stay physical is the TOTAL local
    density.  Smearing the anomaly over a sphere of volume V_a,

        ρ = β̃ M*/V_body  +  β M*/V_a  =  ρ_bulk (1 + (β/β̃)(V_body/V_a)),

    so ρ ≥ 0 (a deficit can at worst empty the region) requires

        V_a ≥ |β| V_body / β̃                      for β < 0,

    while an excess is capped not by ρ ≥ 0 but by the densest inclusion nature
    supplies, Δρ ≤ contrast·ρ_bulk:

        V_a ≥  β  V_body / (contrast · β̃)         for β > 0.

    By Newton's theorem a uniform sphere's exterior field is EXACTLY that of the
    point mass at its centre, so the swap costs the model nothing — provided
    every observation point stays outside the sphere.
    """
    scale = 1.0 if beta < 0 else contrast
    V_a = abs(beta) * volume / (bulk_frac * scale)
    return (3.0 * V_a / (4.0 * math.pi)) ** (1.0 / 3.0)


def admissible_beta(radius, beta_sign, bulk_frac, volume, contrast=EXCESS_CONTRAST):
    """Inverse of `admissible_radius`: the largest |β| a uniform sphere of the
    given radius can carry without going unphysical.  This is what a SITE can
    hold — put `radius` = distance to the nearest surface or datum."""
    scale = 1.0 if beta_sign < 0 else contrast
    return scale * bulk_frac * (4.0 / 3.0 * math.pi * radius**3) / volume


def admissibility(P, betas, bulk_frac, volume, obs, tm):
    """
    Per-anomaly: minimum admissible radius, distance to the shape surface, and
    distance to the nearest field point.  a_min < both ⇒ the point-mass truth is
    an exact stand-in for a physical, buried, uniform density contrast.
    """
    a = np.array([admissible_radius(b, bulk_frac, volume) for b in betas])
    if tm is not None:
        d_surf = np.abs(trimesh.proximity.signed_distance(tm, P))
    else:
        d_surf = np.full(len(P), np.nan)
    d_obs = np.min(np.linalg.norm(obs[None, :, :] - P[:, None, :], axis=2), axis=1)
    # largest |β| that stays buried AND clear of every field point
    r_ok = np.minimum(np.nan_to_num(d_surf, nan=np.inf), d_obs)
    b_max = np.array(
        [
            math.copysign(admissible_beta(r, b, bulk_frac, volume), b)
            for r, b in zip(r_ok, betas)
        ]
    )
    return a, d_surf, d_obs, b_max


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════


def mass_fraction_covariance(blocks, prior_sigma=1.0):
    """
    Posterior covariance of the MASS FRACTIONS beta, C = (A^T W A)^-1.

    The twin of `position_covariance` — which nothing calls any more, since
    every position this study reports comes from the JOINT fit; it stays to
    name the optimistic experiment the joint one is measured against.
    The reason both exist as named
    functions: the mass problem is LINEAR, so this C is exact — no expansion
    point, no derivatives — while the position problem is nonlinear and its
    covariance is only a linearization about the truth.  Same (A, sigma) blocks
    the fits consume, so the predicted sigma and the realized scatter describe
    one estimator.
    """
    return np.linalg.inv(fisher_mass_fractions(blocks, prior_sigma))


def position_jacobians(P, obs, Lmax, Rref, ch_op, masses=None):
    """
    Unweighted ∂(SH coefficients)/∂p and ∂(CH coefficients)/∂p for EVERY
    anomaly, (n_coef, 3·n_a) each, columns ordered (anomaly, x/y/z), each block
    scaled by its anomaly's mass fraction (`masses`, default the nominal
    MASCONS).  Central differences; the CH partial is op ∂(field)/∂p.  The bulk
    does not move with p and is absent.
    """
    _, _, f_nom = mascon_arrays()
    m = f_nom if masses is None else np.asarray(masses, float)
    P = np.asarray(P, float)
    n_a = len(P)
    eps = 1e-4

    def jac_block(func, dim, j):
        """d(observable)/d(p_j), central-differenced, scaled by anomaly j's mass."""
        J = np.empty((dim, 3))
        for k in range(3):
            d = np.zeros(3)
            d[k] = eps
            J[:, k] = m[j] * (func(P[j] + d) - func(P[j] - d)) / (2 * eps)
        return J

    n_sh = A_stokes(P, SH_LMIN, Lmax, Rref).shape[0]
    Jsh = np.hstack(
        [
            jac_block(lambda p: sh_stokes_of_point(p, SH_LMIN, Lmax, Rref), n_sh, j)
            for j in range(n_a)
        ]
    )
    Jch = np.hstack(
        [
            ch_op @ jac_block(lambda p: point_mass_field(p, obs), 4 * len(obs), j)
            for j in range(n_a)
        ]
    )
    return Jsh, Jch


def mass_position_coupling(blocks, n_a, beta_prior=None, pos_prior=None):
    """
    What the split design hides.  The Monte Carlos fit the MASSES with the
    positions known (experiment 1) and the POSITIONS with the masses known
    (experiment 2); a survey knows neither.  This puts θ = (β, p) in ONE Fisher
    and compares, per anomaly, the conditional σ (the other set known — what
    the experiments report) with the joint marginal (both free).

    `blocks` is one observation model's list of (A, J, σ): the (n, n_a) mass
    design, the (n, 3·n_a) position Jacobian at the truth masses and the
    per-coefficient σ — the same rows, so they stack.  Priors are the ones used
    everywhere else (PRIOR_SIGMA on each β, POS_PRIOR_SIGMA per coordinate), so
    the "known" columns are exactly `mass_fraction_covariance` and
    `position_covariance_joint(..., prior_sigma=POS_PRIOR_SIGMA)`.
    Returns dict of (n_a,) arrays: sb_known, sb_free, sp_known, sp_free (the
    position ones as 3-D norms, like TABLE 2).
    """
    bp = PRIOR_SIGMA if beta_prior is None else beta_prior
    pp = POS_PRIOR_SIGMA if pos_prior is None else pos_prior
    Fi = np.diag(np.r_[np.full(n_a, bp**-2.0), np.full(3 * n_a, pp**-2.0)])
    for A, J, s in blocks:
        X = np.hstack([A, J]) / _col(s)
        Fi = Fi + X.T @ X
    C = np.linalg.inv(Fi)
    Cb = np.linalg.inv(Fi[:n_a, :n_a])
    Cp = np.linalg.inv(Fi[n_a:, n_a:])
    Cpf = C[n_a:, n_a:]
    blk = lambda M, j: M[3 * j : 3 * j + 3, 3 * j : 3 * j + 3]
    return dict(
        sb_known=np.sqrt(np.diag(Cb)),
        sb_free=np.sqrt(np.diag(C)[:n_a]),
        sp_known=np.array([posterior_norm(blk(Cp, j)) for j in range(n_a)]),
        sp_free=np.array([posterior_norm(blk(Cpf, j)) for j in range(n_a)]),
    )


def coupling_table(names, cases, coup, name_w=22, case_w=22):
    """Print `mass_position_coupling` per (anomaly, model); ratio = free/known."""
    print(
        f"  {'component':{name_w}s} {'model':{case_w}s} {'σ_β p known':>11} "
        f"{'p free':>9} {'ratio':>6}   {'σ_p β known':>11} {'β free':>9} {'ratio':>6}"
    )
    for j, nm in enumerate(names):
        for k in cases:
            c = coup[k]
            print(
                f"  {nm:{name_w}s} {k:{case_w}s} {c['sb_known'][j]:11.2e} "
                f"{c['sb_free'][j]:9.2e} {c['sb_free'][j] / c['sb_known'][j]:6.2f}   "
                f"{c['sp_known'][j]:11.2e} {c['sp_free'][j]:9.2e} "
                f"{c['sp_free'][j] / c['sp_known'][j]:6.2f}"
            )
    best = cases[-1]
    print(
        f"  gain SH → {best}, known → free:  "
        + "   ".join(
            f"{nm}: β {coup[cases[0]]['sb_known'][j] / coup[best]['sb_known'][j]:.1f}"
            f"→{coup[cases[0]]['sb_free'][j] / coup[best]['sb_free'][j]:.1f}, "
            f"p {coup[cases[0]]['sp_known'][j] / coup[best]['sp_known'][j]:.1f}"
            f"→{coup[cases[0]]['sp_free'][j] / coup[best]['sp_free'][j]:.1f}"
            for j, nm in enumerate(names)
        )
    )


def position_covariance_joint(
    P,
    obs,
    sig_sh,
    sig_ch,
    Lmax,
    Rref,
    ch_op,
    masses=None,
    prior_sigma=None,
):
    """
    Linearized covariance of EVERY anomaly position solved TOGETHER: one
    (3·n_a, 3·n_a) matrix per case, whose j-th diagonal block is anomaly j's
    marginal.

    `position_covariance` frees one anomaly and hands the fit the others as
    KNOWN, which is a different — and optimistic — experiment: what a position
    costs when its neighbours are given is not what it costs when they are not.
    The mass side has always solved jointly (`mass_fraction_covariance` inverts
    one AᵀWA for all the β at once), so this is the position side's twin, and
    it is what fig 3 needs now that those fits free all the points at once.
    The marginals it returns are LARGER than the one-at-a-time ones by exactly
    the anomaly-to-anomaly correlation — which is the thing the CH block is
    supposed to break, so the comparison is the point, not a nuisance.
    """
    P = np.asarray(P, float)
    n_a = len(P)
    Jsh, Jch = position_jacobians(P, obs, Lmax, Rref, ch_op, masses)
    Jsh_w = Jsh / _col(sig_sh)
    Fi_sh = Jsh_w.T @ Jsh_w
    Jch_w = Jch / _col(sig_ch)
    Fi_ch = Jch_w.T @ Jch_w

    # A JOINT Fisher can be singular where each 3x3 alone is not: two anomalies
    # a model cannot tell apart leave a null direction (move one, move the other
    # back).  That is a real statement about the model, so it is not regularized
    # away — `pinv` only keeps the run alive long enough to report it.
    F0 = (
        np.zeros((3 * n_a, 3 * n_a))
        if prior_sigma is None
        else np.eye(3 * n_a) / prior_sigma**2
    )

    def inv(Fi):
        try:
            return np.linalg.inv(Fi + F0)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(Fi + F0)

    return {SH_ONLY: inv(Fi_sh), CH_ONLY: inv(Fi_ch), SH_CH: inv(Fi_sh + Fi_ch)}


def reach_map(
    bulk,
    obs_list,
    pinv_list,
    sig_ch_list,
    sig_sh,
    Lmax,
    Rref,
    V,
    F,
    tm,
    n=61,
    beta_test=REACH_BETA,
):
    """
    1-sigma on the mass fraction — and on the POSITION — of a SINGLE test
    anomaly placed at each point of an x-z slice through the body, in each
    observation model.

    The tables quote three anomalies at three fixed places, which is enough to
    notice that the patch is local and not enough to show its SHAPE.  This shows
    the shape, and it is the panel that makes CH-only worth running: SH is a
    broad smooth field, CH is a sharp peak under the cylinder, and the two facts
    together are the argument for combining them.

    MASS: one free parameter, so the Fisher is a scalar and the sigma is closed
    form:

        sigma(p) = 1 / sqrt( I(p) + 1/prior^2 ),   I(p) = sum_i (A_i(p)/sigma_i)^2

    and because information ADDS, the three cases need only two maps —
    I_sh, I_ch, and their sum.  A(p) is the same CONTRAST column the fits use,
    a point mass at p minus the same mass spread through the body.  The weights
    are frozen at the nominal truth's sigma so the map varies with GEOMETRY
    alone; letting sigma follow each hypothetical truth would fold the anomaly's
    own signal strength back in and blur the thing being drawn.

    POSITION: the same construction one dimension up.  With the test mass held
    at `beta_test` — known, as `position_covariance` holds it — the Fisher on
    the three coordinates is  F(p) = sum_i J_i^T J_i / sigma_i^2  with
    J = beta_test dA(p)/dp, by the same central differences, and it adds across
    data sets exactly as the scalar does.  It is reduced with `posterior_norm`,
    the isotropic 1-sigma of `rms_pos`, so with beta_test at the target's value
    the map under the target reproduces `rms_pos` (checked: within 1% in all
    three cases, the residual being grid interpolation).  sigma scales as
    1/beta_test: `beta_test` sets the map's
    scale, not its shape.  A weak seed, 1/R^2 with R the body's circumscribing
    radius, says only "the anomaly is inside the body": without it CH-only is
    singular far from the patch, and wherever the data inform the position at
    all it changes nothing.

    `obs_list`/`pinv_list`/`sig_ch_list` are LISTS so one cylinder and a whole
    network are the same call — pt2 passes its network here unchanged.
    """
    xs = np.linspace(V[:, 0].min(), V[:, 0].max(), n)
    zs = np.linspace(V[:, 2].min(), V[:, 2].max(), n)
    XX, ZZ = np.meshgrid(xs, zs, indexing="xy")
    pts = np.column_stack([XX.ravel(), np.zeros(XX.size), ZZ.ravel()])
    inside = inside_body(tm, V, F, pts)
    ins = np.flatnonzero(inside)
    I_sh = np.full(XX.size, np.nan)
    I_ch = np.full(XX.size, np.nan)
    Fp_sh = np.zeros((XX.size, 3, 3))
    Fp_ch = np.zeros((XX.size, 3, 3))
    cs_bulk = bulk.stokes(SH_LMIN, Lmax, Rref)
    f_bulk = [bulk.field(o) for o in obs_list]

    def grad(func, p, h=1e-4):
        """beta_test * d(func)/dp, central differences as `position_covariance`."""
        cols = []
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            cols.append(func(p + d) - func(p - d))
        return beta_test * np.column_stack(cols) / (2.0 * h)

    for i in ins:
        p = pts[i]
        a = (sh_stokes_of_point(p, SH_LMIN, Lmax, Rref) - cs_bulk) / sig_sh
        I_sh[i] = a @ a
        J = grad(lambda q: sh_stokes_of_point(q, SH_LMIN, Lmax, Rref), p) / _col(sig_sh)
        Fp_sh[i] = J.T @ J
        tot = 0.0
        for o, pinv, s_ch, fb in zip(obs_list, pinv_list, sig_ch_list, f_bulk):
            c = (pinv @ (point_mass_field(p, o) - fb)) / s_ch
            tot += float(c @ c)
            J = (pinv @ grad(lambda q: point_mass_field(q, o), p)) / _col(s_ch)
            Fp_ch[i] += J.T @ J
        I_ch[i] = tot
    inv_prior2 = 1.0 / PRIOR_SIGMA**2
    info = {SH_ONLY: I_sh, CH_ONLY: I_ch, SH_CH: I_sh + I_ch}
    R_pos = float(np.linalg.norm(V, axis=1).max())

    def pos_sigma(Fp):
        out = np.full(XX.size, np.nan)
        C = np.linalg.inv(Fp[ins] + np.eye(3) / R_pos**2)
        out[ins] = np.sqrt(np.einsum("kii->k", C))  # posterior_norm, stacked
        return out.reshape(XX.shape)

    return dict(
        x=xs,
        z=zs,
        sigma={
            k: (1.0 / np.sqrt(v + inv_prior2)).reshape(XX.shape)
            for k, v in info.items()
        },
        sigma_pos={
            SH_ONLY: pos_sigma(Fp_sh),
            CH_ONLY: pos_sigma(Fp_ch),
            SH_CH: pos_sigma(Fp_sh + Fp_ch),
        },
        beta_test=float(beta_test),
        pos_prior=R_pos,
    )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5b — ACTUAL LEAST-SQUARES FIT (Monte-Carlo, like the reference code)
# ═══════════════════════════════════════════════════════════════════════════


def ch_coefficients_total(beta, positions, bulk, obs, op):
    """
    Step 1's whitened CH coefficients of the FULL truth (bulk + anomalies):
    `field_samples_total` through the operator `op` (CHSolution.op).
    """
    return op @ field_samples_total(beta, positions, bulk, obs)


def ls_fit_once(blocks, m_true, rng):
    """
    One weighted (whitened) linear least-squares fit of the mass fractions from
    noisy coefficient observables:
        minimize Σ_blocks || (A β − y)/σ ||² ,   y = A β_true + N(0, σ).
    `blocks` is a list of (A, σ), σ one per datum (a scalar still works and means
    an isotropic block).  Returns the recovered mass-fraction vector.
    """
    As, ys = [], []
    for A, sig in blocks:
        y = A @ m_true + rng.normal(0.0, sig, size=A.shape[0])
        As.append(A / _col(sig))
        ys.append(y / sig)
    Aw, yw = np.vstack(As), np.concatenate(ys)
    m_hat, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    return m_hat


def monte_carlo_fit(blocks, m_true, n_mc=2000, seed=7):
    """Monte-Carlo over noise: returns recovered masses (n_mc, n_mascon)."""
    rng = np.random.default_rng(seed)
    return np.array([ls_fit_once(blocks, m_true, rng) for _ in range(n_mc)])


DET_NSIGMA = 3.0  # detection = β_0 recovered DET_NSIGMA·σ clear of the noise


def detection_sweep(A_sh, sig_sh, A_ch, sig_ch, f_base, mu_grid, n_mc=1000, seed=11):
    """
    Smallest detectable anomaly with vs without the cylinder.

    Sweeps the truth mass fraction β_0 of the shallow anomaly over `mu_grid` (deep anomalies held at
    nominal; β̃ = 1 − Σβ absorbs the change, so the body keeps unit mass) and at
    each value fits `n_mc` noisy realizations in each observation model.

    Three facts govern the figure this feeds:

    * THE SCATTER DOES NOT MOVE ALONG THE SWEEP — exactly, not approximately.
      `sig_sh`/`sig_ch` are fixed (built once from the nominal truth), and a
      linear model with fixed weights has covariance (A^T W A)^-1, which
      contains no truth.  Under the one-Doppler budget (50-km home orbit,
      equal time, Doppler 0.03 mm/s, floor 1e-8 m/s²) σ is the TABLE 4
      value of each model at every grid point.
    * THAT SIGMA IS THE ANALYTIC ONE: the MC markers of fig 2b sit on the
      (A^T W A)^-1 lines over the whole grid.  The floor needs no fitting.
    * SO THE RMS ERROR IS REPORTED, NOT THE MEAN.  The estimator is unbiased —
      E[β̂_0] = β_0 for any β_0 — so the mean tracks the truth all the way down
      and says nothing about detectability, plateauing only at sigma/sqrt(n_mc),
      an MC artifact.  The RMS error is flat at sigma, so the RELATIVE error
      sigma/β_0 degrades as the anomaly shrinks: that is the performance curve.

    Returns `rms` (MC) beside `sd` (analytic) per case, measurement vs theory.
    """
    blocks = case_blocks(A_sh, sig_sh, A_ch, sig_ch)
    sd = {k: math.sqrt(mass_fraction_covariance(blocks[k])[0, 0]) for k in CASES}
    rms = {k: [] for k in CASES}
    mu1 = {k: [] for k in CASES}
    for j, mu in enumerate(mu_grid):
        m_true = f_base.copy()
        m_true[0] = mu
        for k in CASES:
            # a DIFFERENT seed per grid point: with one shared seed every point
            # reuses the same draws, so the RMS/sigma check would be one test
            # drawn 16 times rather than 16 independent ones
            v = monte_carlo_fit(blocks[k], m_true, n_mc, seed + j)[:, 0]
            rms[k].append(math.sqrt(np.mean((v - mu) ** 2)))
            mu1[k].append(v[0])  # one realization, kept for reference
    out = dict(
        rms={k: np.asarray(v) for k, v in rms.items()},
        mu1={k: np.asarray(v) for k, v in mu1.items()},
        sd=sd,  # analytic, exact, truth-independent
        n_mc=n_mc,
        mu_grid=np.asarray(mu_grid),
        # 3σ detection threshold: the smallest anomaly mass fraction whose
        # recovery stands 3 sigma clear of the noise.  TABLE 4 and fig 2b both
        # read it from here, so they cannot disagree.
        nsig=DET_NSIGMA,
        thr={k: DET_NSIGMA * sd[k] for k in CASES},
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5c — EXPERIMENT 2: fit anomaly POSITION with masses FIXED (MC)
# ═══════════════════════════════════════════════════════════════════════════
# (Experiment 1 — masses free, positions fixed — is the linear fit above.)


def _pos_forward_joint(pflat, masses, bulk, Lmax, Rref, obs, ch_op, case):
    """
    Forward observables when EVERY anomaly position is unknown: `pflat` is the
    (3·n_a,) flattening of the whole position set, the mass fractions are known.
    The model is the full field β̃·CD + Σ β_k pt_k — the bulk is an additive
    constant here (β̃ is fixed with the masses), present so the forward model is
    the one the paper writes down.

    `case` selects which blocks exist.  It replaced a `use_ch` flag, which could
    say "SH, and also CH" but had no way to say "CH, and NOT SH".
    """
    positions = np.asarray(pflat, float).reshape(-1, 3)
    blocks = []
    if case in (SH_ONLY, SH_CH):
        # ONE batched Stokes evaluation for all three anomalies, not one call each.
        S = sh_stokes_basis(positions, SH_LMIN, Lmax, Rref)
        y_sh = bulk_fraction(masses) * bulk.stokes(SH_LMIN, Lmax, Rref)
        for mj, Sj in zip(masses, S):
            y_sh = y_sh + mj * Sj
        blocks.append(y_sh)
    if case in (CH_ONLY, SH_CH):
        field = bulk_fraction(masses) * bulk.field(obs)
        for mj, pj in zip(masses, positions):
            field = field + mj * point_mass_field(pj, obs)
        blocks.append(ch_op @ field)
    return blocks


def _pos_forward(posj, j, P, masses, bulk, Lmax, Rref, obs, ch_op, case):
    """
    `_pos_forward_joint` with ONLY anomaly `j` free: the other positions go into
    the fit as known.  The one-at-a-time diagnostics still ask for this; the
    truth Monte-Carlo frees every anomaly at once and calls the joint form.
    """
    positions = np.asarray(P, float).copy()
    positions[j] = posj
    return _pos_forward_joint(
        positions.ravel(), masses, bulk, Lmax, Rref, obs, ch_op, case
    )


def _pos_sigmas(case, s_sh, s_ch):
    """The sigma blocks matching `_pos_forward`'s output, in the same order."""
    return {SH_ONLY: [s_sh], CH_ONLY: [s_ch], SH_CH: [s_sh, s_ch]}[case]


def _pos_residual(
    posj,
    j,
    P,
    data_blocks,
    sig_blocks,
    masses,
    bulk,
    Lmax,
    Rref,
    obs,
    ch_op,
    case,
):
    model = _pos_forward(posj, j, P, masses, bulk, Lmax, Rref, obs, ch_op, case)
    return np.concatenate(
        [(mo - da) / s for mo, da, s in zip(model, data_blocks, sig_blocks)]
    )


def _pos_residual_joint(
    pflat,
    data_blocks,
    sig_blocks,
    masses,
    bulk,
    Lmax,
    Rref,
    obs,
    ch_op,
    case,
):
    """`_pos_residual` with all 3·n_a coordinates free at once."""
    model = _pos_forward_joint(pflat, masses, bulk, Lmax, Rref, obs, ch_op, case)
    return np.concatenate(
        [(mo - da) / s for mo, da, s in zip(model, data_blocks, sig_blocks)]
    )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5d — MONTE-CARLO OVER THE TRUTH, NOT JUST OVER THE NOISE
# ═══════════════════════════════════════════════════════════════════════════
# The experiments above fix one truth interior and resample the measurement
# noise, which answers "how precise is this estimate?".  It cannot answer "does
# the conclusion depend on the particular truth I hard-coded?".  These two
# routines redraw the TRUTH each iteration — the masses for the mass experiment,
# the anomaly position for the position experiment — and run the whole estimate
# inside, so the reported spread is over interiors, not over noise draws.


def draw_truth_masses(n, rng, mag=(0.001, 0.006), P=None, com_max=COM_COF_MAX):
    """
    n random truth mass-fraction vectors: |β_j| uniform in `mag`, random signs
    (compaction or porosity).  Positions are untouched, so the design matrices
    are unchanged — anything that moves does so through σ, which is set from the
    full measured field and therefore depends on the truth.

    With `P`, draws whose COM−COF offset |Σ β_j p_j| exceeds `com_max` are
    rejected and redrawn: an interior NEAR's tracking would have excluded is
    not a test case.  The band is the nominal MASCONS' scale (0.001-0.006);
    at the old 0.01-0.06 essentially no draw passes.
    """
    n_a = 3 if P is None else len(P)
    out = np.empty((0, n_a))
    for _ in range(1000):
        m = rng.uniform(mag[0], mag[1], size=(4 * n, n_a))
        m = m * rng.choice([-1.0, 1.0], size=(4 * n, n_a))
        if P is not None and com_max is not None:
            m = m[np.linalg.norm(m @ np.asarray(P), axis=1) <= com_max]
        out = np.vstack([out, m])
        if len(out) >= n:
            return out[:n]
    raise RuntimeError(f"COM−COF bound {com_max:.2e} LU rejects every draw in {mag}")


def draw_truth_positions(n, V, F, tm, rng, center=None, spread=None, n_try=4000):
    """
    n positions inside the body.

    With `center` and `spread`, drawn uniformly in a BALL of that radius about
    the nominal site — the anomaly is near where we thought, not anywhere in the
    asteroid.  That is the relevant population, since the cylinder was placed
    FOR this site; scattering the truth through the whole interior answers "what
    if we pointed the patch at nothing", a different question.  Without them,
    uniform over the whole body.
    """
    out = []
    while len(out) < n:
        if center is None:
            lo, hi = V.min(0), V.max(0)
            q = rng.uniform(lo, hi, (n_try, 3))
        else:
            d = rng.normal(size=(n_try, 3))
            d /= np.linalg.norm(d, axis=1)[:, None]
            r = spread * rng.uniform(0.0, 1.0, n_try) ** (1.0 / 3.0)
            q = np.asarray(center) + d * r[:, None]
        q = q[inside_body(tm, V, F, q)]
        out.extend(q)
    return np.asarray(out[:n])


def truth_mc_masses(
    P,
    bulk,
    obs,
    cyl,
    Lmax,
    Rref,
    n_truth=400,
    seed=101,
    beta_ref=None,
    tgt=0,
    n_cloud=2000,
    mag=(0.001, 0.006),
    chm=None,
):
    """
    Redraw the truth MASSES and refit each (σ is the OD budget's, the same for
    every interior).  The loop is over INTERIORS, so this asks "would this survive a
    different body?", not "how precise is this one fit?".

    Per truth, both halves of the consistency test:
      PREDICTED  sig[case] / bulk_sig[case] — analytic (A^T W A)^-1, no sampling;
      REALIZED   dev[case] / dev_bulk[case] — the error made fitting ONE noisy
                 realization of that interior.

    m_err[case] is that error on the CH target, which figure 2a histograms.

    ONE draw per interior, deliberately: the noise is not averaged away, because
    an observer flies one spacecraft around one body and gets exactly one
    realization, and that is what the experiment is about.  The price is
    that |e| is half-normal about sigma_i and contributes a geometric spread of
    exp(pi/sqrt(8)) = x3.04 on its own, which is wider than the x1.12 the
    interiors themselves span — so this histogram is dominated by the noise draw,
    and it is the CLOUD at `i_rep` (n_cloud draws, one interior) that isolates the
    covariance.  The two answer different questions and both are plotted.

    Every case gets a fresh generator on the same seed, so they see the same
    noise realization wherever they share a block.  Measured, that pairing buys
    NOTHING: corr(e_SH, e_SH+CH) = +0.01 and the per-interior gain scatter is
    identical either way (sd of ln ratio 0.55 vs 0.55 over 300 interiors) —
    once the CH block is in, the SH+CH error is set by the CH data.  Kept as
    the tidier default, not as a help.
    """
    rng = np.random.default_rng(seed)
    betas = draw_truth_masses(n_truth, rng, mag=mag, P=P)
    ch_op = chm.op
    A_sh = A_stokes_contrast(P, bulk, SH_LMIN, Lmax, Rref)
    A_ch = ch_op @ A_field_contrast(P, bulk, obs)
    # σ comes from the OD budget, not from the truth: one set for every interior
    blocks = case_blocks(A_sh, sh_noise(A_sh.shape[0], Rref, cyls=[cyl]), A_ch, chm.sigma)
    sig = {k: np.empty((n_truth, len(P))) for k in CASES}
    dev = {k: np.empty((n_truth, len(P))) for k in CASES}
    bulk_sig = {k: np.empty(n_truth) for k in CASES}
    dev_bulk = {k: np.empty(n_truth) for k in CASES}
    m_err = {k: np.empty(n_truth) for k in CASES}
    one = np.ones(len(P))
    # the interior closest to the nominal one gets the dense cloud, so the
    # covariance check in the figure is made on a representative body
    i_rep = (
        0
        if beta_ref is None
        else int(np.argmin(np.linalg.norm(betas - np.asarray(beta_ref), axis=1)))
    )
    rep = {}
    for i, b in enumerate(betas):
        for k in CASES:
            # PREDICTED: the mass fit is LINEAR, so its posterior covariance is
            # exactly (A^T W A)^-1 — no sampling needed for the sigma itself.
            C = mass_fraction_covariance(blocks[k])
            sig[k][i] = np.sqrt(np.diag(C))
            # beta_tilde = 1 - sum(beta), so its variance is 1^T C 1
            bulk_sig[k][i] = np.sqrt(one @ C @ one)
            # REALIZED: fit noisy data for this interior and keep the error made.
            # PAIRED: a fresh generator on the same seed per case, so a shared
            # block sees an identical noise realization across cases.
            e = ls_fit_once(blocks[k], b, np.random.default_rng(7 + i)) - b
            dev[k][i] = e
            # beta_tilde = 1 - sum(beta), so its error is minus the sum of theirs
            dev_bulk[k][i] = -e.sum()
            # what fig 2a histograms: this interior's error on the CH target
            m_err[k][i] = abs(e[tgt])
            if i == i_rep:
                # the ONE place a noise cloud is still needed: panel (c) checks
                # the predicted ellipse against the scatter it claims to describe
                rep.setdefault("m_cloud", {})[k] = monte_carlo_fit(
                    blocks[k], b, n_mc=n_cloud, seed=7 + i
                )
                rep.setdefault("m_cov", {})[k] = C
                rep["m_rep_beta"] = b.copy()
    return dict(
        sig=sig,
        bulk_sig=bulk_sig,
        betas=betas,
        dev=dev,
        dev_bulk=dev_bulk,
        m_err=m_err,
        m_tgt=tgt,
        **rep,
    )


# ── the nonlinear position fit, made global enough for a near-surface source ──
# A point source a distance d below the samples has a basin of attraction about
# d wide.  Outside it the cost is a plateau — the model source no longer
# overlaps its own data, so the residual is just the true source's signal —
# with shallow local minima on it.  Under the patch d is 0.03–0.07 LU, the same
# size as the 0.03-per-coordinate (0.052 LU) start offset, so a plain TRF from
# the offset start ends on that plateau for ~4 % of the truth draws: always the
# near-surface anomaly, every time with a cost 5–10⁴ times the χ² it should
# have (100 draws, normalized CH noise).  Neither a different start corner, nor
# a coarse-to-fine ladder over kR, nor unbounding the fit, reaches the hole;
# a grid search does.  So:
#   1. one TRF from the offset start, as before;
#   2. a χ² gate on its cost — a converged fit passes it with ~5σ to spare,
#      the stuck ones fail it by orders of magnitude, so the gate never fires
#      on a good fit and the extra cost is ~4 % of the fits;
#   3. a fit that fails gets a grid search over the anomaly NEAREST the samples
#      (the narrowest basin), the others held at their start; the best few
#      nodes each seed a fresh joint TRF, and the lowest cost wins.
# Lowest cost is the global maximum-likelihood estimate — the estimator the
# Fisher σ describes — so this changes which minimum is reported, never how
# precise the right one is.  The grid is centred on the START, not the truth,
# and spans twice the start offset, so it knows no more than the start does.
POS_GATE_SIGMA = 5.0  # χ² gate: 2·cost > dof + POS_GATE_SIGMA·√(2·dof) → rescue
POS_GRID_HALF = 2.0  # grid half-width, in start offsets per coordinate
POS_GRID_STEP = 1.0 / 3.0  # grid spacing, in start offsets (0.01 LU at 0.03)
POS_GRID_STARTS = 4  # best grid nodes refitted from


def _pos_lsq(x0, args, bnd):
    """The joint position TRF: one start, the settings `truth_mc_position` uses."""
    return least_squares(
        _pos_residual_joint,
        x0,
        args=args,
        # Optimization method (trf, so the box above is available)
        method="trf",
        bounds=bnd,
        # Better numerical Jacobian
        jac="3-point",  # More accurate, about 2× the residual evaluations
        # Automatically account for differently sensitive coordinates
        x_scale="jac",
        # Convergence criteria
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        # Allow difficult cases to converge.  With 3·n_a unknowns one 3-point
        # Jacobian already costs 6·n_a+1 residual evaluations, so the old 2000
        # was a 3-parameter budget, not a 9-parameter one.
        max_nfev=2000 * (len(x0) // 3),
    )


def _pos_chi2_ok(sol, n_par):
    """Does the fit's cost sit where a converged one's χ² would?"""
    dof = max(sol.fun.size - n_par, 1)
    return 2.0 * sol.cost <= dof + POS_GATE_SIGMA * math.sqrt(2.0 * dof)


def _pos_grid_starts(x0, args, bnd, V, F, tm, start_offset):
    """
    Grid search over ONE anomaly — the one nearest the CH samples at the
    start — with the others held at `x0`.  Returns its index and the
    POS_GRID_STARTS lowest-cost nodes.  Vectorized: the anomaly enters the
    model linearly in its unit field, so every node costs one column of
    `ch_op @ A_field` (and one Stokes row) and no residual call.
    """
    data, sig_b, masses, bulk, Lmax, Rref, obs, ch_op, case = args
    pos = np.asarray(x0, float).reshape(-1, 3)
    j = int(np.argmin([np.linalg.norm(obs - p, axis=1).min() for p in pos]))
    ax = start_offset * np.arange(
        -POS_GRID_HALF, POS_GRID_HALF + 0.5 * POS_GRID_STEP, POS_GRID_STEP
    )
    nodes = pos[j] + np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    lo, hi = bnd[0][3 * j : 3 * j + 3], bnd[1][3 * j : 3 * j + 3]
    nodes = nodes[np.all((nodes >= lo) & (nodes <= hi), axis=1)]
    nodes = nodes[inside_body(tm, V, F, nodes)] if len(nodes) else nodes
    if not len(nodes):
        return j, nodes
    base = _pos_forward_joint(x0, masses, bulk, Lmax, Rref, obs, ch_op, case)
    both = np.vstack([pos[j], nodes])
    shift = []  # per block: model(node) − model(start), as columns
    if case in (SH_ONLY, SH_CH):
        S = sh_stokes_basis(both, SH_LMIN, Lmax, Rref)
        shift.append(masses[j] * (S[1:] - S[0]).T)
    if case in (CH_ONLY, SH_CH):
        A = ch_op @ A_field(both, obs)
        shift.append(masses[j] * (A[:, 1:] - A[:, :1]))
    cost = np.zeros(len(nodes))
    for b, d, da, s in zip(base, shift, data, sig_b):
        cost += np.sum((((b - da)[:, None] + d) / s[:, None]) ** 2, axis=0)
    return j, nodes[np.argsort(cost)[:POS_GRID_STARTS]]


def fit_positions_joint(x0, args, bnd, V, F, tm, start_offset):
    """
    The joint position fit with the χ² gate and grid rescue described above.
    `args` is `_pos_residual_joint`'s argument tuple.  Returns (x, status):
    0 = converged from the start, 1 = rescued by the grid, 2 = still fails the
    gate after the rescue (reported, and its lowest-cost x kept).
    """
    sol = _pos_lsq(x0, args, bnd)
    if _pos_chi2_ok(sol, len(x0)):
        return sol.x, 0
    j, nodes = _pos_grid_starts(x0, args, bnd, V, F, tm, start_offset)
    best = sol
    for node in nodes:
        xs = np.array(x0, float)
        xs[3 * j : 3 * j + 3] = node
        s = _pos_lsq(xs, args, bnd)
        if s.cost < best.cost:
            best = s
    return best.x, (1 if _pos_chi2_ok(best, len(x0)) else 2)


def fit_counts_line(fit_counts):
    """One report line: how the position fits ended, per case."""
    cells = []
    for k, (ok, resc, bad) in fit_counts.items():
        cells.append(f"{k} {resc} rescued, {bad} unresolved / {ok + resc + bad}")
    return (
        "  position fits (χ² gate, grid rescue): "
        + ";  ".join(cells)
    )


def truth_mc_position(
    P,
    beta_true,
    bulk,
    obs,
    cyl,
    Lmax,
    Rref,
    V,
    F,
    tm,
    n_truth=300,
    seed=202,
    start_offset=0.03,
    spread=0.12,
    n_cloud=750,
    pair_noise=True,
    chm=None,
):
    """
    Redraw the truth POSITION of EVERY anomaly near its own nominal site; for
    each interior, rebuild the data and refit all 3·n_a coordinates JOINTLY in
    every observation model.  Returns a dict with, per case:

      `err_all`  (n_truth, n_a) realized position error, EVERY anomaly
      `pos_sig`  (n_truth, n_a) the joint Fisher's prediction of it, as a norm
      `err`      `err_all`'s CH-target column, which is what fig 3(a) plots

    plus where the target sat relative to the cylinder, and — for one
    representative draw (`i_rep`, the interior closest to nominal) — the full
    cloud of recovered positions and its covariance, per case per anomaly.
    `err_all` and `pos_sig` are the position half of `perf_table`; the mass
    experiment hands it the same two things.

    This used to move the shallow anomaly alone and hand the lobes to the fit as
    known, while the mass experiment next door redrew every mass and fitted
    every mass.  The two histograms sit side by side in the paper, so they now
    ask the same question of the same interior: redraw everything, fit
    everything, report the CH target's component.  The price is a 3·n_a-
    parameter nonlinear fit per draw instead of a 3-parameter one, which is
    where this routine's runtime went — and the answer is the honest one, since
    an anomaly's position is never really surveyed with its neighbours known.
    """
    rng = np.random.default_rng(seed)
    n_a = len(P)
    # Each anomaly redrawn about ITS OWN site.  The cylinder was placed for the
    # shallow one, so that is where the tight spread belongs; a lobe pinned at
    # nominal is a lobe the fit is handed for free.
    # Moving the anomalies moves the COM too, so interiors whose dipole leaves
    # NEAR's COM−COF bound are dropped and redrawn, as in the mass experiment.
    pts_all = np.empty((0, n_a, 3))
    while len(pts_all) < n_truth:
        cand = np.stack(
            [
                draw_truth_positions(n_truth, V, F, tm, rng, center=P[j], spread=spread)
                for j in range(n_a)
            ],
            axis=1,
        )
        ok = np.linalg.norm(np.einsum("j,ija->ia", beta_true, cand), axis=1)
        pts_all = np.concatenate([pts_all, cand[ok <= COM_COF_MAX]])
    pts_all = pts_all[:n_truth]  # (n_truth, n_a, 3)
    pts = pts_all[:, 0, :]  # the CH target's draws — what fig 3(b) maps
    ch_op = chm.op
    # σ comes from the OD budget, not from the truth: one set for every interior
    s_sh, s_ch = sh_noise(_sh_count(Lmax), Rref, cyls=[cyl]), chm.sigma
    axis = cyl.rot() @ np.array([0.0, 0.0, 1.0])
    err = {k: np.empty(n_truth) for k in CASES}
    # …and the SAME error for every anomaly, plus the analytic 1σ that predicts
    # it, so the position table can be the mass table's twin: one row per
    # (anomaly, model), realized RMS beside predicted σ.  `err` stays the CH
    # target's column of `err_all`, which is what the histogram plots.
    err_all = {k: np.empty((n_truth, n_a)) for k in CASES}
    sig_pos = {k: np.empty((n_truth, n_a)) for k in CASES}
    d_ax, dep = np.empty(n_truth), np.empty(n_truth)
    zmax = V[:, 2].max()
    # closest WHOLE interior to nominal, now that the whole interior moves
    i_rep = int(np.argmin(np.linalg.norm((pts_all - P).reshape(n_truth, -1), axis=1)))
    # Box bounds on the joint fit: an anomaly is INSIDE the body, and the
    # bounding box is the loosest honest way to say so.  They cost nothing where
    # the data constrain the fit — SH and SH+CH never reach them — and they are
    # what keeps CH-only reportable.  The patch cannot see the deep lobes at
    # all, so with all 3·n_a coordinates free those run off along a flat
    # direction (`x_scale="jac"` rescales by the Jacobian, which is precisely
    # what amplifies a direction with no curvature); unbounded they land ~1e6 LU
    # out, which says nothing the body edge does not already say.  Saturating at
    # the body is the honest form of "this model does not constrain it".
    lo_b, hi_b = V.min(axis=0), V.max(axis=0)
    bnd = (np.tile(lo_b, n_a), np.tile(hi_b, n_a))
    clouds, covs, rep_truths = {}, {}, P.copy()
    # How each fit ended (`fit_positions_joint`): counts over EVERY fit, cloud
    # included, as [converged, rescued, unresolved]; and per interior the worst.
    fit_counts = {k: np.zeros(3, int) for k in CASES}
    fit_status = {k: np.zeros(n_truth, int) for k in CASES}
    for i, Pi in enumerate(pts_all):
        p0 = Pi[0]
        v = p0 - cyl.center
        d_ax[i] = np.linalg.norm(v - np.dot(v, axis) * axis)
        dep[i] = zmax - p0[2]
        # J^T W J from the position partials — the covariance the estimator
        # HAS, rather than the one this particular set of draws happened to
        # produce.  JOINT, then sliced to its per-anomaly diagonal blocks,
        # because the fit below is joint: a one-at-a-time 3x3 would predict an
        # error tighter than its own scatter, by exactly the correlation it
        # drops.  Costs one Jacobian per interior against a few hundred inside
        # the fits, so it runs at every interior and the predicted column is
        # averaged over the same sample as the realized one.
        # With the POS_PRIOR_SIGMA seed pt2 uses: the fits below are boxed to
        # the body, and an unregularized Fisher would predict a CH-only σ for
        # the unseen lobes far outside a box the realized error cannot leave.
        cj = position_covariance_joint(
            Pi,
            obs,
            s_sh,
            s_ch,
            Lmax,
            Rref,
            ch_op,
            masses=beta_true,
            prior_sigma=POS_PRIOR_SIGMA,
        )
        for case in CASES:
            for j in range(n_a):
                # a NORM, like |p̂ − p| in the Monte Carlo — see `posterior_norm`
                sig_pos[case][i, j] = posterior_norm(
                    cj[case][3 * j : 3 * j + 3, 3 * j : 3 * j + 3]
                )
        # one draw everywhere except the representative interior, which gets
        # the dense cloud the covariance-ellipse panel is drawn from
        n_draw = n_cloud if i == i_rep else 1
        for case in CASES:
            blocks = _pos_forward_joint(
                Pi.ravel(), beta_true, bulk, Lmax, Rref, obs, ch_op, case
            )
            sig_b = _pos_sigmas(case, s_sh, s_ch)
            # Same seed for both cases, so the SH block sees an identical
            # noise realization with and without CH.  Measured, this changes
            # nothing (sd of ln gain 0.60 paired vs 0.52 per-case, n = 30 —
            # indistinguishable): the SH+CH error is driven by the CH data, so
            # it is nearly independent of the SH noise regardless.  A matter of
            # tidiness, not of variance reduction.
            r = np.random.default_rng(
                seed + 1000 * i + (0 if pair_noise else CASES.index(case))
            )
            # offset start, pulled back inside the box if the offset left it
            x0 = np.clip((Pi + start_offset).ravel(), bnd[0], bnd[1])
            acc = []
            for _ in range(n_draw):
                data = [
                    tb + r.normal(0.0, sg, size=tb.shape)
                    for tb, sg in zip(blocks, sig_b)
                ]
                args = (data, sig_b, beta_true, bulk, Lmax, Rref, obs, ch_op, case)
                # TRF from the offset start, χ²-gated, grid-rescued if it stuck
                # on the plateau (see `fit_positions_joint`)
                x_hat, st = fit_positions_joint(x0, args, bnd, V, F, tm, start_offset)
                fit_counts[case][st] += 1
                fit_status[case][i] = max(fit_status[case][i], st)
                acc.append(x_hat.reshape(-1, 3))
            acc = np.asarray(acc)  # (n_draw, n_a, 3)
            # The CH TARGET's component of the joint fit, so this histogram and
            # the mass-fraction one report the same anomaly out of experiments
            # that redrew and estimated the same things.  ONE fit per interior,
            # as in the mass experiment: at i_rep that is the cloud's first
            # draw, the same noise `r` would have given with n_draw = 1, not the
            # RMS over the cloud (which made one of the n_truth entries an
            # average and broke "One Fit per Truth Interior").
            err_all[case][i] = np.linalg.norm(acc[0] - Pi, axis=1)
            err[case][i] = err_all[case][i, 0]
            if i == i_rep:
                for j in range(n_a):
                    clouds.setdefault(case, {})[j] = acc[:, j]
        if i == i_rep:
            # the ellipses the cloud panel draws — the same `cj` as above, kept
            # as full 3x3 blocks rather than reduced to one number
            for case in CASES:
                for j in range(n_a):
                    covs.setdefault(case, {})[j] = cj[case][
                        3 * j : 3 * j + 3, 3 * j : 3 * j + 3
                    ]
            rep_truths = Pi.copy()
    return dict(
        err=err,
        err_all=err_all,
        pos_sig=sig_pos,
        pos=pts,
        pos_all=pts_all,
        d_axis=d_ax,
        depth=dep,
        i_rep=i_rep,
        rep_truth=pts[i_rep],
        # per case, per anomaly: {case: {j: (n_cloud, 3)}} and {case: {j: 3x3}}
        cloud=clouds,
        cov=covs,
        rep_truths=rep_truths,
        # {case: [converged, rescued, unresolved]} over all fits, and
        # {case: (n_truth,)} the worst status at each interior
        fit_counts=fit_counts,
        fit_status=fit_status,
    )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7 — RESULTS REPORT  (terminal tables + LaTeX, ready to paste)
# ═══════════════════════════════════════════════════════════════════════════


def _tex_num(v, sig=2):
    """4.93e-03 -> $4.93\times10^{-3}$ ; plain decimal when it reads better."""
    if v == 0 or not np.isfinite(v):
        return "--"
    e = int(np.floor(np.log10(abs(v))))
    if -1 <= e <= 3:  # decimals only where they are genuinely shorter;
        #                    mixing 0.0114 with 6.16e-4 in one column reads badly
        return f"${v:.{max(0, sig - e)}f}$"
    m = v / 10.0**e
    return rf"${m:.{sig}f}\times10^{{{e}}}$"


def _pad(s, w):
    """
    Left-justify to `w` COLUMNS, not `w` code points.  "β̃" is two code points
    (a letter and a combining tilde) but one column wide, so plain `:{w}s`
    leaves that row one short and the table loses its right edge.
    """
    return s + " " * max(0, w - sum(unicodedata.combining(c) == 0 for c in s))


def _gain(g):
    """
    A ratio as a factor.  `%.1f` turns every loss into "0.0×" and throws away
    exactly the cases worth seeing — a model 30× WORSE reads the same as one
    300× worse — so anything below 1 keeps two significant figures instead.
    Above 1000 the decimal goes too: "16460.7×" is eight columns and overran
    the sweep's seven-wide gain field, printing "7.31e-041207.1×" with the
    value and its gain fused.  Nothing is lost — a four-digit gain is a
    statement that the weaker model saw nothing, not a precise measurement —
    and every output of this function is now at most six columns.
    Unpadded: the caller right-aligns it, since "×" is one column wide and a
    width baked in here would be one too many everywhere it is used.
    """
    if g >= 1e5:
        return f"{g:.0e}×"
    if g >= 1e3:
        return f"{g:.0f}×"
    return f"{g:.1f}×" if g >= 1.0 else f"{g:.2g}×"


def _worst_clause(ratio, where):
    """
    "down to N× worse <where>" — except when the ratio never exceeds 1, where
    that sentence printed "down to 0× worse" and said the opposite of the
    truth.  `ratio` is sigma_other / sigma_ref over the map, so > 1 is worse.
    """
    w = float(np.max(ratio))
    if w > 1.0:
        return f"down to {w:.0f}× worse {where}"
    return f"and never worse — its thinnest margin {where} is still {1.0 / w:.1f}×"


def _reach_gain_row(grid, cases, ref, w=22, cw=12, lbl=None):
    """
    The reach maps' own gain row: the median over the body of sigma_ref /
    sigma_case.  TABLES 1-4 all carry a gain against SH, and a map that only
    reported percentages would be the one place the reader had to read a
    colour bar to get one.
    """
    cells = []
    for k in cases:
        ok = np.isfinite(grid[ref]) & np.isfinite(grid[k])
        cells.append(
            "" if k == ref else _gain(float(np.median(grid[ref][ok] / grid[k][ok])))
        )
    name = ref if lbl is None else lbl[ref]
    print(f"  {'median gain vs ' + name:{w}s} " + " ".join(f"{c:>{cw}}" for c in cells))


def perf_table(names, cases, err, sig, ref=None, name_w=22, case_w=22):
    """
    THE table shape for every performance number in this study.

    The mass-fraction half and the position half used to be reported in
    different currencies — an analytic 1σ for the masses, a Monte-Carlo RMS for
    the positions — so the two halves of one experiment could not be read
    against each other, and the covariance check lived in a third table.  One
    row here is one (component, observation model) pair, and it carries both:

      RMS (MC)   realized root-mean-square error over the truth interiors.
                 This is EXACTLY what the histograms and the bar charts plot,
                 so the tables are the figures' own numbers rather than a
                 second statistic standing next to them.
      median     the MC median — the figures' peak, quoted because |error| is
                 skewed and the mean sits above it.
      1σ (pred)  the analytic 1σ from (A^T W A)^-1 (positions: the joint
                 Fisher), combined over the same interiors as an RMS so it
                 pairs with the column beside it.
      RMS/1σ     their ratio: ≈ 1 says the covariance predicts the error the
                 estimator actually makes.  This absorbs the old TABLE 1b.
      gain       `ref`'s value over this row's, for ALL THREE currencies (RMS,
                 median, 1σ) — how much better this model is than the
                 reference one (SH alone).  The RMS and 1σ gains agree where
                 the fit is linear and the covariance holds, and where they
                 disagree the estimator is the reason; the median gain is the
                 same ratio on the figures' peak, robust to the tail.

    `err` and `sig` are {case: (n_interiors, len(names))}; the reduction is
    done here so pt1 and pt2 cannot drift apart in how they average.
    """
    ref = cases[0] if ref is None else ref
    A = lambda d, k: np.atleast_2d(np.asarray(d[k], float).T).T
    R = {k: np.sqrt(np.mean(A(err, k) ** 2, axis=0)) for k in cases}
    M = {k: np.median(np.abs(A(err, k)), axis=0) for k in cases}
    S = {k: np.sqrt(np.mean(A(sig, k) ** 2, axis=0)) for k in cases}
    print(
        f"  {'component':{name_w}s} {'model':{case_w}s} {'RMS (MC)':>10} "
        f"{'median':>10} {'1σ (pred)':>10} {'RMS/1σ':>7} {'gain RMS':>9} "
        f"{'gain med':>9} {'gain 1σ':>8}"
    )
    for i, nm in enumerate(names):
        for c in cases:
            gr = "" if c == ref else _gain(R[ref][i] / R[c][i])
            gm = "" if c == ref else _gain(M[ref][i] / M[c][i])
            gs = "" if c == ref else _gain(S[ref][i] / S[c][i])
            print(
                f"  {_pad(nm if c == cases[0] else '', name_w)} {c:{case_w}s} "
                f"{R[c][i]:10.2e} {M[c][i]:10.2e} {S[c][i]:10.2e} "
                f"{R[c][i] / S[c][i]:7.2f} {gr:>9} {gm:>9} {gs:>8}"
            )
    return R, M, S


def tex_perf_rows(rows, cases, R, M, S, labels=None, num=None):
    """
    `perf_table`'s numbers as the paper's llcccccc tabular body: component,
    model, RMS, median, 1σ, then the gain on each against cases[0] ("---" in
    the reference row).  `labels` maps case -> the paper's "(A) SH" style
    name; `num` formats one value, already in $...$.
    """
    labels = labels or {}
    num = num or _tex_num
    ref = cases[0]
    gx = lambda g: rf"${_gain(g)[:-1]}\times$"
    for i, nm in enumerate(rows):
        for k in cases:
            if k == ref:
                gr = gm = gs = "---"
            else:
                gr, gm, gs = (gx(D[ref][i] / D[k][i]) for D in (R, M, S))
            print(
                rf"  {nm if k == ref else ''} & {labels.get(k, k)} & {num(R[k][i])} "
                rf"& {num(M[k][i])} & {num(S[k][i])} & {gr} & {gm} & {gs} \\"
            )


def results_report(res, tex=True):
    """
    Every number worth quoting, as aligned tables and as LaTeX tabular bodies.
    The figures deliberately carry no values, so this is the single place the
    numbers live — copy a block straight into the paper.
    """
    names, tmc, det = res["names"], res["truth_mc"], res["det"]
    ft = res["beta_true"]
    # The two performance tables take the same input: realized error and
    # predicted 1σ, one column per component, one matrix per case.  The bulk
    # β̃ is a component of the mass fit (it is 1 − Σβ, estimated with the rest)
    # but not of the position fit, which is why only the mass matrix carries it.
    nms = [n.replace(r"$\tilde\beta$", "β̃") for n in names]
    row_m = nms + ["body β̃"]
    err_m = {k: np.column_stack([tmc["dev"][k], tmc["dev_bulk"][k]]) for k in CASES}
    sig_m = {k: np.column_stack([tmc["sig"][k], tmc["bulk_sig"][k]]) for k in CASES}

    print(f"\n{SEP}\n  RESULTS  (figures carry no numbers; quote from here)\n{SEP}")

    # β < 0 is a DEFICIT, not a negative mass — the anomalies are contrasts on
    # top of the bulk, so the sign is the physics.  What has to hold is that the
    # implied density stays ≥ 0 (deficit) or below the densest realistic
    # inclusion (excess), which sets a minimum size for the equivalent sphere.
    adm = res["adm"]
    a_min, d_surf, d_obs, b_max = (
        adm["a_min"],
        adm["d_surf"],
        adm["d_obs"],
        adm["b_max"],
    )
    print(
        f"\n  TABLE 0 — physical admissibility of the truth anomalies "
        f"(excess ceiling Δρ/ρ = {EXCESS_CONTRAST:.2f})"
    )
    print(
        f"  {'component':22s} {'β':>8} {'Δρ/ρ':>7} {'a_min':>8} {'to surf':>8} "
        f"{'to obs':>8} {'β_max':>9}  verdict"
    )
    for k, nm in enumerate(names):
        ratio = -1.0 if ft[k] < 0 else EXCESS_CONTRAST
        if a_min[k] > d_surf[k]:
            v = "breaches the surface"
        elif a_min[k] > d_obs[k]:
            v = "field points inside it"
        else:
            v = "buried, clear of the data — exact"
        print(
            f"  {nm:22s} {ft[k]:+8.3f} {ratio:+7.2f} {a_min[k]:8.3f} "
            f"{d_surf[k]:8.3f} {d_obs[k]:8.3f} {b_max[k]:+9.4f}  {v}"
        )
    print(
        f"  body β̃ = {res['beta_bulk']:.3f} > 0, and Σβ + β̃ = 1 exactly, so the "
        "total mass is conserved and positive."
    )
    step1_table([res["step1"]], ["pt1"])
    ch_set_table([res["ch_sets"]], ["pt1"])
    # TABLES 1 and 2 are the same table twice: one for the mass fractions, one
    # for the positions, both realized-vs-predicted with both gains, because
    # they are two halves of one experiment (every mass redrawn and fitted /
    # every position redrawn and fitted) and the paper prints them side by side.
    # The truth β of each component is TABLE 0's first column; it is constant
    # across the models and would only repeat here.
    print(
        f"\n  TABLE 1 — mass fraction, {len(tmc['sig'][SH_ONLY])} truth interiors, "
        "error [-]"
    )
    Rm, Mm, Sm = perf_table(row_m, list(CASES), err_m, sig_m)

    pe, dax = tmc["err"], tmc["d_axis"]
    print(
        f"\n  TABLE 2 — anomaly position, {len(pe[SH_ONLY])} truth interiors, "
        f"error [LU]; all {3 * len(names)} coordinates fitted jointly"
    )
    Rp, Mp, Sp = perf_table(nms, list(CASES), tmc["err_all"], tmc["pos_sig"])
    print(
        f"  (figure 3(a) histograms the {nms[res['target']]} row — the anomaly "
        "the patch was placed for, the same one TABLE 1's histogram shows)"
    )
    if "fit_counts" in tmc:
        print(fit_counts_line(tmc["fit_counts"]))
    # TABLES 1 and 2 each fix the other parameter set at the truth (masses with
    # positions known, positions with masses known).  This is what that costs.
    print(
        "\n  TABLE 2b — mass/position coupling, nominal interior (analytic Fisher):"
        "\n  TABLES 1-2 hold the other set at the truth; here β and p are free"
        " together.\n  ratio = free/known; 1.00 means the split design hides"
        " nothing for that row."
    )
    coupling_table(nms, list(CASES), res["coupling"])
    ed = np.quantile(dax, [0, 0.25, 0.5, 0.75, 1.0])
    ed[-1] += 1e-9
    # Each model gets its own gain column here, as everywhere else in this
    # report, rather than one column for the SH -> SH+CH end-to-end ratio: the
    # question this table answers is which model wins WHERE, and that needs CH
    # alone to be readable against SH alone.
    print(f"\n  TABLE 3 — CH-target position error vs distance from the cylinder axis")
    print(
        f"  {'range [LU]':>16} {'n':>4} "
        + " ".join(f"{'median ' + k:>15} {'gain':>8}" for k in CASES)
    )
    for lo, hi in zip(ed[:-1], ed[1:]):
        m = (dax >= lo) & (dax < hi)
        if m.sum():
            cells = []
            for k in CASES:
                g = (
                    ""
                    if k == SH_ONLY
                    else _gain(np.median(pe[SH_ONLY][m]) / np.median(pe[k][m]))
                )
                cells.append(f"{np.median(pe[k][m]):15.2e} {g:>8}")
            print(f"  {lo:6.3f}–{hi:6.3f} {int(m.sum()):4d} " + " ".join(cells))

    sp = {
        # `cov` is keyed per case AND per anomaly now; TABLE 4 quotes the target.
        # The 3-D norm √tr C, not a per-coordinate σ: the currency of TABLES 2
        # and 6 (figure 3(b) draws its x–z ellipse).
        k: np.sqrt(np.trace(tmc["cov"][k][res["target"]]))
        for k in CASES
    }
    # Rows are MODELS here, as in TABLES 1-3, so the gain is a column rather
    # than a single end-to-end ratio bolted onto the right edge.
    print(f"\n  TABLE 4 — single nominal interior: detail and detection limit")
    print(
        f"  {'model':22s} {'1σ on |Δp| [LU]':>22} {'gain':>8} "
        f"{'detectable β_0':>15} {'gain':>8}"
    )
    for k in CASES:
        g1 = "" if k == SH_ONLY else _gain(sp[SH_ONLY] / sp[k])
        g2 = "" if k == SH_ONLY else _gain(det["thr"][SH_ONLY] / det["thr"][k])
        print(
            f"  {k:22s} {sp[k]:22.2e} {g1:>8} {det['thr'][k]:15.2e} {g2:>8}"
        )
    # Per-OBSERVABLE, not per-model: these describe the SH and CH coefficient
    # blocks themselves, which the joint fit shares, so they have no gain column.
    print(
        f"  {'':22s} {'SH block':>22} {'':>8} {'CH block':>15}\n"
        f"  {'discrepancy-to-noise':22s} {res['snr_sh']:22.1f} {'':>8} "
        f"{res['snr_ch']:15.1f}\n"
        f"  {'post-fit residual [σ]':22s} {res['rms_post_sh']:22.2f} {'':>8} "
        f"{res['rms_post_ch']:15.2f}"
    )

    # ── TABLE 5 — the reach map, reduced to numbers ───────────────────────
    rm = res["reach"]
    print("\n  TABLE 5 — reach: fraction of the body each model can see")
    print(f"  {'threshold σ_β':22s} " + " ".join(f"{k:>12}" for k in CASES))
    for thr in REACH_LEVELS_MASS:
        cells = []
        for k in CASES:
            v = rm["sigma"][k]
            ok = np.isfinite(v)
            cells.append(f"{100.0*np.sum(v[ok] < thr)/max(1, ok.sum()):11.1f}%")
        print(f"  {'below ' + f'{thr:.0e}':22s} " + " ".join(f"{c:>12}" for c in cells))
    a_, b_ = rm["sigma"][SH_ONLY], rm["sigma"][CH_ONLY]
    ok = np.isfinite(a_) & np.isfinite(b_)
    ratio = (b_ / a_)[ok]
    _reach_gain_row(rm["sigma"], CASES, SH_ONLY)
    print(
        f"  {'dynamic range, best/worst':22s} "
        + " ".join(
            f"{_gain(np.nanmax(v[np.isfinite(v)]) / np.nanmin(v[np.isfinite(v)])):>12}"
            for v in (rm["sigma"][k] for k in CASES)
        )
    )
    print(
        f"  ⇒ CH alone beats SH alone over {100.0*np.sum(ratio < 1)/ratio.size:.0f}% "
        f"of the cross-section: up to\n    {1.0/ratio.min():.0f}× better under the "
        f"patch, {_worst_clause(ratio, 'on the far side')}.  SH is one flat "
        f"field of view,\n    CH one sharp peak, which is why the joint fit is "
        f"worth making."
    )
    # ── TABLE 5b — the same reach, for POSITION ───────────────────────────
    rp = rm["sigma_pos"]
    print(
        f"\n  TABLE 5b — reach, position: fraction of the body where a test "
        f"anomaly (β = {rm['beta_test']:.2f}) is placed to"
    )
    print(f"  {'threshold 1σ |Δp| [LU]':22s} " + " ".join(f"{k:>12}" for k in CASES))
    for thr in REACH_LEVELS_POS:
        cells = []
        for k in CASES:
            v = rp[k]
            ok = np.isfinite(v)
            cells.append(f"{100.0*np.sum(v[ok] < thr)/max(1, ok.sum()):11.1f}%")
        print(f"  {'below ' + f'{thr:.0e}':22s} " + " ".join(f"{c:>12}" for c in cells))
    _reach_gain_row(rp, CASES, SH_ONLY)
    a_, b_ = rp[SH_ONLY], rp[CH_ONLY]
    ok = np.isfinite(a_) & np.isfinite(b_)
    ratio = (b_ / a_)[ok]
    print(
        f"  ⇒ CH alone places it better than SH alone over "
        f"{100.0*np.sum(ratio < 1)/ratio.size:.0f}% of the cross-section: up to "
        f"{1.0/ratio.min():.0f}× better\n    under the patch, "
        + _worst_clause(ratio, "on the far side")
        + "."
    )

    if not tex:
        return
    print(f"\n{'-'*70}\n  LaTeX tabular bodies\n{'-'*70}")
    # Both tabulars have the same columns, in the same order, as the terminal
    # tables above: component, model, RMS, median, predicted 1σ, gain on each.
    for cap, rows, R, M, S in (
        (r"% Table 1 — mass fraction: RMS (MC), median (MC), 1\sigma (pred), gains vs SH", row_m, Rm, Mm, Sm),
        (r"% Table 2 — position [LU]: RMS (MC), median (MC), 1\sigma (pred), gains vs SH", nms, Rp, Mp, Sp),
    ):
        print(f"  {cap}")
        tex_perf_rows(
            rows, list(CASES), R, M, S,
            labels={SH_ONLY: "(A) SH", CH_ONLY: "(B) CH", SH_CH: "(C) SH+CH"},
        )


def run_experiment(
    Lmax_sh=6,
    n_cyl_pts=500,  # field samples in the cylinder -- geometry, NOT an MC size
    detail=False,  # verbose narrative; the tables at the end carry the numbers
    # Every Monte-Carlo size below reads n_<role>_<experiment>:
    #   n_truth_*  how many truth interiors are drawn, one noisy fit each
    #   n_cloud_*  extra draws for the ONE interior the ellipse panel shows
    # with _m = mass fractions (experiment 1), _p = positions (experiment 2).
    # ── experiment 1 — MASS FRACTIONS  (400 linear fits) ──────────────────
    # ONE noisy fit per interior: the MC is over BODIES, not over noise.  The
    # covariance is checked separately by the n_cloud_m draws at one interior.
    n_truth_m=500,
    n_cloud_m=1000,  # the cloud behind fig 2a's covariance ellipses
    truth_mag=(0.001, 0.006),  # |beta_j| ~ U(band), random sign, |Σβp| ≤ COM_COF_MAX
    seed_mass=101,  # which set of truth interiors gets drawn
    # ── experiment 2 — POSITIONS  (300 nonlinear fits + the cloud) ────────
    # Same design, and these are TRF fits with a numerical Jacobian: they
    # dominate the runtime, so raise n_truth_p last and the mass sizes first.
    n_truth_p=500,
    n_cloud_p=1000,  # the cloud behind fig 3's covariance ellipse
    pos_spread=0.20,  # truth positions jitter within this radius of the site
    seed_pos=202,
    pos_start_offset=0.03,  # how far the nonlinear fit starts from the truth
    # ── the CH cylinder ────────────────────────────────────────────────────
    cyl_radius=0.12,
    cyl_height=0.40,
    cyl_gap=0.005,  # lift of the cylinder base above the +z pole
    target=0,  # which anomaly the cylinder is placed over / the CH target
    # ── detection sweep (figure 2b) ────────────────────────────────────────
    n_sweep=1000,  # noise draws at each grid point, per case
    # log10 span of the true-anomaly sweep.  The 3σ crossings sit at β_0 = 3σ,
    # ≈ 2.6–8.3e-5 under the one-Doppler budget, so the span brackets them by
    # ~1.5 decades each side and still reaches the nominal β_0 = 3e-3.
    # (-4.5, -0.7) was sized for the old σ_SH ≈ 3e-3 and left the crossings
    # on the left edge, SH+CH never crossing at all.
    det_range=(-6.0, -2.0),
    det_n=16,
    map_n=61,  # grid resolution of the reach map (x-z slice, body-masked)
    outdir=FIG_DIR,
    verbose=True,
):
    """
    Both observables carry the noise of ONE Doppler OD budget (NOISE MODEL):
    the SH Stokes coefficients from the home orbit (`sh_noise`), the CH block
    from the low passes, through step 1 (`ch_model_for`: least-squares CH
    coefficients of the acceleration samples with their full covariance) and
    step 2 here (the mascons fitted to them).  What is FITTED is the
    discrepancy between the measurement and the known constant-density model.
    Step 1's CH set is checked against the total field every run
    (`step1_check`, TABLE S1).
    """
    V, F, tm, Rb = load_eros()
    Rref = Rb
    zmax = V[:, 2].max()
    names, P, beta_true = mascon_arrays()
    bulk = Bulk(V, F)
    beta_bulk = bulk_fraction(beta_true)

    if verbose:
        print(SEP)
        print(
            "  Interior-density recovery: SH  vs  CH  vs  SH+CH   "
            "(Eros, normalized units)"
        )
        print(SEP)
        print(
            f"  Brillouin R* = {Rb:.3f} LU,  z_max = {zmax:.3f} LU,  "
            f"volume = {bulk.volume:.4f} LU³"
        )
        print(
            f"  BULK: constant-density polyhedron, β̃ = 1 − Σβ = {beta_bulk:.3f} "
            f"of M*  (C̄20 = "
            f"{bulk.stokes(SH_LMIN, Lmax_sh, Rref)[_sh_count(1, SH_LMIN)]:+.4f})"
        )
        print("  anomalies (truth mass fractions β_j, + = excess, − = deficit):")
        for nm, p, fr in zip(names, P, beta_true):
            print(f"    {nm:22s} p={np.round(p,3)}  β={fr:+.3f}  depth={zmax-p[2]:.3f}")

    # cylinder of near-surface data over the anomaly (+z pole)
    cyl = Cylinder(
        center=np.array([0.0, 0.0, zmax + cyl_gap]),
        radius=cyl_radius,
        height=cyl_height,
    )
    obs = ch_sample_points(cyl, n=n_cyl_pts)
    obs = obs[~inside_body(tm, V, F, obs)]
    r_obs = np.linalg.norm(obs, axis=1)

    # Are the truth anomalies physically realizable?  β < 0 is a deficit, not a
    # negative mass; the real constraint is on the density it implies.
    a_min, d_surf, d_obs, b_max = admissibility(
        P, beta_true, beta_bulk, bulk.volume, obs, tm
    )

    # DISCREPANCY designs: every column is (point mass at p_j) − (same mass
    # spread through the body), so β is estimated against the constant-density
    # model rather than against vacuum.
    A_sh = A_stokes_contrast(P, bulk, SH_LMIN, Lmax_sh, Rref)
    # field samples -> CH observable: step 1's coefficients, whitened by their
    # full covariance (σ = 1 on every one)
    chm = ch_model_for(cyl, obs)
    ch_op = chm.op
    A_ch = ch_op @ A_field_contrast(P, bulk, obs)
    # is step 1's CH set valid for the TOTAL field in the cylinder?
    s1 = step1_check(chm, obs, beta_true, P, bulk, V, F, tm)
    ch_sets = ch_set_compare(cyl, obs, beta_true, P, bulk, V, F, tm)  # TABLE S1b

    # One σ per datum on both observables, from the OD budget (NOISE MODEL);
    # the measured totals (bulk + anomalies) only feed the spectra.
    y_sh_tot = sh_coefficients_total(beta_true, P, bulk, SH_LMIN, Lmax_sh, Rref)
    y_ch_tot = ch_coefficients_total(beta_true, P, bulk, obs, ch_op)
    sig_sh = sh_noise(A_sh.shape[0], Rref, cyls=[cyl])
    sig_ch = chm.sigma
    blocks = case_blocks(A_sh, sig_sh, A_ch, sig_ch)
    if verbose:
        print(
            f"  cylinder over anomaly: {len(obs)} vacuum pts, "
            f"|r|∈[{r_obs.min():.2f},{r_obs.max():.2f}] ⊂ Brillouin {Rb:.2f}"
        )
        print(
            f"  observables: SH deg {SH_LMIN}..{Lmax_sh} ({A_sh.shape[0]} coeffs)"
            f" | CH {len(sig_ch)} normalized coeffs (step 1, full covariance)"
            "  [no Σβ=1 row — the mass budget is structural]"
        )
        print("  noise: one Doppler OD budget for both blocks (NOISE MODEL)")
        sh_budget_report(Rref, sig_sh, SH_LMIN, Lmax_sh, [cyl])
        ch_model_report(chm)
        print(
            f"  step 1 check: total field predicted at {s1['n_test']} held-out points, "
            f"max |Δg|/|g| = {s1['max']:.2%} ({'valid' if s1['ok'] else 'FAILS'} "
            f"at {STEP1_TOL:.0%})"
        )

    # ── PART 1 — mass fractions ────────────────────────────────────────────
    # Covariance per case, then reduced to the number that gets quoted — the
    # same two steps PART 2 takes.  A vector parameter there, separate scalars
    # here, so the reducer differs (`posterior_norm` vs `posterior_sigma`) and
    # nothing else does.
    C_mass = {k: mass_fraction_covariance(blocks[k]) for k in CASES}
    sd_mass = {k: posterior_sigma(C_mass[k]) for k in CASES}
    one_ = np.ones(len(P))
    sd_bulk = {k: float(np.sqrt(one_ @ C_mass[k] @ one_)) for k in CASES}
    mass_gain = sd_mass[SH_ONLY] / sd_mass[SH_CH]
    if verbose and detail:
        print(f"\n{'-'*70}\n  PART 1 — MASS-FRACTION UNCERTAINTY (1σ on β_j)\n{'-'*70}")
        print(
            f"  {'anomaly':22s} {'depth':>6} "
            + " ".join(f"{k:>11s}" for k in CASES)
            + f" {'gain':>7}"
        )
        for j, (nm, p) in enumerate(zip(names, P)):
            print(
                f"  {nm:22s} {zmax-p[2]:6.3f} "
                + " ".join(f"{sd_mass[k][j]:11.2e}" for k in CASES)
                + f" {mass_gain[j]:6.1f}×"
            )

    # ── PART 2 — position of the near-surface anomaly ───────────────────────
    # JOINT and sliced to the target, like everything else that reports a
    # position: this block is a DETAIL of TABLE 2, so it has to be TABLE 2's
    # number, not the tighter one a one-at-a-time fit would give.
    C_pos_all = position_covariance_joint(
        P,
        obs,
        sig_sh,
        sig_ch,
        Lmax_sh,
        Rref,
        ch_op,
        masses=beta_true,
        prior_sigma=POS_PRIOR_SIGMA,
    )
    sl = slice(3 * target, 3 * target + 3)
    C_pos = {k: C_pos_all[k][sl, sl] for k in CASES}
    rms_pos = {k: posterior_norm(C_pos[k]) for k in CASES}
    pos_gain = rms_pos[SH_ONLY] / rms_pos[SH_CH]
    if verbose and detail:
        print(
            f"\n{'-'*70}\n  PART 2 — POSITION OF NEAR-SURFACE ANOMALY "
            f"(β={beta_true[target]:+.3f})\n{'-'*70}"
        )
        print(
            "  position 1σ RMS:  "
            + "   ".join(f"{k}={rms_pos[k]:.3e} LU" for k in CASES)
            + f"   → {pos_gain:.0f}× tighter"
        )

    # ── PART 2b — the split design's blind spot ─────────────────────────────
    # Experiments 1 and 2 each hand the fit the OTHER parameter set as known.
    # One joint (β, p) Fisher at the nominal interior says what that hides.
    Jsh_p, Jch_p = position_jacobians(P, obs, Lmax_sh, Rref, ch_op, beta_true)
    coupling = {
        SH_ONLY: mass_position_coupling([(A_sh, Jsh_p, sig_sh)], len(P)),
        CH_ONLY: mass_position_coupling([(A_ch, Jch_p, sig_ch)], len(P)),
        SH_CH: mass_position_coupling(
            [(A_sh, Jsh_p, sig_sh), (A_ch, Jch_p, sig_ch)], len(P)
        ),
    }

    # ══ EXPERIMENTS 1 & 2 — MONTE-CARLO OVER THE TRUTH ═════════════════════
    # Experiment 1 resamples the truth MASSES, experiment 2 the truth POSITION
    # of the shallow anomaly.  Each draw is a different interior, refitted from
    # scratch, so the spread reported below is over INTERIORS — "would this
    # conclusion survive a different body?" — rather than over noise draws at
    # one hard-coded truth, which only answers "how precise is this one fit?".
    tmm = truth_mc_masses(
        P,
        bulk,
        obs,
        cyl,
        Lmax_sh,
        Rref,
        n_truth=n_truth_m,
        seed=seed_mass,
        beta_ref=beta_true,
        tgt=target,
        n_cloud=n_cloud_m,
        mag=truth_mag,
        chm=chm,
    )
    tp = truth_mc_position(
        P,
        beta_true,
        bulk,
        obs,
        cyl,
        Lmax_sh,
        Rref,
        V,
        F,
        tm,
        n_truth=n_truth_p,
        seed=seed_pos,
        start_offset=pos_start_offset,
        spread=pos_spread,
        n_cloud=n_cloud_p,
        chm=chm,
    )
    tp_err, tp_dax = tp["err"], tp["d_axis"]
    if verbose and detail:
        print(
            f"\n{'='*70}\n  EXPERIMENT 1 — MASS FRACTIONS, Monte-Carlo over "
            f"{n_truth_m} truth interiors\n{'='*70}"
        )
        print(
            f"  truth |β| ~ U[{truth_mag[0]:g},{truth_mag[1]:g}] with random signs, "
            f"|Σβp| ≤ {COM_COF_MAX:.2e} LU ({COM_COF_MAX * LU_KM * 1e3:.0f} m); "
            "positions fixed"
        )
        # The same `perf_table` the RESULTS section prints, so this running
        # commentary and the final tables cannot disagree about a number or
        # about what a gain means.
        perf_table(
            [n.replace(r"$\tilde\beta$", "β̃") for n in names] + ["body β̃"],
            list(CASES),
            {
                k: np.column_stack([tmm["dev"][k], tmm["dev_bulk"][k]])
                for k in CASES
            },
            {
                k: np.column_stack([tmm["sig"][k], tmm["bulk_sig"][k]])
                for k in CASES
            },
        )
        print(
            f"\n{'='*70}\n  EXPERIMENT 2 — ANOMALY POSITION, Monte-Carlo over "
            f"{n_truth_p} truth positions\n{'='*70}"
        )
        print(
            f"  EVERY anomaly is jittered within {pos_spread} LU of its own site "
            f"and all {3*len(P)} coordinates are fitted jointly"
        )
        print("  (one noise draw each; every anomaly gets a row)")
        perf_table(
            [n.replace(r"$\tilde\beta$", "β̃") for n in names],
            list(CASES),
            tp["err_all"],
            tp["pos_sig"],
        )
        print(fit_counts_line(tp["fit_counts"]))
        edges = np.quantile(tp_dax, [0.0, 0.25, 0.5, 0.75, 1.0])
        edges[-1] += 1e-9
        print(f"\n  by horizontal distance from the cylinder axis (quartiles):")
        print(
            f"  {'range [LU]':>14} {'n':>4} "
            + " ".join(f"{'median ' + k:>15s} {'gain':>8}" for k in CASES)
        )
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (tp_dax >= lo) & (tp_dax < hi)
            if m.sum() == 0:
                continue
            cells = []
            for k in CASES:
                g = (
                    ""
                    if k == SH_ONLY
                    else _gain(np.median(tp_err[SH_ONLY][m]) / np.median(tp_err[k][m]))
                )
                cells.append(f"{np.median(tp_err[k][m]):15.2e} {g:>8}")
            print(f"  {lo:5.3f}–{hi:5.3f} {int(m.sum()):4d} " + " ".join(cells))
        print(
            "  ⇒ the gain barely moves across the site, so it is a property "
            "of the patch\n    covering the anomaly — not of the anomaly "
            "landing on one lucky spot."
        )

    # ── COEFFICIENT SPECTRA: homogeneous vs heterogeneous, pre/post fit ────
    # One noisy realization, fitted jointly, so fig 3 can show the residual
    # collapsing from the pre-fit discrepancy onto the noise floor.
    rng_sp = np.random.default_rng(99)
    d_sh, d_ch = A_sh @ beta_true, A_ch @ beta_true  # = CS_hetero − CS_homog
    dat_sh = d_sh + rng_sp.normal(0.0, sig_sh)
    dat_ch = d_ch + rng_sp.normal(0.0, sig_ch)
    Aw = np.vstack([A_sh / sig_sh[:, None], A_ch / sig_ch[:, None]])
    yw = np.concatenate([dat_sh / sig_sh, dat_ch / sig_ch])
    beta_hat, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    if verbose and detail:
        snr = lambda d, sg: float(np.sqrt(np.mean((d / sg) ** 2)))
        print(
            f"\n  discrepancy-to-noise per datum (RMS of Δ/σ):"
            f"  SH {snr(d_sh, sig_sh):.1f}   CH {snr(d_ch, sig_ch):.1f}"
        )

    r_sh = (dat_sh - A_sh @ beta_hat) / sig_sh
    r_ch = (dat_ch - A_ch @ beta_hat) / sig_ch
    snr_sh = float(np.sqrt(np.mean((d_sh / sig_sh) ** 2)))
    snr_ch = float(np.sqrt(np.mean((d_ch / sig_ch) ** 2)))

    # CH spectra in the coefficients themselves: step 1's ĉ (un-whitened),
    # √diag Σ_c, and the factor T of Σ_c = T Tᵀ (fig 4 whitens with it)
    cmap, csig = chm.to_coef, chm.coef_sigma
    spectra = dict(
        sh=dict(
            homog=bulk.stokes(SH_LMIN, Lmax_sh, Rref),
            hetero=y_sh_tot,
            diff=d_sh,
            sigma=sig_sh,
            data=dat_sh,
            model=A_sh @ beta_hat,
        ),
        ch=dict(
            homog=cmap @ (ch_op @ bulk.field(obs)),
            hetero=cmap @ y_ch_tot,
            diff=cmap @ d_ch,
            sigma=csig,
            T=cmap,
            data=cmap @ dat_ch,
            model=cmap @ (A_ch @ beta_hat),
        ),
        beta_hat=beta_hat,
        Lmin=SH_LMIN,
        Lmax=Lmax_sh,
        # order m of every CH coefficient (fig 4 groups on it)
        ch_m=chm.m,
    )
    # ── the same mass fit in EVERY observation model (fig 4d) ──────────────
    # Fig 4 shows the SH + CH fit only.  The same measured coefficients (the
    # same noise draw) are fitted here by SH alone and by CH alone too.  The
    # pre-fit discrepancy does not depend on the model; a post-fit residual
    # exists only in the blocks the model fits, so SH only has no CH curve and
    # CH only no SH curve: `model_case` holds the fitted model per case.
    def _ls_case(As, ys, ss):
        Awk = np.vstack([A / s[:, None] for A, s in zip(As, ss)])
        ywk = np.concatenate([y / s for y, s in zip(ys, ss)])
        return np.linalg.lstsq(Awk, ywk, rcond=None)[0]

    beta_case = {
        SH_ONLY: _ls_case([A_sh], [dat_sh], [sig_sh]),
        CH_ONLY: _ls_case([A_ch], [dat_ch], [sig_ch]),
        SH_CH: beta_hat,
    }
    spectra["sh"]["model_case"] = {k: A_sh @ beta_case[k] for k in (SH_ONLY, SH_CH)}
    spectra["ch"]["model_case"] = {
        k: cmap @ (A_ch @ beta_case[k]) for k in (CH_ONLY, SH_CH)
    }
    # ── the same spectra for the POSITION fit (masses at truth) ────────────
    # The measured coefficients above (homogeneous + discrepancy + the same
    # noise), fitted for every anomaly position at once, from the offset start
    # and through the χ² gate TABLE 2 uses (`fit_positions_joint`), in every
    # observation model:
    #     PRE-fit  = measured − model at the start (truth + pos_start_offset),
    #                the same start, hence the same curve, in every model
    #     POST-fit = measured − model at the fitted positions
    # Stored as fig 4 reads them: pre = data, post = data − model; `model` is
    # the SH + CH fit (fig 4), `model_case` every model's (fig 4d).
    n_a = len(P)
    bnd_p = (np.tile(V.min(axis=0), n_a), np.tile(V.max(axis=0), n_a))
    meas_p = [bulk.stokes(SH_LMIN, Lmax_sh, Rref) + dat_sh, ch_op @ bulk.field(obs) + dat_ch]
    sig_p = [sig_sh, sig_ch]
    x0_p = np.clip((P + pos_start_offset).ravel(), bnd_p[0], bnd_p[1])
    pick = {SH_ONLY: [0], CH_ONLY: [1], SH_CH: [0, 1]}  # blocks of each model
    r0, r1_case, x_case, status_case = None, {}, {}, {}
    for k in CASES:
        args_k = (
            [meas_p[i] for i in pick[k]], [sig_p[i] for i in pick[k]],
            beta_true, bulk, Lmax_sh, Rref, obs, ch_op, k,
        )
        x_k, status_case[k] = fit_positions_joint(
            x0_p, args_k, bnd_p, V, F, tm, pos_start_offset
        )
        fwd_k = lambda x: _pos_forward_joint(x, beta_true, bulk, Lmax_sh, Rref, obs, ch_op, k)
        r1_case[k] = dict(zip(pick[k], [m - f for m, f in zip(args_k[0], fwd_k(x_k))]))
        x_case[k] = x_k
        if k == SH_CH:  # the start residual, the same in every model
            r0 = [m - f for m, f in zip(meas_p, fwd_k(x0_p))]
    x_p = x_case[SH_CH]
    r1 = [r1_case[SH_CH][0], r1_case[SH_CH][1]]
    spectra_pos = dict(
        sh=dict(
            sigma=sig_sh, data=r0[0], model=r0[0] - r1[0],
            model_case={k: r0[0] - r1_case[k][0] for k in (SH_ONLY, SH_CH)},
        ),
        ch=dict(
            sigma=csig, T=cmap, data=cmap @ r0[1], model=cmap @ (r0[1] - r1[1]),
            model_case={k: cmap @ (r0[1] - r1_case[k][1]) for k in (CH_ONLY, SH_CH)},
        ),
        p_hat=x_p.reshape(-1, 3),
        # 0 = passed the χ² gate from the start, 1 = rescued, 2 = still fails
        status=status_case,
        Lmin=SH_LMIN,
        Lmax=Lmax_sh,
        ch_m=chm.m,
    )
    # smallest detectable anomaly (part of Experiment 1: positions fixed)
    f_base = beta_true.copy()
    mu_grid = np.logspace(*det_range, det_n)  # swept truth mass fraction beta_0
    det = detection_sweep(A_sh, sig_sh, A_ch, sig_ch, f_base, mu_grid, n_mc=n_sweep)
    if verbose and detail:
        print(f"\n  smallest detectable anomaly (3σ fit scatter):")
        for k in CASES:
            g = (
                f"   → {det['thr'][SH_ONLY]/det['thr'][k]:.0f}× smaller anomaly "
                f"detectable"
                if k != SH_ONLY
                else ""
            )
            print(f"    {k:9s}: μ_min = {det['thr'][k]:.2e}{g}")

    # where each observable can see an anomaly AT ALL — the panel that says what
    # the CH-only column in the tables means geometrically
    reach = reach_map(
        bulk, [obs], [ch_op], [sig_ch], sig_sh, Lmax_sh, Rref, V, F, tm, n=map_n
    )

    res = dict(
        V=V,
        F=F,
        Rb=Rb,
        zmax=zmax,
        cyl=cyl,
        obs=obs,
        P=P,
        names=names,
        beta_true=beta_true,
        bulk=bulk,
        beta_bulk=beta_bulk,
        adm=dict(a_min=a_min, d_surf=d_surf, d_obs=d_obs, b_max=b_max),
        target=target,
        sd_mass=sd_mass,
        sd_bulk=sd_bulk,
        mass_gain=mass_gain,
        C_pos=C_pos,
        rms_pos=rms_pos,
        pos_gain=pos_gain,
        coupling=coupling,
        reach=reach,
        det=det,
        snr_sh=snr_sh,
        snr_ch=snr_ch,
        rms_post_sh=float(np.sqrt(np.mean(r_sh**2))),
        rms_post_ch=float(np.sqrt(np.mean(r_ch**2))),
        pos_spread=pos_spread,
        truth_mc=dict(**tmm, **tp),
        spectra=spectra,
        spectra_pos=spectra_pos,
        Lmax_sh=Lmax_sh,
        sig_sh=sig_sh,
        sig_ch=sig_ch,
        ch_model=chm,
        step1=s1,
        ch_sets=ch_sets,
    )
    make_plots(res, outdir=outdir)
    if verbose:
        results_report(res)
    return res


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 — PLOTS
# ═══════════════════════════════════════════════════════════════════════════


def set_axes_true_shape(ax, pts, pad=0.04):
    """
    Make a 3-D axes show the body's TRUE proportions.

    `ax.set_box_aspect([1, 1, 1])` makes the drawing BOX cubic, which is not the
    same thing: with autoscaled limits the three axes then cover different data
    ranges and an elongated body (Eros spans 1.60 × 0.71 × 0.58 LU) is stretched
    into something round.  Setting the box aspect to the data extents instead
    keeps the shape honest and the framing tight.
    """
    pts = np.asarray(pts, float)
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1e-9)
    lo, hi = lo - pad * span, hi + pad * span
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    # Thin the ticks.  The default locator fills each axis with as many labels as
    # its DATA range warrants, but a 3-D axis is drawn foreshortened — the short
    # axis of an elongated body ends up with ~8 labels crammed into a couple of
    # projected centimetres, running into each other and into the axis label.
    # Scale the count with the axis's share of the largest extent, so the long
    # axis keeps a useful number and the short ones are not overcrowded.
    frac = (hi - lo) / (hi - lo).max()
    for axis, f in zip((ax.xaxis, ax.yaxis, ax.zaxis), frac):
        axis.set_major_locator(mpl.ticker.MaxNLocator(nbins=max(3, round(5 * f))))


# ── 3-D rendering: one light for the whole scene ────────────────────────────
# mplot3d has no renderer.  `Poly3DCollection` is not lit at all, `plot_surface`
# lights itself from a direction of its own choosing, and a `scatter` marker is a
# flat disc that is the same size wherever in the scene it sits.  The geometry
# panels are the one place in these modules where the content IS a shape, so
# they are shaded by hand: the helpers below run a Blinn-Phong model over
# normals we compute, off ONE light shared by the body, the cylinders and the
# anomalies, so the highlights agree and the panel reads as a single scene
# rather than a pile of primitives.
#
# The light sits just above and to the left of mplot3d's default camera
# (elev 30, azim -60) — near enough to the eye that the lit face of everything
# turns toward the reader, far enough off it that the terminator still gives the
# curvature away.  Both vectors are in DATA coordinates, which is honest here
# because `set_axes_true_shape` gives the box the data's own proportions, so a
# data direction and a screen direction differ only by the projection.
LIGHT_DIR = np.array([0.32, -0.78, 0.54])
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)
VIEW_DIR = np.array([0.43, -0.75, 0.50])
VIEW_DIR = VIEW_DIR / np.linalg.norm(VIEW_DIR)


# Screen-right in DATA coordinates, for mplot3d's default camera: the page's
# horizontal axis is (-sin azim, cos azim, 0), independent of elevation.  A
# label pushed along it clears the ball it names on whichever side the reader
# sees as "beside", which leading spaces in the string cannot do — those are
# measured in points and the balls are measured in LU.
DEFAULT_AZIM = -60.0
SCREEN_RIGHT = np.array(
    [-math.sin(math.radians(DEFAULT_AZIM)), math.cos(math.radians(DEFAULT_AZIM)), 0.0]
)

# Screen-UP, the third leg of the same camera frame (`VIEW_DIR` x `SCREEN_RIGHT`
# is perpendicular to both by construction, so the rounding in `VIEW_DIR` costs
# nothing here).  With both legs in hand, two anomalies can be compared by the
# ROW of the page they share as well as by how far apart they are across it,
# which is what `place_labels` needs to decide where a name will fit.
SCREEN_UP = np.cross(VIEW_DIR, SCREEN_RIGHT)
SCREEN_UP = SCREEN_UP / np.linalg.norm(SCREEN_UP)


def phong_rgba(
    color,
    normals,
    alpha=1.0,
    ambient=0.40,
    diffuse=0.60,
    specular=0.55,
    shine=26.0,
    two_sided=False,
):
    """
    One RGBA per normal: Blinn-Phong lighting of `color` under `LIGHT_DIR`.

    ambient + diffuse·(n·l) is the body of the shading and the (n·h)^shine term
    is the highlight, added in WHITE so a glossy patch goes toward the paper
    rather than toward a lighter tint of the base — that white catchlight is
    what makes a disc read as a ball.

    `two_sided` lights a face by |n·l| instead of max(n·l, 0).  Closed meshes do
    not guarantee an outward winding, and a translucent shell shows its far side
    anyway, so for the body a face is lit by how it is ORIENTED and not by which
    way it happens to point; without it half of Eros comes out black.  An opaque
    sphere wants the one-sided form, whose dark half IS the terminator.
    """
    base = np.asarray(mpl.colors.to_rgb(color), float)
    n = np.asarray(normals, float)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    h = LIGHT_DIR + VIEW_DIR
    h = h / np.linalg.norm(h)
    d, s = n @ LIGHT_DIR, n @ h
    d, s = (
        (np.abs(d), np.abs(s))
        if two_sided
        else (np.clip(d, 0, None), np.clip(s, 0, None))
    )
    rgb = base * (ambient + diffuse * d)[..., None] + specular * (s**shine)[..., None]
    out = np.empty(rgb.shape[:-1] + (4,), float)
    out[..., :3] = np.clip(rgb, 0.0, 1.0)
    out[..., 3] = alpha
    return out


def _seal_seams(coll, lw=0.35):
    """
    Stroke every polygon of `coll` in its OWN face colour.

    A vector PDF draws each quad as a separate filled path with no stroke, and
    adjacent paths do not quite meet: the viewer leaves a hairline of white page
    between them, so a shaded ball comes out with a grid of light seams across
    it and the body picks up a crumpled texture that is not in the mesh.
    Stroking each polygon with its own colour closes the gap and changes nothing
    else — the outline and the fill are the same colour by construction.

    Only for OPAQUE surfaces.  Over a translucent one the stroke lands on top of
    its own fill, and the doubled coverage draws the wireframe back in darker
    than the hairlines it was meant to hide, so the body and the cylinders skip
    it and live with the seams (which at their alpha barely show).
    """
    # the 2-D base-class getter: `Poly3DCollection.get_facecolor` would force a
    # projection, and the collection may not be on an axes yet
    coll.set_edgecolor(mpl.collections.PolyCollection.get_facecolor(coll))
    coll.set_linewidth(lw)


def glossy_sphere(
    ax,
    center,
    radius,
    color,
    alpha=1.0,
    n_th=48,
    n_ph=25,
    zorder=4,
    ambient=0.30,
    diffuse=0.70,
    specular=0.85,
    shine=32.0,
    **kw,
):
    """
    An anomaly drawn as a lit BALL rather than a flat scatter disc.

    A `scatter` marker is drawn in points, so it keeps its size wherever it is
    put: two anomalies at opposite ends of a 1.6 LU body come out identical and
    the panel loses the depth the rest of the drawing works to establish.  A
    surface of the same radius is drawn in DATA units, so it shrinks with
    distance, is occluded correctly by whatever is in front of it, and carries a
    highlight that says which way the light — and therefore the scene — faces.
    """
    th = np.linspace(0.0, 2.0 * np.pi, n_th)
    ph = np.linspace(0.0, np.pi, n_ph)
    TH, PH = np.meshgrid(th, ph)
    nrm = np.stack(
        [np.sin(PH) * np.cos(TH), np.sin(PH) * np.sin(TH), np.cos(PH)], axis=-1
    )
    fc = phong_rgba(
        color,
        nrm,
        alpha=alpha,
        ambient=ambient,
        diffuse=diffuse,
        specular=specular,
        shine=shine,
        **kw,
    )
    surf = ax.plot_surface(
        center[0] + radius * nrm[..., 0],
        center[1] + radius * nrm[..., 1],
        center[2] + radius * nrm[..., 2],
        facecolors=fc,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
        zorder=zorder,
    )
    if alpha >= 1.0:  # see `_seal_seams`
        _seal_seams(surf)
    return surf


def shaded_body(
    ax,
    V,
    F,
    color=FIG.SKY,
    alpha=0.20,
    lw=0.0,
    zorder=1,
    ambient=0.62,
    diffuse=0.38,
    specular=0.12,
    shine=10.0,
    **kw,
):
    """
    The shape as a LIT translucent shell, added to `ax` and returned.

    The flat-facecolour version of this collection needed its triangle edges
    stroked to read as a surface at all, which at 8000 faces is a grey haze that
    competes with everything drawn inside it.  Lighting the faces instead gives
    the silhouette its curvature back, so the edges can go and the interior —
    the anomalies, which are the content — comes through a clean shell.

    Deliberately AMBIENT-heavy, unlike the anomalies: a translucent shell shows
    its own far wall, so every pixel is two faces deep and a strongly directional
    light turns the mesh into speckle.  A shallow gradient plus the silhouette is
    all the shape needs here; the volume in this panel is carried by the balls.

    `_seal_seams` is NOT used: at alpha 0.2 a stroke lands on top of its own
    fill, and 8000 doubled edges draw the wireframe back in darker than before.
    """
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fc = phong_rgba(
        color,
        nrm,
        alpha=alpha,
        ambient=ambient,
        diffuse=diffuse,
        specular=specular,
        shine=shine,
        two_sided=True,
        **kw,
    )
    pc = Poly3DCollection(
        tri, facecolors=fc, edgecolor="none", linewidths=lw, zorder=zorder
    )
    ax.add_collection3d(pc)
    return pc


def draw_cylinder(
    ax, cyl, color=ACCENT, alpha=0.20, n_th=48, lw=0.9, label=None, zorder=2
):
    """
    Draw a `Cylinder` AS a cylinder — translucent lateral surface plus the two
    end rings — instead of scattering the field points that happen to sample it.
    The sample cloud shows where the data is, but it reads as noise; the solid
    body shows what the CH patch actually covers.
    """
    th = np.linspace(0.0, 2.0 * np.pi, n_th)
    zz = np.array([0.0, cyl.height])
    TH, ZZ = np.meshgrid(th, zz)
    loc = np.stack([cyl.radius * np.cos(TH), cyl.radius * np.sin(TH), ZZ], axis=-1)
    g = loc @ cyl.rot().T + cyl.center
    # Lit like everything else in the scene (see `phong_rgba`).  A flat-colour
    # tube is a rectangle with two ellipses stuck on it; the shading down its
    # length is the only thing that says the near side is near.  Two-sided,
    # because a translucent tube shows its own far wall, and glossier than the
    # body: the patch is an instrument, and it should read as one.
    nrm = np.stack([np.cos(TH), np.sin(TH), np.zeros_like(TH)], axis=-1) @ cyl.rot().T
    ax.plot_surface(
        g[..., 0],
        g[..., 1],
        g[..., 2],
        facecolors=phong_rgba(
            color,
            nrm,
            alpha=alpha,
            ambient=0.55,
            diffuse=0.45,
            specular=0.30,
            shine=14.0,
            two_sided=True,
        ),
        rstride=1,
        cstride=1,
        linewidth=0,
        edgecolor="none",
        antialiased=False,
        shade=False,
        zorder=zorder,
    )
    for z0 in zz:  # end rings, so the footprint reads even at grazing angles
        c = np.stack(
            [cyl.radius * np.cos(th), cyl.radius * np.sin(th), np.full_like(th, z0)],
            axis=-1,
        )
        gg = c @ cyl.rot().T + cyl.center
        ax.plot(
            gg[:, 0],
            gg[:, 1],
            gg[:, 2],
            color=color,
            lw=lw,
            alpha=0.85,
            zorder=zorder + 0.5,
            label=label if z0 == 0.0 else None,
        )


# Radius of a drawn anomaly, as a fraction of the body's longest extent.  Big
# enough that the highlight and the terminator are both visible — below ~0.025
# a ball is just a dot again — and small enough that six of them do not hide the
# shape they sit in.  It is what a ball WANTS to be; `mascon_radii` may give it
# less where the surface is close.
MASCON_BALL = 0.033


def mascon_radii(V, F, P, r_want, fill=0.95):
    """
    Per-anomaly DRAWING radius, capped so that no ball breaks through the shell.

    The anomalies are point masses, so the radius drawn for one is a legibility
    choice, not a measurement — but a ball that pokes out of the surface makes a
    claim the model does not make, that some of the anomaly is OUTSIDE the body.
    The shallowest one in the pt1 interior sits 0.037 LU under the skin and was
    drawn at 0.077, half of it in vacuum.  So each ball is clipped to `fill` of
    its own burial depth: the deep ones are unaffected and keep the common size,
    and a shallow one shrinks until it just clears the surface, which reads as
    what it is — near-surface — rather than as an error.

    `fill` just short of 1 leaves the ball nested under the shell with a sliver
    of it showing through, which is the intended picture.  Falls back to the
    nearest VERTEX (an over-estimate of the clearance, by up to one edge length)
    when trimesh is missing, since then there is no exact distance to be had.
    """
    P = np.atleast_2d(np.asarray(P, float))
    if _HAVE_TRIMESH:
        d = trimesh.Trimesh(V, np.asarray(F, int), process=False).nearest.on_surface(P)[
            1
        ]
    else:
        d = np.sqrt(((P[:, None, :] - np.asarray(V, float)[None]) ** 2).sum(-1)).min(1)
    return np.minimum(np.broadcast_to(np.asarray(r_want, float), d.shape), fill * d)


# The axes box `_save3d` writes.  A constant rather than four defaults, because
# `place_labels` has to measure text against the geometry the FILE will have:
# mplot3d needs the margin reserved inside the figure (see `_save3d`), and a
# name measured before that is measured against an axes ~10% too wide.
SAVE3D_BOX = dict(left=0.02, bottom=0.04, right=0.92, top=0.97)


def place_labels(
    fig, ax, labels, anchors, radii, gap=1.4, avoid=(), margin=5.0, passes=3,
    adjust=True,
):
    """
    Move each anomaly name to the side of its ball where it collides least.

    A name set beside a ball in DATA units cannot know how wide it is: the text
    is measured in points, the scene in LU, and the two are related only once
    the axes have their final size on the page.  Guessing that ratio with a
    constant is what left "West Lobe II" running into the "Deep Interior" ball
    and "Upper Face" wedged against "East Lobe".  So the names are laid out on
    the PAGE instead: draw once, read every name's real bounding box and every
    ball's real radius in pixels, and give each name the side — right of its
    ball or left of it — on which it overlaps least, counting the balls, the
    other names and whatever `avoid` adds (the C-tags, in the six-cylinder
    network).  Several passes, since moving one name changes what its neighbours
    cost; the sweep order is fixed, so the outcome is deterministic.

    `labels` are Text3D artists already placed at `anchors`, `radii` are the
    balls' data radii, and `gap` is the ball-to-name clearance in ball radii.
    `margin` (points) is breathing room: a name that merely GRAZES a ball is
    already too crowded to read, so each name is tested with its box grown by
    that much and moves if the grown box touches anything.  Returns the chosen
    side per label (+1 right, -1 left).
    """
    if adjust:
        fig.subplots_adjust(**SAVE3D_BOX)  # the geometry `_save3d` will write
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()

    a = np.atleast_2d(np.asarray(anchors, float))
    rad = np.asarray(radii, float)

    def to_pix(q):
        xs, ys, _ = proj3d.proj_transform(q[:, 0], q[:, 1], q[:, 2], ax.get_proj())
        return ax.transData.transform(np.column_stack([xs, ys]))

    # the balls, and the label offset, as the reader sees them: pixels
    c = to_pix(a)
    span = lambda f: np.abs(
        to_pix(a + (f * rad)[:, None] * SCREEN_RIGHT)[:, 0] - c[:, 0]
    )
    rp, off = span(1.0), span(gap)
    ext = [t.get_window_extent(rend) for t in labels]
    w = np.array([b.width for b in ext])
    h = np.array([b.height for b in ext])

    fixed = [
        mpl.transforms.Bbox([[x - r, y - r], [x + r, y + r]])
        for (x, y), r in zip(c, rp)
    ] + [t.get_window_extent(rend) for t in avoid]

    m = margin * fig.dpi / 72.0

    def box(i, sd, grow=0.0):
        x0 = c[i, 0] + off[i] if sd > 0 else c[i, 0] - off[i] - w[i]
        return mpl.transforms.Bbox(
            [
                [x0 - grow, c[i, 1] - h[i] / 2 - grow],
                [x0 + w[i] + grow, c[i, 1] + h[i] / 2 + grow],
            ]
        )

    def cost(b, others):
        out = 0.0
        for o in others:
            x = mpl.transforms.Bbox.intersection(b, o)
            if x is not None:
                out += x.width * x.height
        return out

    side = np.ones(len(a))
    for _ in range(passes):
        for i in range(len(a)):
            others = fixed + [box(k, side[k]) for k in range(len(a)) if k != i]
            cl, cr = cost(box(i, -1, m), others), cost(box(i, 1, m), others)
            side[i] = -1.0 if cl < cr else 1.0

    for i, t in enumerate(labels):
        t.set_position_3d(tuple(a[i] + side[i] * gap * rad[i] * SCREEN_RIGHT))
        t.set_ha("left" if side[i] > 0 else "right")
    return side


def draw_cylinder_2d(ax, cyl, i=0, j=2, color=ACCENT, lw=1.0, ls="-", label=None):
    """
    The cylinder's OUTLINE in a 2-D projection (default the x-z plane).

    The 2-D twin of `draw_cylinder`.  A map panel wants the instrument's
    footprint, not the sample points that happen to fill it: the scatter says
    where the draws landed, which is an artefact of `n_cyl_pts` and the seed,
    while the outline says what the geometry actually is and stays legible when
    six of them are drawn at once.

    The cylinder can be tilted, so the silhouette is the convex hull of its
    projected hull points rather than a rectangle.
    """
    from scipy.spatial import ConvexHull

    pts = cylinder_hull(cyl)[:, [i, j]]
    h = ConvexHull(pts)
    loop = np.append(h.vertices, h.vertices[0])
    ax.plot(
        pts[loop, 0], pts[loop, 1], color=color, lw=lw, ls=ls, label=label, zorder=6
    )


def cylinder_hull(cyl, n_th=16):
    """Points spanning a cylinder — for including it in the axis limits."""
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    zz = np.array([0.0, cyl.height])
    TH, ZZ = np.meshgrid(th, zz)
    loc = np.stack([cyl.radius * np.cos(TH), cyl.radius * np.sin(TH), ZZ], axis=-1)
    return (loc.reshape(-1, 3) @ cyl.rot().T) + cyl.center


def geometry_scene(
    V, F, P, betas, labels, cyls, path, width=None, tags=(), ball=1.0,
    mesh_alpha=0.55, legend_extra=(), fs=FIG.FS_TEXT, ncol=2,
):
    """
    The interior model in 3-D, in the MCMC repository's scene style: orthographic
    camera, Lambert-shaded stone shape model (front faces, rasterised),
    transparent panes, small ticks, the crop fitted to the printed `width`.

    The shell is translucent so the anomalies read as lying UNDER the skin: the
    balls are drawn first and the skin over them; cylinders behind the body go
    before the skin too (it covers them), the ones in front after it.
    `labels` name the balls (placed by `place_labels`); `tags` are (xyz, text)
    pairs drawn in ACCENT (the network's C-tags), which the names avoid.
    """
    from matplotlib.lines import Line2D

    width = W_GEOM if width is None else width
    fig = plt.figure(figsize=(1.6 * width, 1.2 * width))
    ax = FIG.new_3d(fig)
    vdir = FIG.view_dir(*FIG.VIEW)
    c0 = V.mean(axis=0)
    mid = lambda c: c.center + 0.5 * c.height * (c.rot() @ np.array([0.0, 0.0, 1.0]))
    far = [np.dot(mid(c) - c0, vdir) < 0.0 for c in cyls]
    for c, f in zip(cyls, far):
        if f:
            draw_cylinder(ax, c, lw=0.8, zorder=1)
    rb = mascon_radii(V, F, P, ball * MASCON_BALL * np.ptp(V, axis=0).max())
    for q, b, r in zip(P, betas, rb):
        glossy_sphere(ax, q, r, COLOR[0] if b > 0 else COLOR[2], zorder=2)
    ax.add_collection3d(FIG.stone_mesh(V, F, alpha=mesh_alpha, zorder=3))
    for c, f in zip(cyls, far):
        if not f:
            draw_cylinder(ax, c, lw=0.8, zorder=4)
    tx = [
        ax.text(*q, lab, fontsize=fs, va="center", bbox=FIG.BOX, zorder=10)
        for q, lab in zip(P, labels)
    ]
    tg = [
        ax.text(*q, t, fontsize=FIG.FS_NOTE, color=ACCENT, ha="center", bbox=FIG.BOX,
                zorder=10)
        for q, t in tags
    ]
    set_axes_true_shape(ax, np.vstack([V] + [cylinder_hull(c) for c in cyls]))
    FIG.style_3d(ax)

    ball_mk = lambda col: Line2D([], [], ls="none", marker="o", ms=5, **FIG.marker(col))
    h = [Line2D([], [], color=ACCENT, lw=1.0), ball_mk(COLOR[0]), ball_mk(COLOR[2])]
    lab = ["CH Cylinder" + ("s" if len(cyls) > 1 else ""),
           r"Anomaly $\beta_j>0$", r"Anomaly $\beta_j<0$"]
    for hh, ll in legend_extra:
        h.append(hh)
        lab.append(ll)
    leg = fig.legend(h, lab, loc="lower center", ncol=ncol, fontsize=FIG.FS_NOTE,
                     borderaxespad=0.0, handlelength=1.6)

    def attach(bb):  # legend centred just above the drawn box (figure fraction)
        W, H = fig.get_size_inches()
        leg.set_bbox_to_anchor(((bb.x0 + 0.5 * bb.width) / W, (bb.y1 + 0.03) / H),
                               transform=fig.transFigure)

    FIG.fit_3d(fig, ax, width, attach, decorations=[leg] + tg)
    place_labels(fig, ax, tx, P, rb, avoid=tg, adjust=False)
    crop = FIG.fit_3d(fig, ax, width, attach, decorations=[leg] + tg + tx)
    _savefig(fig, path, bbox_inches=crop)
    return fig


def _sigma_shade(w):
    """
    Colour for the noise gradient under the coefficient spectra, `w` running
    from 1 at the 3-sigma edge to 0 at the axis.

    A blend between two cool grey-blues rather than a matplotlib colormap: the
    ramp has to sit UNDER coloured data without competing with it, so both ends
    are desaturated and the span is narrow.  Returned as an RGB triple, which is
    what `fill_between` wants.
    """
    lo = np.array([0.760, 0.800, 0.870])  # near the axis, the darkest
    hi = np.array([0.945, 0.957, 0.976])  # at 3 sigma, almost white
    return tuple(lo + (hi - lo) * float(np.clip(w, 0.0, 1.0)))


def sigma_bands(ax, xs, y_sig, pad=0.4):
    """
    Shade the 1σ, 2σ and 3σ noise levels under a coefficient spectrum, and set
    the x-limits to match.

    Three flat grey bands (the MCMC repository's sigma spans), darkest at 1σ,
    with a hairline at 1, 2 and 3 sigma so the levels can be READ off, each
    named once just outside the right spine.

    Carried FLAT to the frame, `pad` beyond the first and last group: stopped at
    the groups, the fill left a blank strip at either end of the axis.
    """
    xs = np.asarray(xs, float)
    y_sig = np.asarray(y_sig, float)
    xe = np.r_[xs[0] - pad, xs, xs[-1] + pad]
    ye = np.r_[y_sig[0], y_sig, y_sig[-1]]
    # Flat grey bands, the MCMC residual plots' ±1σ/±3σ spans: one shade per
    # level, darkest at 1σ, so the levels read as steps against the data colours.
    for k, g in ((3, "0.95"), (2, "0.91"), (1, "0.86")):
        ax.fill_between(xe, 0.0, k * ye, facecolor=g, edgecolor="none", zorder=1)
    for k in (3, 2, 1):
        ax.plot(xe, k * ye, color="0.7", lw=0.4, zorder=1)
        # outside the frame: inside, the label would sit on its own hairline,
        # which now runs on to the right spine
        ax.annotate(
            rf"{k}$\sigma$",
            xy=(1.0, k * y_sig[-1]),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=FIG.FS_NOTE,
            color="0.45",
            ha="left",
            va="center",
            annotation_clip=False,
        )
    ax.set_xlim(xe[0], xe[-1])


def sh_real_mask(Lmin, Lmax):
    """
    True on every packed SH coefficient that exists: the packing carries an
    S̄_n0 slot per degree (offset 1 in each degree's (C, S) pairs) that is
    identically zero.  It is still given a σ, so a power sum over a degree
    would count noise on a coefficient nobody measures.
    """
    keep = []
    for n in range(Lmin, Lmax + 1):
        blk = np.ones(2 * (n + 1), bool)
        blk[1] = False
        keep.append(blk)
    return np.concatenate(keep)


def whitened_group_rms(c, groups, T=None, sigma=None):
    """
    Per-group RMS of coefficients c WHITENED by their own group's covariance,

        RMS_g = √( c_gᵀ Σ_gg⁻¹ c_g / n_g ),

    i.e. the coefficient spectrum in units of its own noise: pure noise gives
    1 in every group, whatever the correlation inside it, so the 1σ/2σ/3σ
    bands are flat.  Σ = T Tᵀ (T: step 1's `to_coef`, or any factor of Σ);
    without T, Σ = diag σ² (the SH Stokes noise), and RMS_g = RMS(c/σ) over
    the group.

    Why whitened: the CH coefficients' noise is strongly correlated (step 1's
    condition reaches 1e10), and the anomaly's signal sits in combinations of
    an order's coefficients where that noise cancels.  Against the MARGINAL
    σ = √diag Σ every single coefficient is below its own noise (m = 0: signal
    0.27σ), so a pre-fit and a post-fit curve in raw units coincide; whitened,
    the same coefficients read 169σ → 1.1σ.  Correlation BETWEEN groups is not
    used.  The statistic is invariant to any rescaling of the coefficients
    inside a group, so α, the column normalization and (BENNU_TAG) the sheet
    plane no longer move the curves.

    c_gᵀ Σ_gg⁻¹ c_g is |x|² of the minimum-norm x with T_g x = c_g, which never
    forms Σ_gg (its condition reaches 1e18 at the top orders; T_g's is the
    square root of that).  Checked: 200 noise-only draws give 0.98–1.01 at
    every m.
    """
    c = np.asarray(c, float)
    out = []
    for g in groups:
        if T is None:
            x = c[g] / np.asarray(sigma, float)[g]
        else:
            x = np.linalg.lstsq(np.asarray(T)[g], c[g], rcond=None)[0]
        out.append(np.sqrt(np.sum(x**2) / len(g)))
    return np.array(out)


def power_spectrum_plot(
    xs, groups, measured, sigma, xlab, ylab, path, scale=1.0, meas_label="Measured",
    xticks=None, pad=0.4, xticklabels=None,
):
    """
    Power spectrum of the MEASURED coefficients beside the power of their 1σ
    uncertainty, one point per coefficient group:

        signal  P(x) = scale · Σ_{i ∈ group x} ŷ_i²
        noise   E(x) = scale · Σ_{i ∈ group x} σ_i²

    ŷ is what the tracking delivers: the whole field, homogeneous body
    included — not its discrepancy from a model, which is what fig 4 plots.
    SUMMED, not averaged, so for SH it is the degree variance (power per
    degree, Kaula's spectrum) and for CH in unit kR bins a power per unit
    wavenumber, i.e. a PSD.  E[ŷ²] = y² + σ², so where P falls onto E the
    measured coefficients are noise: that is where the data stop resolving
    the field.  `scale` turns a sum pooled over a network of patches into the
    mean single-patch spectrum (1/n_cyl in pt2).
    """
    xs = np.asarray(xs, float)
    P = scale * np.array([np.sum(measured[g] ** 2) for g in groups])
    E = scale * np.array([np.sum(sigma[g] ** 2) for g in groups])
    fig, ax = plt.subplots(figsize=FS_HALF)
    # the uncertainty as a filled floor, carried flat to the frame as in
    # `sigma_bands`; a power is a square, so ONE level — 1σ — and no 2σ/3σ
    # hairlines (they would sit at 4 E and 9 E, which reads wrongly)
    xe = np.r_[xs[0] - pad, xs, xs[-1] + pad]
    ye = np.r_[E[0], E, E[-1]]
    ax.fill_between(
        xe,
        0.0,
        ye,
        facecolor="0.88",
        edgecolor="none",
        zorder=1,
        label=r"Uncertainty: $\sum\sigma^2$ (1$\sigma$)",
    )
    ax.plot(xe, ye, color="0.6", lw=0.5, zorder=2)
    ok = P > 0  # an all-zero group (e.g. degree 1 of a centred body) has no log
    ax.plot(
        xs[ok],
        P[ok],
        "-o",
        lw=0.9,
        ms=4.0,
        zorder=5,
        label=meas_label,
        **FIG.marker(FIG.BLUE),
    )
    ax.set_xlim(xe[0], xe[-1])
    ax.set_xticks(xs if xticks is None else xticks)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_yscale("log")
    lo = min(E.min(), P[ok].min()) if ok.any() else E.min()
    ax.set_ylim(0.3 * lo, 3.0 * max(P.max(), E.max()))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, ncol=1, fontsize=FIG.FS_NOTE)
    _savefig(fig, path, fit=True, bbox_inches="tight")
    return P, E


def coefficient_panel(xs, y_pre, y_post, xlab, path, xticks=None, xticklabels=None):
    """
    The coefficient-residual figure (pt1 fig 4, pt2 fig 5): per-group RMS of the
    pre-fit discrepancy and of the post-fit residual, both WHITENED by their
    group's own covariance (`whitened_group_rms`), so the 1σ/2σ/3σ noise bands
    are flat at 1, 2, 3; white-edged markers, key above the axes.
    """
    fig, ax = plt.subplots(figsize=(W_HALF, 2.3))
    sigma_bands(ax, xs, np.ones(len(xs)))
    ax.plot(xs, y_pre, "-o", lw=0.9, ms=4.0, zorder=5,
            label="Pre-Fit", **FIG.marker(COLOR[2]))
    ax.plot(xs, y_post, "-s", lw=0.9, ms=3.6, zorder=6,
            label="Post-Fit", **FIG.marker(COLOR[0]))
    ax.set_xticks(xs if xticks is None else xticks)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels)
    ax.set_xlabel(xlab)
    # an AMPLITUDE spectrum (root of a mean square) in units of the noise:
    # 1 = the noise floor, whatever the group's correlation
    ax.set_ylabel(r"RMS Whitened Coefficient  [$\sigma$]")
    ax.set_yscale("log")
    # the bands reach down to zero, which a log axis cannot show; the top
    # always holds the 3σ band
    ax.set_ylim(0.4 * min(1.0, y_post.min(), y_pre.min()), 2.5 * max(3.0, y_pre.max()))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE)  # one row: Pre-Fit, Post-Fit
    _savefig(fig, path, fit=True, bbox_inches="tight")
    return fig


PRE_FIT_COLOR = "0.25"  # fig 4d: the pre-fit curve, apart from the models' colours


def coefficient_panel_cases(xs, y_pre, posts, xlab, path, xticks=None, xticklabels=None,
                            ncol=3):
    """
    `coefficient_panel` with one post-fit curve per observation model (pt1 fig
    4d, pt2 fig 5d): the pre-fit curve in dark grey, then `posts`, a list of
    (label, y, colour, marker), each model in its own colour.  The pre-fit
    curve is one because the pre-fit discrepancy does not depend on the model.
    """
    fig, ax = plt.subplots(figsize=(W_HALF, 2.5))
    sigma_bands(ax, xs, np.ones(len(xs)))
    ax.plot(xs, y_pre, "-o", lw=0.9, ms=4.0, zorder=5,
            label="Pre-Fit", **FIG.marker(PRE_FIT_COLOR))
    ymin = min(1.0, np.min(y_pre))
    for rank, (lab, y, col, mk) in enumerate(posts):
        y = np.asarray(y, float)
        ax.plot(xs, y, "-", marker=mk, lw=0.9, ms=3.6, zorder=6 + rank,
                label=f"Post-Fit, {lab}", **FIG.marker(col))
        ymin = min(ymin, y.min())
    ax.set_xticks(xs if xticks is None else xticks)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels)
    ax.set_xlabel(xlab)
    ax.set_ylabel(r"RMS Whitened Coefficient  [$\sigma$]")
    ax.set_yscale("log")
    ax.set_ylim(0.4 * ymin, 2.5 * max(3.0, np.max(y_pre)))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, ncol=ncol, fontsize=FIG.FS_NOTE)
    _savefig(fig, path, fit=True, bbox_inches="tight")
    return fig


def lsh_ratio_grid(L, Ln, names, keys, colmap, markers, hollow, getter, flags,
                   ylab, path, ylim, thr, ncol_legend=None):
    """
    The L_SH sweep figure (pt1 fig 5, pt2 fig 6): one cell per anomaly, every
    model in each, posterior/prior ratio R on a log axis.  `hollow` (CH-only)
    draws as a ring so a filled marker inside it reads as two coincident series;
    a cross marks the degrees where R >= `thr` (prior-dominated).
    """
    from matplotlib.lines import Line2D

    n = len(names)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(PAGE_W, 0.45 + 1.45 * nrows), sharex=True, sharey=True,
        layout="constrained",
    )
    axs = np.atleast_2d(axs)
    any_flag = False
    for j, (ax, nm) in enumerate(zip(axs.ravel(), names)):
        for rank, k in enumerate(keys):
            y = np.asarray(getter(k, j), float)
            if k == hollow:
                ax.plot(L, y, "-", color=colmap[k], marker=markers[k], ms=6.0,
                        mfc="none", mec=colmap[k], mew=0.9, lw=0.9, label=k,
                        zorder=3 + rank)
            else:
                ax.plot(L, y, "-", marker=markers[k], ms=3.6, lw=0.9, label=k,
                        zorder=3 + rank, **FIG.marker(colmap[k]))
            fl = np.asarray(flags(k, j), bool)
            any_flag |= bool(fl.any())
            ax.plot(L[fl], y[fl], ls="none", marker="x", ms=4.5, color="0.15",
                    mew=0.7, zorder=10 + rank)
        ax.axhline(1.0, color="0.35", lw=0.6, zorder=1, label=r"Prior $R = 1$")
        ax.axvline(Ln, color="0.55", lw=0.6, ls=":", zorder=1)
        ax.set_title(nm, fontsize=FIG.FS_TEXT, loc="left")
        ax.set_yscale("log")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel(r"SH Maximum Degree $L_{\mathrm{SH}}$  [-]")
    fig.supylabel(ylab, fontsize=FIG.FS_LABEL)
    axs[0, 0].set_xlim(L[0] - 0.4, L[-1] + 0.4)
    axs[0, 0].set_xticks(L[:: max(1, len(L) // 6)])
    axs[0, 0].set_ylim(*ylim)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    if any_flag:
        handles.append(Line2D([], [], ls="none", marker="x", ms=4.5, color="0.15", mew=0.7))
        labels.append(rf"Prior-Dominated ($R \geq {thr:.2f}$)")
    fig.legend(handles, labels, loc="outside upper center",
               ncol=ncol_legend or len(handles), fontsize=FIG.FS_NOTE, frameon=False)
    _savefig(fig, path, fit=True, bbox_inches="tight")
    return fig


def lognormal_overlay(ax, v, bins, color, ls="-", name="", npts=400):
    """
    Fit a LOG-normal to a positive, log-binned series and draw it in counts.

    Not a Gaussian: these errors are positive, span decades, and sit on a log
    axis.  By KS on the four series these panels show, the log-normal wins on
    three, ties on the fourth, and is never rejected (p = 0.15 to 0.90); a
    normal is rejected on the position ones (KS 0.18-0.22 vs 0.08-0.11).  On a
    log axis a log-normal is just a Gaussian in ln x, hence the clean fit.

    Returns (median, sigma_factor): the natural centre is the median exp(mu),
    the natural width the MULTIPLICATIVE exp(sigma) — [median/f, median*f] is
    the 1-sigma interval.
    """
    lv = np.log(np.asarray(v, float))
    mu, sd = float(lv.mean()), float(lv.std(ddof=1))
    dlog = math.log(bins[1] / bins[0])  # bins are uniform in ln x
    x = np.logspace(math.log10(bins[0]), math.log10(bins[-1]), npts)
    y = (
        len(lv)
        * dlog
        / (sd * math.sqrt(2.0 * math.pi))
        * np.exp(-0.5 * ((np.log(x) - mu) / sd) ** 2)
    )
    med, fac = math.exp(mu), math.exp(sd)
    lab = f"{name} Log-Normal Fit: {lognormal_text(med, fac)}".lstrip()
    ax.plot(x, y, color=color, lw=1.0, ls=ls, zorder=7, label=lab)
    return med, fac


def lognormal_text(med, fac):
    """'mu = 1.05 x 10^-4, sigma = x3.07' for a log-normal's median and factor."""
    e = int(math.floor(math.log10(abs(med))))
    return rf"$\mu={med / 10 ** e:.2f}\times 10^{{{e}}}$, $\sigma=\times{fac:.2f}$"


def cov_ellipse(ax, mean2, cov2, color, nsig=1.0, **kw):
    """1σ (or nσ) error ellipse of a 2-D covariance, for the estimate clouds."""
    vals, vecs = np.linalg.eigh(cov2)
    vals = np.maximum(vals, 0.0)
    t = np.linspace(0.0, 2.0 * np.pi, 240)
    e = vecs @ (nsig * np.sqrt(vals)[:, None] * np.array([np.cos(t), np.sin(t)]))
    ax.plot(mean2[0] + e[0], mean2[1] + e[1], color=color, **kw)


# Level of the one predicted-covariance contour every estimate-cloud panel
# draws, and the half-width of their zoom insets in sigma of the WIDEST model
# an inset shows (the parent axes keep their own 3.4-3.9 sigma framing).
COV_NSIG = 2.0
ZOOM_HALF = 4.5
# Zoom insets on the estimate-cloud panels, one switch per figure.
ZOOM_MASS_COV = False  # fig2a_massfraction_cov1/2 (no inset: not needed)
ZOOM_POS_COV = True  # fig3_position_cov: an inset wherever a cell zooms > 5x
# ...and only where the inset actually MAGNIFIES by at least this much: the
# frame already holds the widest model plus the inset's corner, so a cell whose
# models differ by > 5x can still come out at ~1x, an inset that adds nothing.
ZOOM_MIN_MAG = 2.0


def cov_ellipse_nsig(ax, mean2, cov2, color, lw=1.8, **kw):
    """
    The COV_NSIG contour of one covariance — the one contour these panels draw.

    2σ: it encloses ~86% of a 2-D Gaussian, so it outlines the BODY of the
    cloud the reader sees.  A 1σ ellipse (39%) sits well inside the scatter and
    reads as tighter than the estimator is; a 3σ one (99%) runs round the last
    few stray draws and leaves the core unmarked.  One level only: drawing two
    doubled the curves in every panel for one extra number.
    """
    cov_ellipse(ax, mean2, cov2, color, nsig=COV_NSIG, lw=lw, **kw)


def ellipse_color(case):
    """Analytic-ellipse colour of a case: its own colour, darkened, over its tints."""
    return FIG.shade(CASE_COLOR[case], 0.35)


def zoom_frame(clouds, covs, cases, zoom, s=0.38, e=0.03, clear=0.03, pad=0.05,
               equal=True, extra=(), bins=28, smooth=1.6):
    """
    View of an estimate-cloud panel: every case's drawn 3σ region and analytic
    ellipse whole, and — when `zoom` — one corner left EMPTY for the zoom inset
    (`s` of the axes, a scalar or (sx, sy), plus the edge gap `e` and a
    clearance `clear`), so the inset never covers a cloud.

    `equal`: one scale on both axes (square frame, for coordinate planes);
    otherwise each axis is scaled to its own span (two different parameters).
    The frame is widened toward the corner that needs the least widening; ties
    go to the lower right.  Returns (xlim, ylim, inset_rect), inset_rect in
    axes fraction (None without zoom).
    """
    from scipy.ndimage import binary_dilation

    Q = [np.atleast_2d(np.asarray(extra, float)).reshape(-1, 2)]
    for c in cases:
        GX, GY, H, lev = FIG.hpd_density(clouds[c], bins=bins, smooth=smooth)
        # the cells inside the 3σ level and their neighbours: the drawn contour
        # runs between the two, so this bounds it
        m = binary_dilation(H >= lev[0])
        Q.append(np.c_[GX[m], GY[m]])
        vals, vecs = np.linalg.eigh(covs[c])
        t = np.linspace(0.0, 2.0 * np.pi, 120)
        el = vecs @ (COV_NSIG * np.sqrt(np.maximum(vals, 0.0))[:, None]
                     * np.array([np.cos(t), np.sin(t)]))
        Q.append(clouds[c].mean(axis=0) + el.T)
    Q = np.vstack(Q)
    lo, hi = Q.min(axis=0), Q.max(axis=0)
    c0 = 0.5 * (lo + hi)
    span = np.full(2, np.max(hi - lo)) if equal else np.maximum(hi - lo, 1e-300)
    U = (Q - c0) / span  # every point within +-0.5 of the origin
    half = 0.5 * (1.0 + pad)
    sx_, sy_ = (s, s) if np.isscalar(s) else s

    def lims(u0, L, a):
        return (c0[a] + span[a] * u0, c0[a] + span[a] * (u0 + L))

    if not zoom:
        return lims(-half, 2 * half, 0), lims(-half, 2 * half, 1), None
    fx, fy = sx_ + e + clear, sy_ + e + clear
    best = None
    for kx, ky in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
        for d in np.linspace(0.0, 6.0 * half, 241):
            L = 2.0 * half + d
            x0 = -half - (d if kx < 0 else 0.0)
            y0 = -half - (d if ky < 0 else 0.0)
            ix = (x0 + (1.0 - fx) * L, x0 + L) if kx > 0 else (x0, x0 + fx * L)
            iy = (y0 + (1.0 - fy) * L, y0 + L) if ky > 0 else (y0, y0 + fy * L)
            hit = np.any(
                (U[:, 0] > ix[0]) & (U[:, 0] < ix[1]) & (U[:, 1] > iy[0]) & (U[:, 1] < iy[1])
            )
            if not hit:
                break
        if best is None or d < best[0] - 1e-12:
            rect = [1.0 - sx_ - e if kx > 0 else e, 1.0 - sy_ - e if ky > 0 else e, sx_, sy_]
            best = (d, lims(x0, L, 0), lims(y0, L, 1), rect)
    return best[1], best[2], best[3]


def zoom_label(ax_in, mx, my=None):
    """Magnification (true scale ratio) of a zoom inset, inside its top-left corner;
    one number when isotropic, else horizontal and vertical."""
    if my is None or abs(mx / my - 1.0) < 0.1:
        txt = f"{mx:.0f}" + r"$\times$"
    else:
        txt = (r"$\leftrightarrow$" + f"{mx:.0f}" + r"$\times$  "
               + r"$\updownarrow$" + f"{my:.0f}" + r"$\times$")
    ax_in.text(0.05, 0.95, txt, transform=ax_in.transAxes, ha="left", va="top",
               fontsize=FIG.FS_SMALL, color=FIG.DARK, zorder=12)

def cloud_cases(ax, clouds, covs, order, lw=0.9, bins=30, zorder=2, smooth=1.6):
    """
    Monte-Carlo clouds in the MCMC corner style — each case's 1σ/2σ/3σ
    highest-density regions in tints of its colour, widest case first so the
    tight ones lie on top — and each case's analytic COV_NSIG ellipse over them,
    in the case's darker shade and dash pattern.
    `clouds[c]` is (N, 2), `covs[c]` the matching 2x2 covariance.
    """
    for i, c in enumerate(order):
        FIG.hpd_regions(
            ax, clouds[c], CASE_COLOR[c], zorder=zorder + 0.1 * i, lw=0.3, bins=bins,
            smooth=smooth,
        )
    for c in order:
        cov_ellipse_nsig(
            ax, clouds[c].mean(axis=0), covs[c], ellipse_color(c), lw=lw,
            ls=LS_OF_CASE[c], zorder=zorder + 4,
        )


class _Overlay(tuple):
    """Legend handle whose parts are drawn on top of one another, each over the
    whole handle length (`CLOUD_LEGEND` maps it to HandlerTuple(ndivide=1))."""


def cloud_handles(cases):
    """Key of `cloud_cases`: one entry per case (tints + ellipse), the truth, a title.

    The ellipse line runs over the three tints, the whole handle long, as the
    ellipse lies over its cloud.  Side by side with the tints it would get a
    quarter of the handle, shorter than one period of the CH dash-dot, and
    print as a solid line, like SH's."""
    from matplotlib.lines import Line2D

    h = [
        _Overlay((FIG.hpd_handle(CASE_COLOR[c]),
                  Line2D([], [], color=ellipse_color(c), lw=0.9, ls=LS_OF_CASE[c])))
        for c in cases
    ]
    h.append(Line2D([], [], ls="none", marker="*", ms=7, mfc="w", mec="k", mew=0.6))
    title = (
        rf"Monte Carlo 1$\sigma$, 2$\sigma$, 3$\sigma$ Regions and Analytic "
        rf"{COV_NSIG:.0f}$\sigma$ Ellipse"
    )
    return h, list(cases) + ["Truth"], title


CLOUD_LEGEND = dict(
    fontsize=FIG.FS_NOTE, title_fontsize=FIG.FS_NOTE, handlelength=3.6,
    handler_map={
        tuple: mpl.legend_handler.HandlerTuple(ndivide=None, pad=0.0),  # the tints
        _Overlay: mpl.legend_handler.HandlerTuple(ndivide=1, pad=0.0),  # line over them
    },
)


def draw_silhouette(ax, V, F, i, j, color="0.88", edge="0.6", zorder=0):
    """Filled cross-section silhouette of the shape projected onto axes (i, j)."""
    from matplotlib.collections import PolyCollection

    tris2d = V[F][:, :, [i, j]]
    ax.add_collection(
        PolyCollection(
            tris2d, facecolors=color, edgecolors="none", alpha=0.9, zorder=zorder
        )
    )
    # outer envelope (upper/lower j vs i) for a crisp outline
    xi = V[:, i]
    order = np.argsort(xi)
    ax.plot(V[order, i], V[order, j], ",", color=edge, alpha=0.0)  # keep autoscale sane


# Every panel below is written to its OWN file: the paper places the figures
# individually, so nothing is composed into a multi-panel sheet here.  Each is
# drawn at the width the dissertation prints it (new-aiaa \textwidth times the
# \includegraphics fraction), so its 6-8 pt text prints at 6-8 pt.
PAGE_W = FIG.AIAA_TW  # [in]
W_HALF = 0.49 * PAGE_W  # two panels side by side
W_GEOM = 0.62 * PAGE_W  # 3-D geometry scenes, detection limit
W_MAP = 0.70 * PAGE_W  # Bouguer maps
FS_HALF = (W_HALF, 2.3)  # default standalone panel of these figures
FS_WIDE = (0.66 * PAGE_W, 2.3)  # equal-aspect panel with a wide footprint (silhouette)
# The journal-size canvases other scripts still import (od_srif uses
# G.FS / G.FS_SQ for its own figures); this file's panels use FS_HALF.
FS = (FIG.COL_W, 2.63)
FS_SQ = (FIG.COL_W, 3.29)


# 3-D axis labels sit BEYOND their tick labels, and mplot3d's default labelpad
# of 4 pt is marginal: the label lands on top of the numbers.
LPAD3D = 6.0


def _save3d(fig, outdir, name, **box):
    """
    Save a 3-D panel WITHOUT the tight crop.

    mplot3d places the axis labels outside the axes' reported bounding box, so
    `bbox_inches="tight"` computes a crop that does not contain them and slices
    the z label off the right edge.  pad_inches only buys margin until the label
    grows again, and the fix would have to be re-tuned on every font change.
    Reserving the margin inside the figure and saving the whole canvas is exact
    and costs no extra white border.  (A 3-D panel carrying a colour bar does not
    need this: the bar sits outboard of the z label and pulls the tight bbox out
    past it on its own.)
    """
    fig.subplots_adjust(**{**SAVE3D_BOX, **box})
    with mpl.rc_context({"savefig.bbox": None}):
        _savefig(fig, os.path.join(outdir, name))


def _save(fig, outdir, name, pad=None):
    """Tight-layout and tight-crop one standalone panel to `outdir/name`.

    No dpi here: `savefig.dpi` (300) is set in the rcParams block above, and only
    rasterized content is affected by it.  `pad` sets `pad_inches` — 3-D panels
    need PAD3D, see above.
    """
    fig.tight_layout()
    kw = {"pad_inches": pad} if pad is not None else {}
    _savefig(fig, os.path.join(outdir, name), fit=True, bbox_inches="tight", **kw)


def _savefig(fig, path, fit=False, **kw):
    """`fig.savefig(path, **kw)` rendered in memory and written in one call.

    Streaming savefig straight into this OneDrive (CloudStorage) folder can die
    with TimeoutError [Errno 60] on the file's close() while the file provider
    is busy — fig1_geometry.pdf, a large compressed path stream, is the usual
    victim — leaving a corrupt PDF and killing the run before the tables print.
    Same remedy as `bennu_tag._write_bytes`: render to
    bytes first, so the only filesystem call is a single write.
    """
    if fit and kw.get("bbox_inches") == "tight":
        # this file's figures: the crop is exactly the canvas width, the width
        # the dissertation prints them at (opt-in: other scripts use _savefig)
        FIG.fit_width(fig, pad=kw.get("pad_inches"))
    buf = io.BytesIO()
    fmt = os.path.splitext(path)[1][1:] or "pdf"
    fig.savefig(buf, format=fmt, **kw)
    _write_bytes(path, buf.getvalue())


def _write_bytes(path, data, retries=3):
    """Write `data` to `path.part` and rename; retry a busy provider, and on
    a final failure only warn so the remaining figures and tables still come."""
    tmp = path + ".part"
    for attempt in range(retries):
        try:
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return
        except OSError as err:
            if attempt == retries - 1:
                warnings.warn(f"could not save {path}: {err}")
                return
            time.sleep(2.0 * (attempt + 1))


def hist_legend(ax):
    """
    Legend ABOVE a log-normal histogram panel, never inside it.

    These panels carry two histograms PLUS their two fitted curves, and the fit
    labels quote mu and sigma, so the box is both tall and wide — placed in any
    corner it sits on the bars, because the two histograms are separated along x
    and between them they occupy most of the width.  Two columns, filled
    column-wise, so each histogram lands directly above its own fit.
    """
    ax.legend(
        ncol=2,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),  # centred, sized by its content (expand overlaps at print size)
        borderaxespad=0.0,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.9,
    )


def bouguer_map(
    beta,
    positions,
    bulk,
    V,
    outdir,
    fname,
    names=None,
    marks=None,
    R_map=None,
    n_lon=181,
    n_lat=91,
    at="sphere",
    F=None,
    clearance=0.02,
    percent=True,
):
    """
    BOUGUER MAP: the heterogeneous truth MINUS the constant-density shape model,
    on a sphere, in latitude and longitude.

    What is differenced.  The truth is beta~ U_CD + sum_j beta_j U_pt and the
    reference is the SAME shape at constant density carrying the SAME total mass,
    so the difference is exactly the contrast the estimator fits,

        Delta(r) = sum_j beta_j [ pt_j(r) - U_CD(r) ]  =  A_field_contrast @ beta

    — one call, no separate forward model.  Because both terms carry unit total
    mass, the monopole cancels identically and what remains is the shape of the
    heterogeneity, not the body's mass.

    Plotted quantity is the RADIAL gravity disturbance, Delta g_r = -Delta a . rhat,
    the sign flipped so that a mass EXCESS reads positive, as a gravity anomaly
    conventionally does (this file stores accelerations as a = +grad U, so
    a . rhat is negative outside a positive mass).

    `percent` (default) plots it RELATIVE to the constant-density polyhedron's
    own radial gravity at the same point, 100 Δg_r / g_r,CD [%], so the map
    reads as "how far the truth departs from the homogeneous body, here" and
    the sphere and surface maps share a currency despite g falling off with
    altitude.  The reference carries the same total mass as the truth, so it
    is `bulk.field` itself, unscaled.  percent=False keeps Δg_r in LU^-2.

    WHERE it is evaluated, `at`:

      "sphere"   (default) just outside the Brillouin sphere, the smallest
                 radius on which an exterior spherical-harmonic series is
                 guaranteed to converge — the natural surface for comparing a
                 GLOBAL field, and the one the SH experiments live on.
      "surface"  a constant `clearance` above the local terrain, found by
                 ray-casting the shape along each map direction.  The analogue
                 of a terrestrial Bouguer map, and the honest choice when the
                 question is WHICH heterogeneity sits WHERE.

    The distinction matters for an elongated body.  Measured on Eros: the
    Brillouin sphere grazes the long-axis tips (0.018 LU of clearance) but
    stands 0.73 LU off the waist — 85% of the Brillouin radius, with a median
    altitude of 0.58 LU.  A localized anomaly's signature falls off with
    distance, so the sphere systematically SUPPRESSES anomalies under the waist
    relative to those under the tips: part of "the lobes dominate" in the
    default map is that geometry, not their masses.  "surface" removes it by
    putting every point the same height above the terrain.

    Either way the map is EXACT, not truncated: it is what a perfect instrument
    would see, and the point of the experiments is how little of it survives
    degree <= L_SH.
    """
    V = np.asarray(V, float)
    lon = np.linspace(-180.0, 180.0, n_lon)
    lat = np.linspace(-90.0, 90.0, n_lat)
    LON, LAT = np.meshgrid(lon, lat)
    cl, sl = np.cos(np.radians(LAT)), np.sin(np.radians(LAT))
    ux = (cl * np.cos(np.radians(LON))).ravel()
    uy = (cl * np.sin(np.radians(LON))).ravel()
    uz = sl.ravel()
    u = np.column_stack([ux, uy, uz])
    if at == "sphere":
        r_eval = np.full(
            len(u),
            float(np.linalg.norm(V, axis=1).max()) * 1.02 if R_map is None else R_map,
        )
    elif at == "surface":
        if F is None or not _HAVE_TRIMESH:
            raise ValueError('at="surface" needs the faces F and trimesh')
        # ray-cast the shape from the origin along every map direction; the
        # clearance keeps the points strictly OUTSIDE, since a point sitting
        # exactly on a face is a boundary case for the polyhedral kernel
        tm_ = trimesh.Trimesh(V, np.asarray(F, int), process=False)
        loc, i_ray, _ = tm_.ray.intersects_location(
            ray_origins=np.zeros_like(u), ray_directions=u, multiple_hits=False
        )
        r_surf = np.full(len(u), np.nan)
        r_surf[i_ray] = np.linalg.norm(loc, axis=1)
        # a ray can miss on a numerically awkward edge; fall back to the median
        r_surf[~np.isfinite(r_surf)] = np.nanmedian(r_surf)
        r_eval = r_surf + clearance
    else:
        raise ValueError('at must be "sphere" or "surface"')
    obs = r_eval[:, None] * u

    d = A_field_contrast(np.asarray(positions, float), bulk, obs) @ np.asarray(
        beta, float
    )
    n = len(obs)
    dgr = -(d[n : 2 * n] * ux + d[2 * n : 3 * n] * uy + d[3 * n :] * uz)
    if percent:
        a_cd = bulk.field(obs)
        g_cd = -(a_cd[n : 2 * n] * ux + a_cd[2 * n : 3 * n] * uy + a_cd[3 * n :] * uz)
        dgr = 100.0 * dgr / g_cd
    dgr = dgr.reshape(LAT.shape)

    fig, ax = plt.subplots(figsize=(W_MAP, 2.75))
    v = float(np.percentile(np.abs(dgr), 99)) or 1.0
    # gouraud, not flat: the disturbance is a smooth potential field and the
    # cell edges of a flat mesh read as structure that is not there
    c = ax.pcolormesh(
        lon,
        lat,
        dgr,
        cmap="RdBu_r",
        vmin=-v,
        vmax=v,
        shading="gouraud",
        rasterized=True,
    )
    # contours over the colour: a filled map alone is hard to read a VALUE off,
    # and the zero line is where the truth crosses the constant-density model
    lv = np.linspace(-v, v, 11)
    ax.contour(
        lon,
        lat,
        dgr,
        levels=lv[lv != 0],
        colors="k",
        linewidths=0.3,
        alpha=0.35,
        zorder=2,
    )
    ax.contour(
        lon, lat, dgr, levels=[0.0], colors="k", linewidths=0.7, alpha=0.8, zorder=3
    )
    # let the locator pick round ticks: the contour levels are a linspace and
    # reusing them put values like 0.2631 on the bar
    cb = fig.colorbar(c, ax=ax, pad=0.02, fraction=0.025)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL)
    cb.set_label(
        r"$\Delta g_r / g_{r,\mathrm{CD}}$  " + (r"[$\%$]" if USE_TEX else "[%]")
        if percent
        else r"$\Delta g_r$ [LU$^{-2}$]"
    )

    # ONE MARKER SHAPE PER ANOMALY, named in the legend rather than written on
    # the map: six labels on a 360x180 field collide with each other and with
    # the poles, and boxing them to stay legible hides the field underneath.
    # Shape says WHICH anomaly, fill says its SIGN, so the two read independently
    # and the sign survives in greyscale through the (+)/(-) in the label.
    MK = ["o", "s", "^", "D", "P", "X", "<", ">"]
    Pa = np.asarray(positions, float)
    a_lon = np.degrees(np.arctan2(Pa[:, 1], Pa[:, 0]))
    a_lat = np.degrees(np.arcsin(Pa[:, 2] / np.linalg.norm(Pa, axis=1)))
    for j, (lo_, la_) in enumerate(zip(a_lon, a_lat)):
        lab = (
            None if names is None else (f"{names[j]}  ({'+' if beta[j] > 0 else '−'})")
        )
        ax.plot(
            lo_,
            la_,
            MK[j % len(MK)],
            ms=5,
            ls="none",
            zorder=6,
            label=lab,
            clip_on=False,
            **FIG.marker(COLOR[0] if beta[j] > 0 else COLOR[2], mew=0.5),
        )
    # cylinders as a wide hollow RING, so where one sits over an anomaly it
    # encircles that anomaly's marker instead of hiding it.  The ring is the
    # ACCENT (wine) over a WHITE HALO: wine alone vanished on the dark-red end
    # of RdBu_r, exactly where a cylinder over a positive anomaly sits.
    # clip_on=False on the markers and rings: a site on the +-z axis maps to
    # latitude +-90, the map's top or bottom EDGE, which clipped it in half.
    import matplotlib.patheffects as _pe

    halo = [_pe.Stroke(linewidth=3.2, foreground="w"), _pe.Normal()]
    for m in marks or []:
        m = np.asarray(m, float)
        ax.plot(
            np.degrees(np.arctan2(m[1], m[0])),
            np.degrees(np.arcsin(m[2] / np.linalg.norm(m))),
            marker="o",
            mfc="none",
            mec=ACCENT,
            mew=1.3,
            ms=9.5,
            ls="none",
            zorder=5,
            clip_on=False,
            path_effects=halo,
        )
    if marks:
        ax.plot(
            [],
            [],
            marker="o",
            mfc="none",
            mec=ACCENT,
            mew=1.3,
            ms=6.5,
            ls="none",
            label="CH Cylinder",
            path_effects=halo,
        )
    # plate carree: one degree of longitude the same length as one of latitude,
    # so the anomaly footprints keep their true relative shape
    ax.set_aspect("equal")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.set_xlabel(r"Longitude  [$^\circ$]")
    ax.set_ylabel(r"Latitude  [$^\circ$]")
    ax.grid(True, color="0.25", lw=0.3, alpha=0.35)  # graticule over the map
    ax.set_axisbelow(False)
    n_e = len(Pa) + (1 if marks else 0)
    # raised off the frame so a ring drawn ON the top edge stays clear of it
    FIG.legend_above(ax, ncol=min(4, n_e), y=1.04, fontsize=FIG.FS_NOTE,
                     handletextpad=0.3, columnspacing=1.0)
    _save(fig, outdir, fname)
    return fig


def centred_rows_legend(ax, ncol, fontsize=FIG.FS_TEXT, y0=1.02, dy=0.075, **kw):
    """
    A legend above `ax` whose every ROW is centred.

    `ax.legend(ncol=n)` fills column-wise and leaves the remainder of the last
    row hanging off one side — seven entries in three columns came out 3/3/1,
    left-aligned, which reads as a mistake.  One legend PER ROW, each centred on
    the axes, makes any entry count look deliberate.  `ax.legend` replaces the
    previous legend, so earlier rows are re-attached with `add_artist`.
    """
    handles, labels = ax.get_legend_handles_labels()
    rows = [
        list(range(i, min(i + ncol, len(handles))))
        for i in range(0, len(handles), ncol)
    ]
    for r, idx in enumerate(rows[::-1]):  # bottom row first, so the top ends last
        lg = ax.legend(
            [handles[i] for i in idx],
            [labels[i] for i in idx],
            loc="lower center",
            ncol=len(idx),
            frameon=False,
            fontsize=fontsize,
            bbox_to_anchor=(0.5, y0 + dy * r),
            **kw,
        )
        if r < len(rows) - 1:
            ax.add_artist(lg)


def case_hist(ax, series, xlabel, n_label):
    """
    The house error histogram, once, for however many cases there are.

    fig 2a(a) and fig 3(a) drew the same panel with two hard-coded series each;
    with three they would have drawn it with six, so it is written once here.
    Same bins (26, log-spaced over the pooled range), same alpha, same black
    log-normal overlays distinguished by LINE STYLE rather than colour — the
    colours are already spoken for by the histograms underneath.
    """
    allv = np.concatenate([series[k] for k in CASES])
    bins = np.logspace(np.log10(allv.min() * 0.8), np.log10(allv.max() * 1.2), 26)
    # MCMC histograms: a translucent fill outlined in the case colour, and the
    # fitted log-normal over it in a darker shade of the same colour, so one
    # legend entry (fill + curve) names both and carries the fit's numbers
    handles, labels = [], []
    for i, k in enumerate(CASES):
        h = FIG.hist_step(ax, series[k], bins, CASE_COLOR[k], zorder=2 + i)
        med, fac = lognormal_overlay(
            ax, series[k], bins, FIG.shade(CASE_COLOR[k], 0.35), ls=CASE_LS[k]
        )
        ln = ax.get_lines()[-1]
        ln.set_label("_nolegend_")
        handles.append((h, ln))
        labels.append(f"{k}: {lognormal_text(med, fac)}")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"Truth Interiors  (of {n_label})  [-]")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(
        ax, handles, labels, ncol=1, fontsize=FIG.FS_NOTE, handlelength=2.4,
        title="Histogram and Log-Normal Fit", title_fontsize=FIG.FS_NOTE,
    )


def reach_panels(
    maps,
    x,
    z,
    V,
    P,
    star,
    cyls,
    titles,
    levels,
    ceiling,
    cbar_label,
    path,
    cyl_lw=1.0,
):
    """
    One reach figure — SH only | CH only | SH + CH — for one family of maps,
    MASS or POSITION, shared by pt1 and pt2 so every reach figure reads alike.

    THREE PANELS in one file, the one place these modules depart from
    one-panel-per-file: the entire content is the COMPARISON between the
    fields, and splitting them would ask the reader to hold one in their head
    while looking at the next.  Drawn like `bouguer_map` — gouraud shading
    because sigma is a smooth function of position and flat cell edges read as
    structure that is not there, and contours over the colour because a filled
    map alone is hard to read a value off.  The contours sit at `levels`, the
    matching reach table's thresholds, so the figure and the table agree, and
    the colour stops at `ceiling`, the prior: a cell there is one the data do
    not inform at all.

    `maps` is {case: 2-D sigma}; `star` indexes the anomaly drawn as a star;
    `cyls` are outlined on the panels that use them; `titles` names each case.
    """
    fin = np.concatenate([maps[k][np.isfinite(maps[k])] for k in CASES])
    vmin, vmax = float(np.percentile(fin, 1)), float(min(fin.max(), ceiling))
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 1.62), sharex=True, sharey=True)
    for axm, key in zip(axes, CASES):
        cmesh = axm.pcolormesh(
            x,
            z,
            maps[key],
            norm=mpl.colors.LogNorm(vmin=vmin, vmax=vmax),
            cmap="viridis_r",
            shading="gouraud",
            rasterized=True,
            zorder=2,
        )
        axm.contour(
            x,
            z,
            maps[key],
            levels=list(levels),
            colors="k",
            linewidths=0.3,
            alpha=0.35,
            zorder=3,
        )
        # The cylinders are drawn ONLY on the panels that use them.  Outlining
        # them over SH-only would say the global solution knows where the
        # spacecraft flew, and the whole point of that panel is that it does
        # not: its map is the same wherever the patches are put.
        if key != SH_ONLY:
            for c in cyls:
                draw_cylinder_2d(axm, c, lw=cyl_lw)
        for j, p_a in enumerate(P):
            axm.plot(
                p_a[0],
                p_a[2],
                "*" if j == star else "o",
                color="w",
                mec="k",
                mew=0.45,
                ms=9 if j == star else 5.5,
                zorder=5,
            )
        axm.set_title(titles[key], fontsize=FIG.FS_TEXT)
        axm.set_xlabel("$x$ [LU]")
        # Limits from the BODY, not from the data: the cylinder outlines reach
        # far outside it (in pt2 they point six ways and would widen x by 40%),
        # and autoscaling to them shrinks the map — which is the content — to a
        # band across the middle.  Padded enough to show each patch's footprint
        # sitting off the surface, then clipped.
        _pad = 0.08 * max(np.ptp(V[:, 0]), np.ptp(V[:, 2]))
        axm.set_xlim(V[:, 0].min() - _pad, V[:, 0].max() + _pad)
        axm.set_ylim(V[:, 2].min() - _pad, V[:, 2].max() + _pad)
        axm.set_aspect("equal")
    axes[0].set_ylabel("$z$ [LU]")
    # shrink: the panels are equal-aspect and do not fill the canvas height, so
    # an unshrunk bar stands taller than the maps it describes
    cbm = fig.colorbar(cmesh, ax=axes, pad=0.015, fraction=0.02, shrink=0.9)
    cbm.set_label(cbar_label, fontsize=FIG.FS_TEXT)
    cbm.ax.tick_params(labelsize=FIG.FS_SMALL)
    _savefig(fig, path, fit=True, bbox_inches="tight")


def massfraction_cov_figs(tmc, names, outdir, zoom=None):
    """
    FIG 2a(c): ONE interior, the estimate clouds against the PREDICTED
    covariance, for both of the other anomalies in turn, ONE FIGURE EACH
    (fig2a_massfraction_cov1/2).

    `zoom`: the SH+CH / CH-only inset at their own scale; None reads
    ZOOM_MASS_COV.  Off, the frame holds every cloud whole and nothing else
    (the current clouds are all within a factor of a few of each other, so
    the inset came out at < 1x magnification).
    """
    from matplotlib.patches import Rectangle

    zoom = ZOOM_MASS_COV if zoom is None else zoom
    jt = tmc["m_tgt"]
    others = [k for k in range(len(names)) if k != jt]
    for row, ko in enumerate(others):
        fig, axc = plt.subplots(figsize=(W_HALF, 2.6))
        ix = np.ix_([jt, ko], [jt, ko])
        clouds = {c: tmc["m_cloud"][c][:, [jt, ko]] for c in CASES}
        covs = {c: tmc["m_cov"][c][ix] for c in CASES}
        mus = {c: clouds[c].mean(axis=0) for c in CASES}
        tru = tmc["m_rep_beta"][[jt, ko]]
        # widest first, so the tighter clouds lie on top: SH, then CH-only (a
        # sliver along the target but the WIDEST model along the lobe — the
        # patch barely sees the lobes — which only the parent can show), SH+CH
        order = sorted(CASES, key=lambda c: -np.sqrt(abs(np.linalg.det(covs[c]))))
        cloud_cases(axc, clouds, covs, order)
        axc.plot(*tru, "*", ms=8, mfc="w", mec="k", mew=0.6, zorder=9)
        # per-axis limits, not equal aspect: the two axes carry different
        # components.  Every cloud whole, and — with the zoom — the lower-right
        # (or the least crowded) corner left empty for the inset.
        INSET = (0.33, 0.40)
        (x0_, x1_), (y0_, y1_), rect = zoom_frame(
            clouds, covs, order, zoom=zoom, s=INSET, equal=False, extra=[tru], bins=30
        )
        rx, ry = 0.5 * (x1_ - x0_), 0.5 * (y1_ - y0_)
        axc.set_xlim(x0_, x1_)
        axc.set_ylim(y0_, y1_)
        axc.set_xlabel(rf"$\beta$  {names[jt].split()[0]}  [-]")
        axc.set_ylabel(rf"$\beta$  {names[ko].split()[0]}  [-]")
        axc.ticklabel_format(style="sci", scilimits=(-2, 2), useMathText=True)
        axc.yaxis.get_offset_text().set_fontsize(FIG.FS_SMALL)
        axc.xaxis.get_offset_text().set_fontsize(FIG.FS_SMALL)
        axc.grid(True)

        if zoom:
            # SH+CH is ~20x tighter along the target, so at the SH scale it is a
            # line: an inset at its OWN scale, one magnification per axis (the gain
            # is anisotropic), sized to the wider of CH-only and SH+CH at ZOOM_HALF
            # sigma and never wider than the parent.
            near = [c for c in order if c in (CH_ONLY, SH_CH)]
            rbx, rby = (
                min(
                    ZOOM_HALF * max(
                        np.sqrt(covs[SH_CH][a_, a_]), np.sqrt(covs[CH_ONLY][a_, a_]),
                        abs(mus[SH_CH][a_] - tru[a_]),
                    ),
                    0.92 * r_par,
                )
                for a_, r_par in ((0, rx), (1, ry))
            )
            cz = mus[SH_CH]
            axin = axc.inset_axes(rect, facecolor="white")
            axin.set_zorder(10)
            cloud_cases(axin, clouds, covs, near, lw=0.8, bins=28)
            axin.plot(*tru, "*", ms=6, mfc="w", mec="k", mew=0.5, zorder=9)
            axin.set_xlim(cz[0] - rbx, cz[0] + rbx)
            axin.set_ylim(cz[1] - rby, cz[1] + rby)
            # magnification per axis (the gain is anisotropic) inside the inset,
            # in place of ticks, whose labels would spill onto the parent's clouds
            axin.set_xticks([])
            axin.set_yticks([])
            zoom_label(axin, INSET[0] * rx / rbx, INSET[1] * ry / rby)
            for sp_ in axin.spines.values():
                sp_.set_edgecolor("0.45")
                sp_.set_linewidth(0.5)
                sp_.set_visible(True)
            axc.add_patch(
                Rectangle(
                    (cz[0] - rbx, cz[1] - rby), 2 * rbx, 2 * rby,
                    fill=False, ec="0.45", ls="--", lw=0.5, zorder=9,
                )
            )
        h, lab_, title = cloud_handles(CASES)
        # above the axes, clear of the y offset text on the top spine
        FIG.legend_above(axc, h, lab_, ncol=len(lab_), y=1.07, title=title, **CLOUD_LEGEND)
        _save(fig, outdir, f"{PREFIX}fig2a_massfraction_cov{row + 1}.pdf")


def make_plots(res, outdir=FIG_DIR):
    os.makedirs(outdir, exist_ok=True)

    V, F, P = res["V"], res["F"], res["P"]
    cyl, names = res["cyl"], res["names"]
    tgt = res["target"]

    # ---- FIG 1: the interior model in 3-D -----------------------------------
    det = res["det"]
    ft = res["beta_true"]
    # The target is also the shallowest anomaly, so `mascon_radii` shrinks its
    # ball and nothing in the scene singles it out: the key names it.
    from matplotlib.lines import Line2D

    tgt_mk = Line2D([], [], ls="none", marker="o", ms=5,
                    **FIG.marker(COLOR[0] if ft[tgt] > 0 else COLOR[2]))
    geometry_scene(
        V, F, P, ft, [nm.split()[0] for nm in names], [cyl],
        os.path.join(outdir, PREFIX + "fig1_geometry.pdf"),
        legend_extra=[(tgt_mk, f"{names[tgt].split()[0]} (CH Target)")],
    )

    # ---- FIG 1b: Bouguer map of the truth interior -------------------------
    # BOTH evaluation surfaces: they answer different questions and, for a body
    # this elongated, they disagree about which anomaly dominates — see the
    # `at` note in `bouguer_map`.
    for _at, _stem in (
        ("sphere", "fig1b_bouguer_sphere"),
        ("surface", "fig1c_bouguer_surface"),
    ):
        bouguer_map(
            ft,
            P,
            res["bulk"],
            V,
            outdir,
            PREFIX + _stem + ".pdf",
            names=[n.split()[0] for n in names],
            marks=[cyl.center],
            at=_at,
            F=F,
        )

    # ---- FIG 2a: EXPERIMENT 1 — mass recovery over TRUTH MASS FRACTIONS ----
    # Same three questions fig 3 asks of position, one file each: (a) how the
    # per-truth error is distributed, (b) which interiors were drawn, (c) for
    # one of them, does the analytic covariance actually describe the
    # estimator's scatter — (c) splitting again, one file per companion anomaly.
    tmc = res["truth_mc"]
    m_err = tmc["m_err"]
    bts, jt = tmc["betas"], tmc["m_tgt"]

    # (a) distribution of the per-truth mass-fraction error on the CH target
    fig, ax = plt.subplots(figsize=FS_HALF)
    case_hist(
        ax,
        m_err,
        r"Mass-Fraction Error $|\Delta\beta_0|$, One Fit per Truth Interior  [-]",
        len(m_err[SH_ONLY]),
    )
    _save(fig, outdir, PREFIX + "fig2a_massfraction_hist.pdf")

    # (b) which interiors were drawn: |beta| uniform, sign random, per component
    fig, ax = plt.subplots(figsize=(W_HALF, 2.45))
    rj = np.random.default_rng(5)
    for k in range(bts.shape[1]):
        xk = k + rj.uniform(-0.16, 0.16, len(bts))
        ax.scatter(
            xk,
            bts[:, k],
            s=7,
            color=COLOR[3],
            edgecolor="w",
            lw=0.25,
            zorder=3,
            label="Truth Draws" if k == 0 else None,
        )
    ax.plot(range(len(ft)), ft, "*", ms=9, mfc="k", mec="w", mew=0.5, ls="none",
            zorder=6, label="Nominal Truth")
    ax.plot(
        range(len(ft)),
        tmc["m_rep_beta"],
        "P",
        ms=6.5,
        ls="none",
        zorder=5,
        label="Interior Used for the Ellipses",
        **FIG.marker(ACCENT, mew=0.5),
    )
    ax.axhline(0.0, color="0.3", lw=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.split()[0] for n in names])
    ax.set_xlim(-0.55, len(names) - 0.45)
    ax.set_ylabel(r"Truth Mass Fraction  $\beta_j$  [-]")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(FIG.FS_SMALL)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    # above the axes: the draws fill the panel top to bottom, so any in-axes
    # legend lands on data
    FIG.legend_above(ax, ncol=3, y=1.06, fontsize=FIG.FS_NOTE, handlelength=1.2,
                     columnspacing=0.9)
    _save(fig, outdir, PREFIX + "fig2a_massfraction_truths.pdf")

    # (c) ONE interior: the estimate clouds against the PREDICTED covariance,
    # for both of the other anomalies in turn, ONE FIGURE EACH
    # (`massfraction_cov_figs`; zoom inset per ZOOM_MASS_COV).
    massfraction_cov_figs(tmc, names, outdir)

    # ---- FIG 2b: estimator performance vs anomaly size ---------------------
    # MAIN AXES — performance: the MC RMS error as a PERCENT OF THE ANOMALY
    # being estimated.  The RMS error itself is flat at sigma (linear estimator,
    # truth-independent weights), so the relative error is sigma/beta_0, a
    # slope -1 line.  Read horizontally at any accuracy level it gives the
    # smallest anomaly each model can pin down that well, and the SH/SH+CH gap
    # is the same everywhere.
    # INSET — validation: the same MC RMS divided by the ANALYTIC sigma.  Those
    # two are computed independently (draws vs (A^T W A)^-1), so the ratio is a
    # real consistency test and not an identity; it should sit at 100%.
    # WIDER than the other panels.  The legend carries two entries per model and
    # there are three models now: at 7.6 in the six entries ran off the right
    # edge of the axes whatever the column count, and the threshold annotation
    # collided with the gain bar underneath it.
    fig, ax = plt.subplots(figsize=(W_GEOM, 2.75))
    # the 3σ detection threshold as a relative error: β_0 = 3σ <=> σ/β_0 = 1/3
    mug, acc = det["mu_grid"], 100.0 / det["nsig"]
    rel = {k: 100.0 * det["rms"][k] / mug for k in CASES}

    ax.axhspan(acc, 1e6, color=FIG.SPAN, lw=0, zorder=1)
    ax.axhline(acc, color="0.35", ls="-", lw=0.7, zorder=4)
    # RIGHT end of the threshold line, not the left: the curves fall with slope
    # -1, so the left end is where they are highest and the gain bar sits, and
    # the label had to squeeze between them.  Above the line on the right there
    # is nothing but the shaded band.
    ax.text(
        mug.max() * 1.35,
        acc * 1.14,
        rf"{det['nsig']:.0f}$\sigma$ Detection Threshold ({acc:.0f}"
        + (r"$\%$)" if USE_TEX else "%)"),
        fontsize=FIG.FS_NOTE,
        ha="right",
        va="bottom",
        color=FIG.DARK,
        zorder=6,
    )

    for k in CASES:
        ax.plot(
            mug,
            100.0 * det["sd"][k] / mug,
            color=CASE_COLOR[k],
            lw=0.8,
            ls="--",
            zorder=3,
            label=rf"{k}: $100\,\sigma/\beta_0$",
        )
        ax.plot(
            mug,
            rel[k],
            CASE_MARKER[k],
            ms=4.0,
            ls="none",
            zorder=5,
            label=rf"{k}: MC RMS Error",
            **FIG.marker(CASE_COLOR[k]),
        )

    # the gain, read horizontally at the accuracy threshold itself.  The bar
    # spans SH-only to SH+CH, the two ends of the argument; CH-only gets a tick
    # of its own so its detection limit can be read off the same line.
    xs = det["thr"]  # where each model's line crosses: β_0 = 3σ
    ax.plot([xs[SH_CH], xs[SH_ONLY]], [acc, acc], color="k", lw=1.0, zorder=6)
    for k in CASES:
        ax.plot([xs[k], xs[k]], [acc / 1.6, acc * 1.6], color="k", lw=1.0, zorder=6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(mug.min() * 0.7, mug.max() * 1.5)
    ax.set_ylim(
        min(rel[k].min() for k in CASES) * 0.45,
        max(rel[k].max() for k in CASES) * 3.0,
    )
    # NOT "true anomaly": that is the orbital element (the angle from
    # periapsis), and this is a mass fraction — the collision would be
    # actively misleading in an asteroid-gravity paper.
    ax.set_xlabel(r"Anomaly Mass Fraction $\beta_0$ (Truth)  [-]")
    ax.set_ylabel(r"MC RMS Error / $\beta_0$  " + (r"[$\%$]" if USE_TEX else "[%]"))
    ax.grid(True)
    ax.set_axisbelow(True)
    # three models x two entries each: three columns of two, above the axes
    FIG.legend_above(ax, ncol=3, fontsize=FIG.FS_NOTE, columnspacing=1.0)
    _save(fig, outdir, PREFIX + "fig2b_detection.pdf")

    # ---- FIG 3: EXPERIMENT 2 — position recovery over TRUTH POSITIONS -------
    # One file each: (a) how the per-truth error is distributed, (b) where the
    # truths were drawn, (c) the estimator's own scatter for one of them.
    tmc = res["truth_mc"]
    pe = tmc["err"]
    pos, pos_all = tmc["pos"], tmc["pos_all"]
    cylc = res["cyl"].center

    # (a) distribution of the per-truth RMS position error.  Its twin is fig 2a:
    # both redraw the WHOLE interior, both fit the whole interior, and both
    # report the CH target's component — so the axis names that component.
    fig, ax = plt.subplots(figsize=(0.32 * PAGE_W, 2.3))  # printed at 0.32 \textwidth
    case_hist(
        ax,
        pe,
        # two lines: the panel prints at 0.32 \textwidth
        r"Position Error $|\Delta\mathbf{p}_0|$," + "\nOne Fit per Truth Interior  [LU]",
        len(pe[SH_ONLY]),
    )
    _save(fig, outdir, PREFIX + "fig3_position_hist.pdf")

    # (b) where the truth anomalies were drawn.  EVERY anomaly is redrawn, each
    # about its own site, so every cloud is on the map: the fit never sees an
    # interior with anything already in its nominal place.
    fig, ax = plt.subplots(figsize=FS_WIDE)
    draw_silhouette(ax, V, F, 0, 2)
    other = np.concatenate([pos_all[:, j] for j in range(pos_all.shape[1]) if j != 0])
    ax.scatter(
        other[:, 0],
        other[:, 2],
        s=4,
        color="0.55",
        edgecolor="none",
        alpha=0.6,
        zorder=4,
        label="Other Anomaly Draws",
    )
    ax.scatter(
        pos[:, 0],
        pos[:, 2],
        s=7,
        color=COLOR[3],
        edgecolor="w",
        lw=0.25,
        zorder=5,
        label="CH Target Draws",
    )
    ax.plot(P[:, 0], P[:, 2], "*", ms=9, mfc="k", mec="w", mew=0.5, ls="none",
            zorder=7, label="Nominal Sites")
    ax.plot(
        cylc[0],
        cylc[2],
        marker="v",
        ms=6.5,
        ls="none",
        zorder=6,
        label="CH Cylinder",
        **FIG.marker(ACCENT, mew=0.5),
    )
    ax.set_xlabel("$x$ [LU]")
    ax.set_ylabel("$z$ [LU]")
    ax.set_aspect("equal")
    FIG.legend_above(ax, ncol=4, fontsize=FIG.FS_NOTE, handlelength=1.2, columnspacing=1.0)
    _save(fig, outdir, PREFIX + "fig3_position_truths.pdf")

    # (c) ONE truth: every anomaly, every plane, every model.
    # A 3x3 GRID — rows are the anomalies, columns the coordinate planes.  This
    # was a single x-z panel for the shallow anomaly alone, which showed one
    # ninth of the covariance the estimator actually has: a 3-D position has
    # three planes and the experiment has three anomalies.  The grid shows the
    # ANISOTROPY (a patch localizes far better ACROSS its line of sight than
    # ALONG it, which only the x-y and y-z cells reveal) and the fall-off with
    # distance from the cylinder, in one read.
    #
    # Each cell is scaled to its WIDEST model so nothing is cut off, and carries
    # a zoom inset at the scale of its tightest one wherever those two differ by
    # more than 5x and the inset magnifies at least ZOOM_MIN_MAG.  Which model
    # is widest flips between rows — SH where the patch overlooks the anomaly,
    # CH-only where it does not — which is itself the result, so the panel
    # never fixes one model as the reference.
    from matplotlib.patches import Rectangle

    planes = ((0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z"))
    n_a = len(P)
    W3 = 0.82 * PAGE_W  # printed at 0.82 \textwidth (the whole figure fits one page)
    fig, axs = plt.subplots(
        n_a, 3, figsize=(W3, W3 * n_a / 3 + 0.45), layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.04, hspace=0.04)
    axs = np.atleast_2d(axs)
    for ja in range(n_a):
        tru3 = tmc["rep_truths"][ja]
        for ic, (ia, ib, la, lb) in enumerate(planes):
            axg = axs[ja, ic]
            ixp = np.ix_([ia, ib], [ia, ib])
            clouds = {c: tmc["cloud"][c][ja][:, [ia, ib]] for c in CASES}
            covs = {c: tmc["cov"][c][ja][ixp] for c in CASES}
            # SCALE: the main axes hold the LARGEST model, so nothing is cut
            # off, and an INSET re-draws the cell at the scale of the SMALLEST
            sig_of = {
                c: max(np.sqrt(covs[c][0, 0]), np.sqrt(covs[c][1, 1])) for c in CASES
            }
            big = max(sig_of, key=sig_of.get)
            small = min(sig_of, key=sig_of.get)
            order = sorted(CASES, key=lambda c: -sig_of[c])  # widest first
            cloud_cases(axg, clouds, covs, order, lw=0.8, bins=28)
            axg.plot(tru3[ia], tru3[ib], "*", ms=7, mfc="w", mec="k", mew=0.5, zorder=9)
            # FRAME: every cloud whole, plus — where the cell zooms (> 5x) —
            # an empty corner for the inset, so it never covers a cloud
            ratio = sig_of[big] / max(sig_of[small], 1e-30)
            xl, yl, rect = zoom_frame(clouds, covs, order,
                                      zoom=ZOOM_POS_COV and ratio >= 5.0)
            # the inset's half-width: ZOOM_HALF sigma of the widest model NEAR
            # the smallest (those it carries); its magnification is the true
            # scale ratio to the parent axes.  Below ZOOM_MIN_MAG, no inset:
            # re-frame without the empty corner.
            near = [c for c in order if sig_of[c] <= 3.0 * sig_of[small]]
            rz = ZOOM_HALF * max(sig_of[c] for c in near)
            mag = rect[2] * (xl[1] - xl[0]) / (2.0 * rz) if rect is not None else 0.0
            if rect is not None and mag < ZOOM_MIN_MAG:
                xl, yl, rect = zoom_frame(clouds, covs, order, zoom=False)
            print(f"  fig3_position_cov [{names[ja]}, {la}-{lb}]: ratio {ratio:.1f}, "
                  f"inset {mag:.2f}x -> {'shown' if rect is not None else 'none'}")
            axg.set_xlim(*xl)
            axg.set_ylim(*yl)
            axg.set_aspect("equal")
            axg.set_xlabel(f"${la}$ [LU]", labelpad=1)
            axg.set_ylabel(f"${lb}$ [LU]", labelpad=1)
            for ax_ in (axg.xaxis, axg.yaxis):
                ax_.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
            axg.ticklabel_format(style="sci", scilimits=(-2, 2), useMathText=True)
            axg.tick_params(labelsize=FIG.FS_SMALL)
            axg.xaxis.get_offset_text().set_fontsize(FIG.FS_SMALL)
            axg.yaxis.get_offset_text().set_fontsize(FIG.FS_SMALL)
            axg.grid(True)
            if ic == 1:
                axg.set_title(names[ja], fontsize=FIG.FS_TEXT)

            # THE ZOOM, only where it zooms (models > 5x apart, inset
            # >= ZOOM_MIN_MAG), carrying the models NEAR
            # the smallest, in the corner the frame left empty; its
            # magnification (true scale ratio) is written inside it, no ticks
            if rect is not None:
                azi = axg.inset_axes(rect, facecolor="white")
                azi.set_zorder(10)
                cz = clouds[small].mean(axis=0)
                cloud_cases(azi, clouds, covs, near, lw=0.7, bins=26)
                azi.plot(tru3[ia], tru3[ib], "*", ms=5, mfc="w", mec="k", mew=0.45, zorder=9)
                azi.set_xlim(cz[0] - rz, cz[0] + rz)
                azi.set_ylim(cz[1] - rz, cz[1] + rz)
                azi.set_aspect("equal")
                azi.set_xticks([])
                azi.set_yticks([])
                for sp_ in azi.spines.values():
                    sp_.set_edgecolor("0.45")
                    sp_.set_linewidth(0.5)
                    sp_.set_visible(True)
                zoom_label(azi, mag)
                axg.add_patch(
                    Rectangle(
                        (cz[0] - rz, cz[1] - rz), 2 * rz, 2 * rz,
                        fill=False, ec="0.45", ls="--", lw=0.5, zorder=9,
                    )
                )
    h, lab_, title = cloud_handles(CASES)
    fig.legend(
        h, lab_, loc="outside upper center", ncol=len(lab_), title=title,
        frameon=False, **CLOUD_LEGEND,
    )
    _savefig(fig, os.path.join(outdir, PREFIX + "fig3_position_cov.pdf"), fit=True, bbox_inches="tight")

    # ---- FIG 3b: REACH — where each model can see an anomaly at all --------
    # Two figures from one construction (`reach_panels`): the 1σ on a test
    # anomaly's MASS, and on its POSITION — can a model weigh an anomaly there,
    # and can it place one.
    rm = res["reach"]
    titles = {k: k for k in CASES}
    reach_panels(
        rm["sigma"],
        rm["x"],
        rm["z"],
        V,
        P,
        res["target"],
        [res["cyl"]],
        titles,
        REACH_LEVELS_MASS,
        PRIOR_SIGMA,
        r"Mass-Fraction 1$\sigma$  [-]",
        os.path.join(outdir, PREFIX + "fig3b_reach_map.pdf"),
    )
    reach_panels(
        rm["sigma_pos"],
        rm["x"],
        rm["z"],
        V,
        P,
        res["target"],
        [res["cyl"]],
        titles,
        REACH_LEVELS_POS,
        rm["pos_prior"],
        r"Position 1$\sigma$  [LU]",
        os.path.join(outdir, PREFIX + "fig3b_reach_map_position.pdf"),
    )

    # ---- FIG 4: residual amplitude spectrum, before and after the fit ------
    # Per-degree (SH) / per-order and per-radial-mode (CH) RMS of the
    # WHITENED coefficient residual (`whitened_group_rms`),
    #     PRE-fit  = measured − homogeneous model   (= the discrepancy + noise)
    #     POST-fit = measured − (homogeneous + A β̂)
    # SH: by σ_i (the Stokes noise is diagonal).  CH: by the group's own block
    # of Σ_c, because the step-1 noise is strongly correlated — in raw units
    # every CH coefficient sits below its marginal σ and PRE = POST.  "1" is
    # exactly the noise floor: a post-fit spectrum sitting on 1 says the fit
    # has consumed the signal and σ is the right size.
    sp = res["spectra"]
    Lmin, Lmax = sp["Lmin"], sp["Lmax"]
    sh_ok = sh_real_mask(Lmin, Lmax)

    def _groups(key):
        """(x values, list of index arrays) for the spectrum grouping."""
        if key == "ch":  # by azimuthal order m
            xs = np.unique(sp["ch_m"])
            return xs, [np.where(sp["ch_m"] == m)[0] for m in xs]
        xs, gr, acc = [], [], 0  # SH: by degree n
        for n in range(Lmin, Lmax + 1):
            k = 2 * (n + 1)
            xs.append(n)
            gr.append(np.arange(acc, acc + k))
            acc += k
        return np.array(xs), gr

    fig4_keys = [
        ("sh", "SH Degree $n$  [-]"),
        ("ch", "CH Azimuthal Order $m$  [-]"),
    ]
    # SH by degree and CH by order only.  No per-kR panels (fig 4 nor 4b): even
    # whitened, PRE = POST ≈ 1.2σ at every kR, because the anomaly's signal is
    # a combination ACROSS kR within one order, which a group of one kR per
    # order splits.
    # The same figure twice: the MASS fit (positions at truth; PRE = measured −
    # homogeneous) and the POSITION fit (masses at truth; PRE = measured − model
    # at the start), on the same measured coefficients.
    for sp_k, stem in ((sp, "fig4_coefficients"), (res["spectra_pos"], "fig4_coefficients_position")):
        for key, xlab in fig4_keys:
            d = sp_k[key]
            pre = d["data"]  # measured − reference (homogeneous, or the start)
            post = d["data"] - d["model"]  # measured − fitted
            xs, gr = _groups(key)
            if key == "sh":  # the S̄_n0 slots are not coefficients (`sh_real_mask`)
                gr = [g[sh_ok[g]] for g in gr]
                wr = lambda v: whitened_group_rms(v, gr, sigma=d["sigma"])
            else:  # Σ_c = T Tᵀ, T = step 1's `to_coef`
                wr = lambda v: whitened_group_rms(v, gr, T=d["T"])
            coefficient_panel(
                xs, wr(pre), wr(post), xlab,
                os.path.join(outdir, f"{PREFIX}{stem}_{key}.pdf"),
            )

    # ---- FIG 4d: fig 4 for EVERY observation model ------------------------
    # One panel per experiment and block: the pre-fit curve (the same in every
    # model) and one post-fit curve per model that fits that block, so the SH
    # panel carries SH and SH + CH, the CH panel CH and SH + CH.  Six fits in
    # all: three models × (mass, position).
    label_case = {SH_ONLY: "SH", CH_ONLY: "CH", SH_CH: "SH+CH"}
    for sp_k, stem in ((sp, "fig4d_coefficients_mass"),
                       (res["spectra_pos"], "fig4d_coefficients_position")):
        for key, xlab in fig4_keys:
            d = sp_k[key]
            xs, gr = _groups(key)
            if key == "sh":
                gr = [g[sh_ok[g]] for g in gr]
                wr = lambda v: whitened_group_rms(v, gr, sigma=d["sigma"])
            else:
                wr = lambda v: whitened_group_rms(v, gr, T=d["T"])
            posts = [
                (label_case[k], wr(d["data"] - m), CASE_COLOR[k], CASE_MARKER[k])
                for k, m in d["model_case"].items()
            ]
            coefficient_panel_cases(
                xs, wr(d["data"]), posts, xlab,
                os.path.join(outdir, f"{PREFIX}{stem}_{key}.pdf"), ncol=3,
            )

    # ---- FIG 4b: power spectrum of the MEASURED field, and its uncertainty ----
    # Fig 4's groups, but the whole measured coefficients (body + anomalies +
    # noise) rather than their discrepancy from the homogeneous model, and
    # POWER (Σ of squares per group) rather than RMS amplitude — see
    # `power_spectrum_plot`.
    psd_ylab = {
        "sh": r"Power per Degree  $\sum_m (\bar C_{nm}^2+\bar S_{nm}^2)$  [-]",
        "ch": "Power per Azimuthal Order  [-]",
    }
    for key, xlab in fig4_keys:
        d = sp[key]
        measured = d["homog"] + d["data"]  # = heterogeneous truth + noise
        xs, gr = _groups(key)
        if key == "sh":
            gr = [g[sh_ok[g]] for g in gr]
        power_spectrum_plot(
            xs,
            gr,
            measured,
            d["sigma"],
            xlab,
            psd_ylab[key],
            os.path.join(outdir, f"{PREFIX}fig4b_psd_{key}.pdf"),
            meas_label="Measured: Body + Anomalies + Noise",
        )

    # ---- FIG 4c: is step 1's CH set valid for the total field? ------------
    step1_check_plot(
        [res["step1"]], ["pt1"],
        os.path.join(outdir, PREFIX + "fig4c_step1_check.pdf"), colors=[COLOR[0]],
    )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7 — HOW GOOD WOULD THE GLOBAL FIELD HAVE TO BE?  (L_SH SWEEP)
# ═══════════════════════════════════════════════════════════════════════════
# Everything above compares one near-surface patch against a global field
# truncated at ONE degree.  That is the comparison a mission actually faces,
# but it invites the obvious objection: the patch is winning only because the
# global solution was cut short.  The SH series is complete and the CH patch is
# finite, so more degrees MUST close the gap.  The question is whether it closes
# at a degree anyone will ever have.
#
# The sweep answers it directly: hold the cylinder, the anomalies and the
# precision fixed, and walk L_SH up.  Everything here is ANALYTIC — the Fisher
# covariances of TABLE 1 and TABLE 4, not a Monte-Carlo per degree — so the
# whole curve costs about what one extra figure costs.
#
# THE NOISE.  The OD budget sets each degree's σ (`sh_noise`): it depends on the
# tracking, not on where the expansion is cut, so walking L up adds degrees at
# their own fixed precision and the sweep passes through TABLE 4 at L = Lmax_sh.


def _sh_count(L, Lmin=SH_LMIN):
    """How many packed coefficients degrees Lmin..L occupy."""
    return sum(2 * (n + 1) for n in range(Lmin, L + 1))


def _first_reach(L_values, curve, level):
    """
    Smallest degree in `L_values` at which `curve` first drops to `level`, by
    linear interpolation in log(sigma) between the bracketing degrees; None if
    it never gets there.  This is the number the sweep exists to produce: the
    degree a GLOBAL solution needs to match what one LOCAL patch already gives.
    """
    c = np.asarray(curve, float)
    for i in range(len(c)):
        if c[i] <= level:
            if i == 0:
                return float(L_values[0])
            y0, y1 = np.log(c[i - 1]), np.log(c[i])
            t = (np.log(level) - y0) / (y1 - y0)
            return float(L_values[i - 1] + t * (L_values[i] - L_values[i - 1]))
    return None


def sweep_lmax_sh(res, L_values=None, verbose=True):
    """
    Mass-fraction and position 1-sigma for every case and EVERY anomaly as L_SH
    walks up, with their posterior/prior ratios R and the R >=
    PRIOR_RATIO_THRESHOLD flags — pt2's sweep, for this experiment.  Reads its
    geometry out of `res` so the sweep and the tables describe one experiment.
    """
    P, beta_true, bulk = res["P"], res["beta_true"], res["bulk"]
    obs = res["obs"]
    Rref, target = res["Rb"], res["target"]
    names = res["names"]
    # 2..9 by default: the curves have settled by then, and `Bulk.stokes` is a
    # tetrahedral quadrature whose Gauss order grows with Lmax (20 s at 14,
    # 35 s at 16, two minutes at 22).
    L_values = list(range(2, 10)) if L_values is None else list(L_values)
    Ltop = max(L_values)

    # ONE quadrature at the top degree, then SLICED.  The packing runs
    # [C10,S10,C11,S11,C20,S20,...] from SH_LMIN, strictly degree by degree, so
    # the first `_sh_count(L)` rows ARE the degree-L truncation.
    cs_top = bulk.stokes(SH_LMIN, Ltop, Rref)
    A_sh_top = A_stokes(P, SH_LMIN, Ltop, Rref) - cs_top[:, None]
    sig_sh_top = sh_noise(len(cs_top), Rref, cyls=[res["cyl"]])

    # The CH block does not depend on L_SH at all — that is the point of the
    # comparison — so it is built once and reused at every degree.  CH-only is
    # therefore a FLAT LINE across the sweep: the level the global field is
    # trying to reach.
    chm = res["ch_model"]
    ch_op = chm.op
    A_ch = ch_op @ A_field_contrast(P, bulk, obs)
    sig_ch = chm.sigma

    mass = {k: [] for k in CASES}
    mass_prior = {k: [] for k in CASES}
    pos = {k: [] for k in CASES}
    pos_prior = {k: [] for k in CASES}
    ncf = []
    for L in L_values:
        nk = _sh_count(L)
        A_sh, sig_sh = A_sh_top[:nk], sig_sh_top[:nk]
        blk = case_blocks(A_sh, sig_sh, A_ch, sig_ch)
        # EVERY anomaly's position, all of them FREE at once — the same
        # experiment TABLE 2 and fig 3 run.  Seeded with POS_PRIOR_SIGMA so
        # that R is defined where the data see nothing.
        C_pos = position_covariance_joint(
            P,
            obs,
            sig_sh,
            sig_ch,
            L,
            Rref,
            ch_op,
            masses=beta_true,
            prior_sigma=POS_PRIOR_SIGMA,
        )
        for k in CASES:
            m_sig = posterior_sigma(
                mass_fraction_covariance(blk[k], prior_sigma=PRIOR_SIGMA)
            )
            mass[k].append(m_sig)
            mass_prior[k].append(m_sig / PRIOR_SIGMA >= PRIOR_RATIO_THRESHOLD)
            # a NORM per anomaly, from its marginal 3x3 diagonal block
            p_sig = np.array(
                [
                    posterior_norm(C_pos[k][3 * j : 3 * j + 3, 3 * j : 3 * j + 3])
                    for j in range(len(P))
                ]
            )
            pos[k].append(p_sig)
            pos_prior[k].append(p_sig / POS_PRIOR_NORM >= PRIOR_RATIO_THRESHOLD)
        ncf.append(nk)
    return dict(
        L=np.array(L_values),
        mass={k: np.array(v) for k, v in mass.items()},  # (n_L, n_anom)
        # Marginal uncertainty reduction: R near one is flagged "prior".
        mass_prior_ratio={k: np.array(v) / PRIOR_SIGMA for k, v in mass.items()},
        mass_prior={k: np.array(v) for k, v in mass_prior.items()},
        pos={k: np.array(v) for k, v in pos.items()},  # (n_L, n_anom)
        pos_prior_ratio={k: np.array(v) / POS_PRIOR_NORM for k, v in pos.items()},
        pos_prior={k: np.array(v) for k, v in pos_prior.items()},
        n_coef=np.array(ncf),
        target=target,
        names=names,
        L_nominal=res["Lmax_sh"],
        prior_ratio_threshold=PRIOR_RATIO_THRESHOLD,
    )


def sweep_report(sw):
    """The sweep's numbers, in the same voice as `results_report`."""
    L, tgt, names = sw["L"], sw["target"], sw["names"]
    Ln = sw["L_nominal"]
    i_nom = int(np.argmin(np.abs(L - Ln)))
    print(f"\n{SEP}")
    print("  TABLE 6 — L_SH sweep: does the near-surface patch survive a")
    print("            better global field?")
    print(SEP)
    print(
        f"  target anomaly: {names[tgt]} | CH normalized, step 1 LS | "
        "σ from the Doppler OD budget"
    )
    print(
        f"  Prior-dominated: R = posterior sigma / prior sigma >= "
        f"{sw['prior_ratio_threshold']:.2f}."
    )
    print(
        "  The position sigma below is TABLE 2's statistic — a 3-D norm on |Δp| from"
        "\n  the joint fit, all anomalies free.  It is ONE nominal interior, where"
        "\n  TABLE 2 is an RMS over the whole truth sample, so read the two for"
        "\n  agreement in scale and in ordering, not digit for digit."
    )
    d = sw
    # Every other table in this study carries its gain against SH beside
    # the number it is a gain on; this one does too, so the sweep can be
    # read for "does the patch still help" without the reader dividing.
    head = lambda pre: "".join(
        f"{pre + k:>12}" + ("" if k == SH_ONLY else f"{'gain':>7}")
        for k in CASES
    )
    print(f"  {'L':>3} {'n_coef':>7} {head('σβ ')} |{head('pos ')}")
    ms = {k: d["mass"][k][:, tgt] for k in CASES}
    ps = {k: d["pos"][k][:, tgt] for k in CASES}
    bad = d["mass_prior"][SH_ONLY][:, tgt] | d["pos_prior"][SH_ONLY][:, tgt]
    for i, Li in enumerate(L):
        mark = "  <- main run" if i == i_nom else ""
        if bad[i]:
            mark = "  (*)" + mark
        cell = lambda v: "".join(
            f"{v[k][i]:12.2e}"
            + ("" if k == SH_ONLY else f"{_gain(v[SH_ONLY][i] / v[k][i]):>7}")
            for k in CASES
        )
        print(
            f"  {Li:3d} {d['n_coef'][i]:7d} {cell(ms)} |{cell(ps)}" + mark
        )
    if bad.any():
        print(
            "  (*) The SH-only mass or position sigma remains near its prior "
            "sigma;\n      a gain against it uses a prior-dominated baseline."
        )
    # The headline, and the reason CH-only earns a column: it is FLAT in L,
    # so it is a fixed bar the global field is trying to clear.  Two
    # questions, then: what degree does SH need to match the JOINT fit, and
    # what degree does it need just to match the PATCH ALONE?
    for lbl, cs, tgts in (
        ("mass fraction", ms[SH_ONLY], (ms[SH_CH][i_nom], ms[CH_ONLY][i_nom])),
        ("position", ps[SH_ONLY], (ps[SH_CH][i_nom], ps[CH_ONLY][i_nom])),
    ):
        for what, tv in zip(("SH+CH", "CH"), tgts):
            hit = _first_reach(L, cs, tv)
            if hit is None:
                print(
                    f"  => {lbl}: SH-only does not reach the L={Ln} {what} "
                    f"value ({tv:.2e}) at any degree up to {L[-1]}"
                )
            else:
                print(
                    f"  => {lbl}: SH-only would need degree {hit:.1f} to "
                    f"match the L={Ln} {what} value ({tv:.2e})"
                )
    print(
        f"  => SH/SH+CH gain at L={L[0]}: {_gain(ms[SH_ONLY][0]/ms[SH_CH][0])} "
        f"mass, {_gain(ps[SH_ONLY][0]/ps[SH_CH][0])} position;  at "
        f"L={L[-1]}: {_gain(ms[SH_ONLY][-1]/ms[SH_CH][-1])} mass, "
        f"{_gain(ps[SH_ONLY][-1]/ps[SH_CH][-1])} position"
    )
    # per-anomaly, at the two ends: the patch is local, and the table should
    # show that it stays local however far the global expansion is pushed
    d0 = sw
    print("\n  per-anomaly mass gain, SH / SH+CH")
    print(f"  {'anomaly':22s} {f'L={L[0]}':>9} {f'L={L[i_nom]}':>9} {f'L={L[-1]}':>9}")
    for j, nm in enumerate(names):
        g = d0["mass"][SH_ONLY][:, j] / d0["mass"][SH_CH][:, j]
        pr = d0["mass_prior"][SH_ONLY][:, j]
        cells = "".join(
            f"{_gain(g[i]):>9}" if not pr[i] else f"{'(prior)':>9s}"
            for i in (0, i_nom, -1)
        )
        print(f"  {nm:22s}{cells}")


def make_sweep_plots(sw, outdir=FIG_DIR):
    """
    Posterior/prior sigma ratios R of the mass fraction and the position
    against L_SH — pt2 fig 6c/6d, drawn for this experiment.  One file per
    quantity, one cell per anomaly with every case in each cell, and ONE y range
    across the pair, which is dimensionless throughout.  R = 1 is the prior
    itself; a point at or above the threshold has barely moved off it and
    carries a cross.

    NO GAIN PANELS.  They plotted ratios of the curves already drawn here, which
    is the same information a second time: with SH-only on the same axes the
    reader takes the ratio off the gap between the curves.  The crossing degrees
    the gains existed to show are quoted outright in TABLE 6.

    The cases carrying the CH block look flat in the target's cell, and that IS
    the content: those solutions are set by the patch, not by how far the
    global expansion is pushed.
    """
    os.makedirs(outdir, exist_ok=True)
    L, names = sw["L"], sw["names"]
    Ln = sw["L_nominal"]
    thr = sw["prior_ratio_threshold"]
    d_main = sw

    def _grid(getter, ylab, fname, ylim, flags):
        """One cell per ANOMALY, every case drawn in each (`lsh_ratio_grid`)."""
        lsh_ratio_grid(
            L, Ln, names, CASES, CASE_COLOR, CASE_MARKER, CH_ONLY,
            lambda k, j: getter(d_main, k, j), lambda k, j: flags(d_main, k, j),
            ylab, os.path.join(outdir, fname), ylim, thr,
        )

    _mass_ratio = lambda d, k, j: d["mass_prior_ratio"][k][:, j]
    _mass_prior = lambda d, k, j: d["mass_prior"][k][:, j]
    _pos_ratio = lambda d, k, j: d["pos_prior_ratio"][k][:, j]
    _pos_prior = lambda d, k, j: d["pos_prior"][k][:, j]

    def _span(getter):
        v = np.concatenate(
            [
                np.asarray(getter(d_main, k, j), float)
                for k in CASES
                for j in range(len(names))
            ]
        )
        v = v[np.isfinite(v) & (v > 0)]
        return (0.6 * v.min(), 1.9 * v.max())

    # ONE y range across the pair, with R = 1 always in frame
    m_lim, p_lim = _span(_mass_ratio), _span(_pos_ratio)
    ratio_lim = (min(m_lim[0], p_lim[0]), max(1.2, m_lim[1], p_lim[1]))
    _grid(
        _mass_ratio,
        r"Mass-Fraction $R = \sigma_{\mathrm{post}} / \sigma_{\mathrm{prior}}$  [-]",
        PREFIX + "fig5a_lsh_mass_prior_ratio.pdf",
        ylim=ratio_lim,
        flags=_mass_prior,
    )
    _grid(
        _pos_ratio,
        r"Position $R = \sigma_{\mathrm{post}} / \sigma_{\mathrm{prior}}$  [-]",
        PREFIX + "fig5b_lsh_position_prior_ratio.pdf",
        ylim=ratio_lim,
        flags=_pos_prior,
    )


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# TABLE 7 — budget regime map: which OD assumptions decide SH vs CH
# ═══════════════════════════════════════════════════════════════════════════
# Under EQUAL TIME (NOISE MODEL) every extra pass also lengthens the SH data by
# one sortie, so tracking MORE or LESS moves both blocks together and the gain
# saturates at the ratio of their information per sortie hour; home-orbit days
# only add to SH.  The unmodelled-acceleration floor is different: it is most
# of the SH segment noise (nominal 0.123 µGal, Doppler 0.071, on 3.0-h segments
# at 50 km; 1 µGal at the NEAR solar-pressure level) and nothing next to the CH
# one (7.5–14 µGal), so it is the lever that moves the DEEP result; the Doppler
# noise does the opposite, all of the CH noise and little of the SH.  The map is
# printed so the comparison is read as a regime, not as one tuned point.
# Nominal first; one constant changed per row.
BUDGET_SWEEP = (
    ("nominal", {}),
    ("home orbit 0 d", dict(OD_HOME_DAYS=0.0)),
    ("home orbit 30 d", dict(OD_HOME_DAYS=30.0)),
    ("home orbit 90 d", dict(OD_HOME_DAYS=90.0)),
    ("10 passes per cylinder", dict(OD_N_PASS=10)),
    ("100 passes per cylinder", dict(OD_N_PASS=100)),
    ("1000 passes per cylinder", dict(OD_N_PASS=1000)),
    ("Doppler 0.1 mm/s", dict(OD_SIGMA_V=1e-4)),
    ("floor 1e-9 (OSIRIS-REx)", dict(OD_SIGMA_SA=1e-9)),
    ("floor 3e-9 m/s²", dict(OD_SIGMA_SA=3e-9)),
    ("floor 3e-8 m/s²", dict(OD_SIGMA_SA=3e-8)),
)


def budget_sweep(res, settings=BUDGET_SWEEP):
    """
    Analytic mass and position σ of every anomaly, in all three observation
    models, at the nominal interior, for each OD budget in `settings`.  The
    same calls as the L_SH sweep at L = Lmax_sh: step 1 is rebuilt per budget
    (the cache is keyed on the budget constants), masses with positions known,
    positions with masses known.
    """
    P, beta_true, bulk = res["P"], res["beta_true"], res["bulk"]
    obs, cyl, Rref, Lmax = res["obs"], res["cyl"], res["Rb"], res["Lmax_sh"]
    A_sh = A_stokes_contrast(P, bulk, SH_LMIN, Lmax, Rref)
    A_f = A_field_contrast(P, bulk, obs)
    rows = []
    for label, kw in settings:
        with budget_override(**kw):
            chm = ch_model_for(cyl, obs)
            sig_sh = sh_noise(A_sh.shape[0], Rref, cyls=[cyl])
            blk = case_blocks(A_sh, sig_sh, chm.op @ A_f, chm.sigma)
            C_pos = position_covariance_joint(
                P, obs, sig_sh, chm.sigma, Lmax, Rref, chm.op,
                masses=beta_true, prior_sigma=POS_PRIOR_SIGMA,
            )
            rows.append(dict(
                label=label,
                changed=next(iter(kw), None),
                days=sh_budget(Rref, [cyl])["days"],
                sa_sh=sh_budget(Rref, [cyl])["sigma_a_ugal"],
                sg_ch=chm.budget["sigma_g_ugal"],
                mass={k: posterior_sigma(mass_fraction_covariance(
                    blk[k], prior_sigma=PRIOR_SIGMA)) for k in CASES},
                pos={k: np.array([posterior_norm(C_pos[k][3*j:3*j+3, 3*j:3*j+3])
                                  for j in range(len(P))]) for k in CASES},
            ))
    return dict(rows=rows, names=res["names"], target=res["target"],
                cases=(SH_ONLY, CH_ONLY, SH_CH))


WIN_MARGIN = 1.1  # a gain within 10% of 1 is a tie, not a win


def budget_sweep_report(bs, i_deep=None, ch_label="CH"):
    """
    TABLE 7.  Gains against SH alone for the CH target and for one deep
    anomaly (default: the one CH alone serves worst at the nominal budget),
    then which budgets let CH alone beat SH on the deep one.  pt2 passes its
    network cases and its deep anomaly through the same printer.
    """
    rows, names, tgt = bs["rows"], bs["names"], bs["target"]
    sh, ch, jt = bs["cases"]
    g = lambda r, q, k, j: r[q][sh][j] / r[q][k][j]
    if i_deep is None:
        others = [j for j in range(len(names)) if j != tgt]
        i_deep = min(others, key=lambda j: g(rows[0], "mass", ch, j))
    print(f"\n{SEP}")
    print("  TABLE 7 — OD budget regime map: gain vs SH, nominal interior, analytic")
    print(SEP)
    print(f"  target = {names[tgt]},  deep = {names[i_deep]};  one constant "
          f"changed per row, EQUAL TIME throughout")
    print(f"  (SH gets the home orbit plus every sortie).  Masses with positions "
          f"known, positions with masses known.")
    head = (f"  {'budget':26s} {'SH days':>8} {'σ_a SH':>7} {'σ_g CH':>7} |"
            f"{'mass: target':>15} {'':>7} {'deep':>9} {'':>7} |"
            f"{'position: target':>17} {'':>7} {'deep':>9} {'':>7}")
    sub = (f"  {'':26s} {'':>8} {'µGal':>7} {'µGal':>7} |"
           + f"{jt:>15} {ch_label:>7} {jt:>9} {ch_label:>7} |"
           + f"{jt:>17} {ch_label:>7} {jt:>9} {ch_label:>7}")
    print(head); print(sub)
    for r in rows:
        cells = []
        for q, w in (("mass", 15), ("pos", 17)):
            cells.append(f"{_gain(g(r, q, jt, tgt)):>{w}} {_gain(g(r, q, ch, tgt)):>7} "
                         f"{_gain(g(r, q, jt, i_deep)):>9} {_gain(g(r, q, ch, i_deep)):>7}")
        print(f"  {r['label']:26s} {r['days']:8.1f} {r['sa_sh']:7.2f} "
              f"{r['sg_ch']:7.0f} |" + " |".join(cells))
    win = [r["label"] for r in rows if g(r, "mass", ch, i_deep) > WIN_MARGIN]
    print(f"  ⇒ {ch_label} alone beats SH alone on the deep mass ({names[i_deep]}) by more "
          f"than {100 * (WIN_MARGIN - 1):.0f}% only at:\n    "
          f"{', '.join(win) if win else 'none of these budgets'}.")
    for what, keys in (("tracking time (home days, passes)", ("OD_HOME_DAYS", "OD_N_PASS")),
                       ("unmodelled-acceleration floor", ("OD_SIGMA_SA",))):
        v = [g(r, "mass", ch, i_deep) for r in rows if r["changed"] in keys or r["changed"] is None]
        print(f"  ⇒ {what}: deep mass, {ch_label} alone, spans "
              f"{_gain(min(v))} – {_gain(max(v))} vs SH (nominal included).")


if __name__ == "__main__":
    res = run_experiment(
        Lmax_sh=6,  # observable spherical-harmonic degree (tracking limit)
        n_cyl_pts=500,  # samples in the cylinder (σ_g ∝ √N: information fixed)
        n_sweep=1000,  # detection-sweep noise draws per grid point
        outdir=FIG_DIR,
        verbose=True,
    )
    # The L_SH sweep extends TABLE 1 and TABLE 4 along one axis, so it runs on
    # the experiment that produced them rather than rebuilding its own geometry.
    sw = sweep_lmax_sh(res)
    sweep_report(sw)
    make_sweep_plots(sw, outdir=FIG_DIR)
    # TABLE 7: printed only, no figure
    budget_sweep_report(budget_sweep(res))

    print(f"\nSaved to {FIG_DIR}/ (one file per panel):")
    for _f in (
        PREFIX + "fig1_geometry.pdf",
        PREFIX + "fig1b_bouguer_sphere.pdf",
        PREFIX + "fig1c_bouguer_surface.pdf",
        PREFIX + "fig2a_massfraction_hist.pdf",
        PREFIX + "fig2a_massfraction_truths.pdf",
        PREFIX + "fig2a_massfraction_cov1.pdf",
        PREFIX + "fig2a_massfraction_cov2.pdf",
        PREFIX + "fig2b_detection.pdf",
        PREFIX + "fig3_position_hist.pdf",
        PREFIX + "fig3_position_truths.pdf",
        PREFIX + "fig3_position_cov.pdf",
        PREFIX + "fig3b_reach_map.pdf",
        PREFIX + "fig3b_reach_map_position.pdf",
        PREFIX + "fig4_coefficients_sh.pdf",
        PREFIX + "fig4_coefficients_ch.pdf",
        PREFIX + "fig4_coefficients_position_sh.pdf",
        PREFIX + "fig4_coefficients_position_ch.pdf",
        PREFIX + "fig4d_coefficients_mass_sh.pdf",
        PREFIX + "fig4d_coefficients_mass_ch.pdf",
        PREFIX + "fig4d_coefficients_position_sh.pdf",
        PREFIX + "fig4d_coefficients_position_ch.pdf",
        PREFIX + "fig4b_psd_sh.pdf",
        PREFIX + "fig4b_psd_ch.pdf",
        PREFIX + "fig4c_step1_check.pdf",
        PREFIX + "fig5a_lsh_mass_prior_ratio.pdf",
        PREFIX + "fig5b_lsh_position_prior_ratio.pdf",
    ):
        print("  " + _f)
    print("Done.")
    # every figure at once, the sweep ones included: `make_plots` used to
    # call this itself, before `make_sweep_plots` had drawn anything.  Skipped
    # headless (MPLBACKEND=Agg), where it can only warn.
    if mpl.get_backend().lower() != "agg":
        plt.show()
