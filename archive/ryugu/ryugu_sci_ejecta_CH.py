#!/usr/bin/env python3
"""
ryugu_sci_ejecta_CH.py — the Hayabusa2 SCI ejecta experiment on Ryugu, re-examined
with a cylindrical-harmonic (CH) local field.

Reference: Kikuchi et al. (2026), "Ejecta plume evolution in the Hayabusa2 impact
experiment on asteroid Ryugu", Icarus 452, 117023.  [K26 below]

K26 propagates the SCI ejecta curtain with a degree-4 spherical-harmonic (SH) field
and the four DCAM3 boulders with degree 8, and argues in its Appendix that this is
safe because "the SCI impact point lies close to the equatorial ridge, such that
ejecta particles traveled near or well outside the Brillouin sphere".  The SH
coefficients come from the constant-density polyhedron, so the polyhedron is the
ground truth of that argument.  This script puts numbers on it with the same truth:

  E1  K26 Fig. 25 — SH-4 acceleration error on the Brillouin sphere, plus the SH-8
      errors K26 quotes at 600/700/800 m.
  E2  Below the Brillouin sphere, where the curtain actually is: acceleration error
      vs SH degree over the curtain volume and along the local vertical, against an
      SH-4 + CH patch (the paper's own SH-4 plus one cylinder over the crater).
  E3  K26 Fig. 26a / Sec. 3.3 — net (gravity + centrifugal) acceleration and dynamic
      slope at the impact point; the ~20 % higher-order share of K26 Fig. 6.
  E4  K26 Figs. 14 and 26b,c — the curtain cross-section at 35 s and 497 s from the
      fitted scaling law (mu, C2, theta1, theta2), propagated in polyhedron / SH-4 /
      SH-8 / SH-4+CH / constant-g, and the curtain offsets in DCAM3 pixels.
  E5  K26 Sec. 5.4, Table 4, Fig. 24 — Boulders 1 and 2 re-impact (flight time,
      impact speed and angle, landing point) in polyhedron / SH-8 / SH-4 / SH-8+CH,
      against the GM (30.0 +- 0.4) and launch-state dispersion the paper uses.

Shape: SFM 49k (Watanabe et al. 2019, JAXA DARTS), km -> m, converted once to
meshes/ryugu_sfm49k.pk.  Units are SI throughout.  Heavy products are cached in
~/.cache/ryugu_sci keyed on the settings (RYUGU_NO_CACHE=1 recomputes).
Figures: figures/ryugu_sci_fig*.pdf.  Tables carry the numbers.
"""

import hashlib
import json
import math
import os
import pickle
import sys
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.special import jn_zeros, jv, jvp
import trimesh
from polyhedral_gravity import GravityEvaluable, Polyhedron, PolyhedronIntegrity

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import os as _os, sys as _sys  # shared modules live in <repo>/common
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "common")))
import figstyle as FIG  # noqa: E402  shared figure style (MCMC journal look)

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPE_PATH = os.path.join(HERE, "meshes", "ryugu_sfm49k.pk")
OUTDIR = os.path.join(HERE, "figures")
PREFIX = "ryugu_sci_"
CACHE_DIR = os.path.expanduser("~/.cache/ryugu_sci")
NO_CACHE = os.environ.get("RYUGU_NO_CACHE", "") == "1"
SEP = "=" * 74

# ── K26 constants ───────────────────────────────────────────────────────────
G_SI = 6.67430e-11
GM = 30.0  # [m^3/s^2]  K26 Sec. 3.2 (Watanabe et al. 2019)
GM_SIG = 0.4  # K26 Sec. 5.4
PERIOD = 7.63262 * 3600.0  # [s]
OMEGA = np.array([0.0, 0.0, 2.0 * np.pi / PERIOD])  # +z, prograde (K26 Fig. 20)
SCI_LAT, SCI_LON = 7.9, 301.3  # [deg] geocentric
R_CR = 7.3  # [m] apparent crater radius
MU, C2 = 0.42, 0.55  # velocity scaling, K26 Sec. 4.2
TH1, TH2 = 49.4, -17.4  # [deg] ejection angle model, Eq. (25)
G_LOC = 1.18e-4  # [m/s^2] net acceleration at the impact point (scaling g)
C_T = 0.92
T_CR = C_T * math.sqrt(R_CR / G_LOC)  # crater formation time, Eq. (4): ~229 s
GSD = 1060.0 * 0.615e-3  # [m/px] DCAM3 at the curtain epochs (Table 1, Sec. 2.2)
# Table 3: ejection speed [m/s], angle from local horizontal [deg], azimuth from
# north, clockwise [deg], with the 95 % half-widths.
BOULDERS = {
    1: dict(v=0.194, th=41.2, az=59.9, dv=0.003, dth=0.8, daz=2.1),
    2: dict(v=0.192, th=36.8, az=76.6, dv=0.006, dth=1.5, daz=1.8),
}
SECONDARY = (-11.8, 316.8)  # Region A secondary crater, K26 Sec. 5.5
K26_TABLE4 = {1: ("2.81-3.44", "18.6-19.9", "10.3-36.4"), 2: ("3.14-4.48", "18.5-20.8", "18.5-45.4")}

# ── settings ────────────────────────────────────────────────────────────────
SH_LMAX = 40  # coefficients computed to this degree
SH_LQ = 90  # Gauss-Legendre quadrature degree on the projection sphere
SH_R0_FAC = 1.20  # projection sphere radius / R_B
SH_CURTAIN, SH_BOULDER = 4, 8  # K26's truncations

CYL_R = 80.0  # [m] CH patch radius over the crater
CYL_TOP = 110.0  # [m] patch top above the impact point
CLEAR = 0.5  # [m] vertical clearance of field points above the terrain
N_FIT, N_SEL, N_TEST = 3000, 1500, 2500
CH_ALPHAS = (1.5, 2.0, 3.0, 4.0)
CH_MMAX = (6, 8, 10, 12)
CH_KR = (8.0, 12.0, 16.0)  # k_max R* targets, as in the TAG script
CH_CONDS = (1e-6, 1e-8, 1e-10, 1e-12)

CURTAIN_AZ = (5.0, 185.0)  # north edge (observed) and its southern mirror
CURTAIN_NR = 40
CURTAIN_RMIN = 0.1  # in crater radii (K26 Fig. 14)
CURTAIN_DT = 1.0  # [s] fixed-step RK4
CURTAIN_TEND = 497.0
CURTAIN_SNAP = (35.0, 497.0)
Z_LEVELS = np.arange(5.0, 50.01, 2.5)  # [m] curtain truncated at 50 m in K26

BOULDER_PATCH_R, BOULDER_PATCH_TOP = 120.0, 150.0
N_MC = int(os.environ.get("RYUGU_NMC", "40"))

OKABE = dict(
    poly="k",
    sh4=FIG.BLUE,
    sh8=FIG.SKY,
    ch=FIG.VERMILLION,
    cg=FIG.GREY,
    accent=FIG.WINE,
    green=FIG.GREEN,
    orange=FIG.ORANGE,
)


# ═══════════════════════════════════════════════════════════════════════════
# 0 — cache
# ═══════════════════════════════════════════════════════════════════════════
def _key(*parts):
    h = hashlib.sha1()  # keyed on settings, not code: plot edits must not recompute
    h.update(json.dumps(parts, sort_keys=True, default=str).encode())
    h.update(str(os.path.getsize(SHAPE_PATH)).encode())
    return h.hexdigest()[:12]


def cached(name, parts, fn):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{name}_{_key(name, parts)}.pkl")
    if not NO_CACHE and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    out = fn()
    with open(path, "wb") as f:
        pickle.dump(out, f)
    print(f"  [{name}: {time.time() - t0:.1f} s, cached]")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 1 — body: polyhedron truth, geometry, ENU frame
# ═══════════════════════════════════════════════════════════════════════════
class Body:
    def __init__(self, path=SHAPE_PATH, gm=GM):
        with open(path, "rb") as f:
            V, F = pickle.load(f)
        self.V, self.F = np.asarray(V, float), np.asarray(F, int)
        self.tm = trimesh.Trimesh(self.V, self.F, process=False)
        self.volume = float(self.tm.volume)
        self.rho = gm / (G_SI * self.volume)
        self.RB = float(np.linalg.norm(self.V, axis=1).max())
        self.ev = GravityEvaluable(
            Polyhedron(
                polyhedral_source=(self.V, self.F),
                density=self.rho,
                integrity_check=PolyhedronIntegrity.DISABLE,
            )
        )

    def field(self, P):
        """Potential U>0 and attraction g=+grad U, (N,), (N,3)."""
        P = np.atleast_2d(np.asarray(P, float))
        if P.shape[0] == 1:
            r = self.ev(computation_points=P[0], parallel=True)
            return np.array([r[0]]), np.asarray(r[1])[None, :]
        res = self.ev(computation_points=P, parallel=True)
        return np.array([r[0] for r in res]), np.array([r[1] for r in res])

    def acc(self, P):
        return self.field(P)[1]

    def surface_hit(self, origin, direction):
        """First intersection of a ray with the mesh (the one nearest the origin)."""
        loc, _, tri = self.tm.ray.intersects_location([origin], [direction])
        if len(loc) == 0:
            return None, None
        d = (loc - origin) @ direction
        i = int(np.argmin(d))
        return loc[i], int(tri[i])

    def surface_point(self, lat, lon):
        u = latlon_to_unit(lat, lon)
        p, tri = self.surface_hit(3.0 * self.RB * u, -u)
        return p, tri

    def mean_normal(self, p, radius):
        c = self.tm.triangles_center
        sel = np.linalg.norm(c - p, axis=1) < radius
        n = (self.tm.face_normals[sel] * self.tm.area_faces[sel, None]).sum(0)
        return n / np.linalg.norm(n), int(sel.sum())


def latlon_to_unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def unit_to_latlon(p):
    p = np.atleast_2d(p)
    r = np.linalg.norm(p, axis=1)
    return np.degrees(np.arcsin(p[:, 2] / r)), np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360.0


class ENU:
    """K26 Sec. 3.1: z = local vertical, x perpendicular to (vertical, spin) = east."""

    def __init__(self, origin, up):
        self.O = np.asarray(origin, float)
        z = up / np.linalg.norm(up)
        x = np.cross(OMEGA / np.linalg.norm(OMEGA), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        self.E = np.column_stack([x, y, z])  # body = O + E @ enu

    def to_enu(self, P):
        return (np.atleast_2d(P) - self.O) @ self.E

    def to_body(self, Q):
        return np.atleast_2d(Q) @ self.E.T + self.O

    def vec_to_body(self, w):
        return np.atleast_2d(w) @ self.E.T


def height_map(body, enu, half=200.0, step=2.0, top=80.0):
    """
    Terrain height z_enu(x, y): the highest facet below z = `top` over each grid
    node, by rasterizing the local facets in the ENU frame (= the first hit of a
    vertical ray coming down from `top`).
    """
    g = np.arange(-half, half + 0.5 * step, step)
    n = len(g)
    H = np.full((n, n), -np.inf)
    c = body.tm.triangles_center
    sel = np.linalg.norm(c - enu.O, axis=1) < 1.6 * half + 30.0
    T = enu.to_enu(body.tm.triangles[sel].reshape(-1, 3)).reshape(-1, 3, 3)
    for tri in T:
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = tri
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-12:
            continue
        i0 = max(0, int(np.ceil((min(x0, x1, x2) + half) / step)))
        i1 = min(n - 1, int(np.floor((max(x0, x1, x2) + half) / step)))
        j0 = max(0, int(np.ceil((min(y0, y1, y2) + half) / step)))
        j1 = min(n - 1, int(np.floor((max(y0, y1, y2) + half) / step)))
        if i1 < i0 or j1 < j0:
            continue
        X, Y = np.meshgrid(g[i0 : i1 + 1], g[j0 : j1 + 1], indexing="ij")
        l0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / det
        l1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / det
        l2 = 1.0 - l0 - l1
        ins = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        Z = np.where(ins, l0 * z0 + l1 * z1 + l2 * z2, -np.inf)
        Z = np.where(Z <= top, Z, -np.inf)
        sub = H[i0 : i1 + 1, j0 : j1 + 1]
        np.maximum(sub, Z, out=sub)
    if np.isinf(H).any():
        H = np.where(np.isinf(H), H[np.isfinite(H)].min() - 50.0, H)
    return g, H


# ═══════════════════════════════════════════════════════════════════════════
# 2 — spherical harmonics of the constant-density polyhedron
# ═══════════════════════════════════════════════════════════════════════════
def legendre_fn(L, x):
    """Fully (4pi) normalized associated Legendre functions, (L+1, L+1, N)."""
    x = np.atleast_1d(np.asarray(x, float))
    P = np.zeros((L + 1, L + 1, x.size))
    P[0, 0] = 1.0
    if L == 0:
        return P
    sx = np.sqrt(np.maximum(0.0, 1.0 - x * x))
    for m in range(1, L + 1):
        f = math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * (math.sqrt(2.0) if m == 1 else 1.0)
        P[m, m] = f * sx * P[m - 1, m - 1]
    for m in range(0, L):
        P[m + 1, m] = math.sqrt(2.0 * m + 3.0) * x * P[m, m]
    for m in range(0, L + 1):
        for n in range(m + 2, L + 1):
            a = math.sqrt(((2 * n + 1) * (2 * n - 1)) / ((n - m) * (n + m)))
            b = math.sqrt(((2 * n + 1) * (n + m - 1) * (n - m - 1)) / ((2 * n - 3) * (n - m) * (n + m)))
            P[n, m] = a * x * P[n - 1, m] - b * P[n - 2, m]
    return P


class SH:
    """U = GM/r sum (R/r)^n Pbar_nm(sin lat) (C cos m lon + S sin m lon); g = grad U."""

    FD_H = 0.02  # [m] central-difference step for the gradient

    def __init__(self, C, S, R, gm=GM):
        self.C, self.S, self.R, self.gm = C, S, R, gm
        self.Lmax = C.shape[0] - 1

    def pot_by_degree(self, P, L):
        P = np.atleast_2d(P)
        r = np.linalg.norm(P, axis=1)
        lam = np.arctan2(P[:, 1], P[:, 0])
        Pb = legendre_fn(L, P[:, 2] / r)
        ml = np.arange(L + 1)[:, None] * lam[None, :]
        cm, sm = np.cos(ml), np.sin(ml)
        out = np.empty((L + 1, len(r)))
        q = self.R / r
        for n in range(L + 1):
            s = np.einsum(
                "mN,mN->N",
                Pb[n, : n + 1],
                self.C[n, : n + 1, None] * cm[: n + 1] + self.S[n, : n + 1, None] * sm[: n + 1],
            )
            out[n] = self.gm / r * q**n * s
        return out

    def acc_by_degree(self, P, L):
        """(L+1, N, 3) contribution of each degree to g, by central differences."""
        P = np.atleast_2d(P)
        h = self.FD_H
        out = np.empty((L + 1, len(P), 3))
        for i in range(3):
            d = np.zeros(3)
            d[i] = h
            out[:, :, i] = (self.pot_by_degree(P + d, L) - self.pot_by_degree(P - d, L)) / (2 * h)
        return out

    def acc(self, P, L, scale=1.0):
        return scale * self.acc_by_degree(P, L).sum(0)


def sh_coefficients(body, L=SH_LMAX, Lq=SH_LQ, r0_fac=SH_R0_FAC):
    """
    Exact projection on a sphere r0 > R_B: Gauss-Legendre in sin(lat) x uniform
    longitude integrates Y_n Y_l exactly for n + l <= 2 Lq + 1, so aliasing from
    degrees above L is suppressed by (R_B/r0)^(2Lq-L), ~1e-6 here.
    """
    r0 = r0_fac * body.RB
    x, w = leggauss(Lq + 1)
    nlon = 2 * Lq + 2
    lon = 2 * np.pi * np.arange(nlon) / nlon
    X, LON = np.meshgrid(x, lon, indexing="ij")
    cl = np.sqrt(1 - X**2)
    P = r0 * np.column_stack([(cl * np.cos(LON)).ravel(), (cl * np.sin(LON)).ravel(), X.ravel()])
    U = body.field(P)[0].reshape(X.shape)
    Pb = legendre_fn(L, x)  # (L+1, L+1, nlat)
    C = np.zeros((L + 1, L + 1))
    S = np.zeros((L + 1, L + 1))
    dlon = 2 * np.pi / nlon
    for m in range(L + 1):
        Uc = (U * np.cos(m * LON)).sum(1) * dlon  # (nlat,)
        Us = (U * np.sin(m * LON)).sum(1) * dlon
        for n in range(m, L + 1):
            fac = (r0 / GM) * (r0 / body.RB) ** n / (4 * np.pi)
            C[n, m] = fac * np.sum(w * Pb[n, m] * Uc)
            S[n, m] = fac * np.sum(w * Pb[n, m] * Us)
    return C, S


# ═══════════════════════════════════════════════════════════════════════════
# 3 — CH patch: SH_ref + CH correction inside a cylinder over the site
# ═══════════════════════════════════════════════════════════════════════════
def n_for_kR(m_max, alpha, kR):
    n = 1
    while jn_zeros(m_max - 1, n)[-1] < kR * alpha:
        n += 1
    return n


class CHPatch:
    """
    Cylinder of radius R about the local vertical of `enu`, base plane z_enu = zb.
    Modes J_m(k rho) e^{-k z} (cos, sin)(m phi), k = j_mn/(alpha R), m < m_max,
    n <= n_max (B_0n dropped).  It carries the RESIDUAL field poly - SH(L_ref).
    """

    def __init__(self, enu, R, zb, ztop, alpha, m_max, n_max, L_ref):
        self.enu, self.R, self.zb, self.ztop = enu, R, zb, ztop
        self.alpha, self.m_max, self.n_max, self.L_ref = alpha, m_max, n_max, L_ref
        self.k = {m: jn_zeros(m, n_max) / (alpha * R) for m in range(m_max)}
        self.n_coef = n_max * (2 * m_max - 1)
        self.c = None
        self.col_scale = None

    def _cyl(self, P):
        q = self.enu.to_enu(P)
        rho = np.hypot(q[:, 0], q[:, 1])
        phi = np.arctan2(q[:, 1], q[:, 0])
        return rho, phi, q[:, 2] - self.zb, q

    def basis(self, P, with_U=True):
        rho, phi, z, _ = self._cyl(P)
        # on the axis J_m(k rho)/rho -> k/2 (m = 1): evaluate J at the floored rho
        # too, or the m = 1 horizontal field is lost exactly at rho = 0
        rho = np.maximum(rho, 1e-7)
        rs = rho[:, None]
        cp, sp = np.cos(phi)[:, None], np.sin(phi)[:, None]
        cU, cg = [], []
        for m in range(self.m_max):  # vectorized over n; columns: cos block, then sin block
            k = self.k[m][None, :]
            x = rho[:, None] * k
            e = np.exp(-z[:, None] * k)
            J = jv(m, x) * e
            dJ = jvp(m, x) * e
            c, s = np.cos(m * phi)[:, None], np.sin(m * phi)[:, None]
            for tc, ts in ((c, s), (s, -c))[: 1 if m == 0 else 2]:
                if with_U:
                    cU.append(J * tc)
                gr = k * dJ * tc
                gp = -(m / rs) * J * ts
                cg.append(np.stack([gr * cp - gp * sp, gr * sp + gp * cp, -k * J * tc], axis=1))
        Bg = np.einsum("ij,njk->nik", self.enu.E, np.concatenate(cg, axis=2))  # ENU -> body
        return (np.concatenate(cU, axis=1) if with_U else None), Bg

    def design(self, P):
        BU, Bg = self.basis(P)
        N = len(P)
        A = np.empty((4 * N, BU.shape[1]))
        A[0::4] = BU / self.R  # potential rows in acceleration units
        A[1::4], A[2::4], A[3::4] = Bg[:, 0], Bg[:, 1], Bg[:, 2]
        return A

    @staticmethod
    def rhs(dU, dg, R):
        b = np.empty(4 * len(dU))
        b[0::4] = dU / R
        b[1::4], b[2::4], b[3::4] = dg[:, 0], dg[:, 1], dg[:, 2]
        return b

    def svd(self, P):
        A = self.design(P)
        s = np.linalg.norm(A, axis=0)
        s[s == 0] = 1.0
        U, sv, Vt = np.linalg.svd(A / s, full_matrices=False)
        return dict(U=U, sv=sv, Vt=Vt, s=s)

    def solve(self, dec, b, cond):
        keep = dec["sv"] > cond * dec["sv"][0]
        c = dec["Vt"][keep].T @ ((dec["U"][:, keep].T @ b) / dec["sv"][keep])
        self.c = c / dec["s"]
        self.n_kept = int(keep.sum())
        return self

    def inside_weight(self, P, taper=0.08):
        """1 inside, smoothstep to 0 across the outer `taper` fraction (radius and top)."""
        rho, _, z, q = self._cyl(P)
        u = np.clip((1.0 - rho / self.R) / taper, 0, 1)
        v = np.clip((self.ztop - q[:, 2]) / (taper * self.ztop), 0, 1)
        s = lambda t: t * t * (3 - 2 * t)  # noqa: E731
        return s(u) * s(v) * (z >= 0)

    def dacc(self, P):
        w = self.inside_weight(P)
        out = np.zeros((len(P), 3))
        if not np.any(w > 0):
            return out
        sel = w > 0
        _, Bg = self.basis(P[sel], with_U=False)
        out[sel] = (Bg @ self.c) * w[sel, None]
        return out


def vacuum_points(body, enu, hm, R, ztop, n, seed, clear=CLEAR):
    """Uniform per unit volume over the vacuum part of the cylinder (rejection on the height map)."""
    rng = np.random.default_rng(seed)
    g, H = hm
    hi = RegularGridInterpolator((g, g), H)
    zlo = float(H[np.hypot(*np.meshgrid(g, g, indexing="ij")) <= R + 4].min())
    out = []
    while sum(len(o) for o in out) < n:
        M = 4 * n
        r = R * np.sqrt(rng.uniform(0, 1, M))
        ph = rng.uniform(0, 2 * np.pi, M)
        q = np.column_stack([r * np.cos(ph), r * np.sin(ph), rng.uniform(zlo, ztop, M)])
        ok = q[:, 2] >= hi(q[:, :2]) + clear
        out.append(q[ok])
    Q = np.concatenate(out)[:n]
    return enu.to_body(Q), Q


def build_patch(body, sh, enu, hm, R, ztop, L_ref, label, verbose=True):
    """Fit, select (alpha, m_max, k_max R*, cond) on held-out points, test on a third set."""
    g, H = hm
    zb = float(H[np.hypot(*np.meshgrid(g, g, indexing="ij")) <= R + 4].min()) - 1.0
    sets = {}
    for name, n, seed in (("fit", N_FIT, 11), ("sel", N_SEL, 12), ("test", N_TEST, 13)):
        P, Q = vacuum_points(body, enu, hm, R, ztop, n, seed)
        U, gp = body.field(P)
        Ur = sh.pot_by_degree(P, L_ref).sum(0)
        gr = sh.acc(P, L_ref)
        sets[name] = dict(P=P, Q=Q, U=U, g=gp, dU=U - Ur, dg=gp - gr)
    best = None
    for alpha in CH_ALPHAS:
        for m_max in CH_MMAX:
            for kR in CH_KR:
                n_max = n_for_kR(m_max, alpha, kR)
                pt = CHPatch(enu, R, zb, ztop, alpha, m_max, n_max, L_ref)
                dec = pt.svd(sets["fit"]["P"])
                b = CHPatch.rhs(sets["fit"]["dU"], sets["fit"]["dg"], R)
                _, Bs = pt.basis(sets["sel"]["P"], with_U=False)
                for cond in CH_CONDS:
                    pt.solve(dec, b, cond)
                    e = np.linalg.norm(Bs @ pt.c - sets["sel"]["dg"], axis=1)
                    score = float(np.sqrt(np.mean(e**2)) / np.sqrt(np.mean(np.sum(sets["sel"]["g"] ** 2, 1))))
                    if best is None or score < best[0]:
                        best = (score, alpha, m_max, kR, n_max, cond, pt.n_kept)
    score, alpha, m_max, kR, n_max, cond, _ = best
    pt = CHPatch(enu, R, zb, ztop, alpha, m_max, n_max, L_ref)
    pt.solve(pt.svd(sets["fit"]["P"]), CHPatch.rhs(sets["fit"]["dU"], sets["fit"]["dg"], R), cond)
    T = sets["test"]
    _, Bt = pt.basis(T["P"], with_U=False)
    rel = np.linalg.norm(Bt @ pt.c - T["dg"], axis=1) / np.linalg.norm(T["g"], axis=1)
    rel_ref = np.linalg.norm(T["dg"], axis=1) / np.linalg.norm(T["g"], axis=1)
    info = dict(
        label=label,
        alpha=alpha,
        m_max=m_max,
        n_max=n_max,
        kR=kR,
        cond=cond,
        n_coef=pt.n_coef,
        n_kept=pt.n_kept,
        zb=zb,
        sel_score=score,
        test_med=float(np.median(rel)),
        test_p95=float(np.percentile(rel, 95)),
        test_max=float(rel.max()),
        ref_med=float(np.median(rel_ref)),
        ref_max=float(rel_ref.max()),
    )
    return pt, info, sets["test"]


class Model:
    """Acceleration model: SH(L) [+ CH patches] or the polyhedron; optional GM scale."""

    def __init__(self, name, body, sh=None, L=None, patches=(), scale=1.0):
        self.name, self.body, self.sh, self.L, self.patches, self.scale = name, body, sh, L, patches, scale

    def acc(self, P):
        P = np.atleast_2d(P)
        if self.sh is None:
            return self.scale * self.body.acc(P)
        a = self.sh.acc(P, self.L)
        for pt in self.patches:
            a = a + pt.dacc(P)
        return self.scale * a


def rot_frame_acc(a, r, v):
    w = OMEGA
    return a - 2.0 * np.cross(w, v) - np.cross(w, np.cross(w, r))


# ═══════════════════════════════════════════════════════════════════════════
# 4 — ejecta curtain (K26 Sec. 2.5, 3.3, Figs. 14 and 26)
# ═══════════════════════════════════════════════════════════════════════════
def curtain_initial(enu, hm):
    r = R_CR * np.geomspace(CURTAIN_RMIN, 1.0, CURTAIN_NR)
    v = C2 * np.sqrt(G_LOC * R_CR) * (r / R_CR) ** (-1.0 / MU)  # Eq. (6)
    th = np.radians(TH1 + TH2 * (1 - r / R_CR) ** 2)  # Eq. (25)
    t_ej = T_CR * (r / R_CR) ** ((1 + MU) / MU)  # Eq. (5)
    t_ej = np.round(t_ej / CURTAIN_DT) * CURTAIN_DT
    g, H = hm
    hi = RegularGridInterpolator((g, g), H)
    X0, meta = [], []
    for az in CURTAIN_AZ:
        a = np.radians(az)
        d = np.array([np.sin(a), np.cos(a), 0.0])
        q = r[:, None] * d[None, :]
        q[:, 2] = hi(q[:, :2]) + 0.05
        u = np.column_stack([np.cos(th) * d[0], np.cos(th) * d[1], np.sin(th)]) * v[:, None]
        X0.append(np.hstack([enu.to_body(q), enu.vec_to_body(u)]))
        meta.append(np.column_stack([np.full_like(r, az), r, v, np.degrees(th), t_ej]))
    return np.vstack(X0), np.vstack(meta)


def propagate_curtain(model, X0, t_ej, enu, hm, analytic=False):
    """Fixed-step RK4, rotating frame; a particle stops when it drops below the terrain."""
    g, H = hm
    hi = RegularGridInterpolator((g, g), H, bounds_error=False, fill_value=-1e9)
    nstep = int(round(CURTAIN_TEND / CURTAIN_DT))
    X = X0.copy()
    landed = np.zeros(len(X), bool)
    snaps = {}
    if analytic:  # K26 Fig. 26: uniform g along the local vertical, no rotation
        Q0 = enu.to_enu(X0[:, :3])
        W0 = X0[:, 3:] @ enu.E
        for t in CURTAIN_SNAP + tuple(np.round(T_CR * np.array([0.1, 0.5, 1.0, 1.5, 2.0]))):
            tau = np.maximum(t - t_ej, 0.0)
            Q = Q0 + W0 * tau[:, None]
            Q[:, 2] -= 0.5 * G_LOC * tau**2
            gone = Q[:, 2] < hi(Q[:, :2]) - 1e-6
            snaps[float(t)] = (Q, (t_ej <= t) & ~gone)
        return snaps

    def f(Y):
        r, v = Y[:, :3], Y[:, 3:]
        return np.hstack([v, rot_frame_acc(model.acc(r), r, v)])

    want = set(float(t) for t in CURTAIN_SNAP) | set(float(np.round(T_CR * s)) for s in (0.1, 0.5, 1.0, 1.5, 2.0))
    h = CURTAIN_DT
    for k in range(nstep):
        t = k * h
        act = (t_ej <= t + 1e-9) & ~landed
        if act.any():
            Y = X[act]
            k1 = f(Y)
            k2 = f(Y + 0.5 * h * k1)
            k3 = f(Y + 0.5 * h * k2)
            k4 = f(Y + h * k3)
            Yn = Y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            Q = enu.to_enu(Yn[:, :3])
            down = (Q[:, 2] < hi(Q[:, :2])) & (t + h - t_ej[act] > 2.0)
            idx = np.where(act)[0]
            Yn[down] = Y[down]
            X[act] = Yn
            landed[idx[down]] = True
        tn = round((k + 1) * h, 6)
        if tn in want:
            snaps[tn] = (enu.to_enu(X[:, :3]), (t_ej <= tn) & ~landed)
    return snaps


def curtain_profile(Q, alive, meta, az, zlev):
    """s(z) of the curtain along azimuth az: the r-ordered polyline, first crossing of each z."""
    sel = alive & (meta[:, 0] == az)
    if sel.sum() < 2:
        return np.full(len(zlev), np.nan), None
    a = np.radians(az)
    d = np.array([np.sin(a), np.cos(a), 0.0])
    order = np.argsort(-meta[sel, 1])  # outer (low, slow) -> inner (high, fast)
    s = (Q[sel] @ d)[order]
    z = Q[sel, 2][order]
    out = np.full(len(zlev), np.nan)
    for j, zl in enumerate(zlev):
        for i in range(len(z) - 1):
            if (z[i] - zl) * (z[i + 1] - zl) <= 0 and z[i] != z[i + 1]:
                w = (zl - z[i]) / (z[i + 1] - z[i])
                out[j] = s[i] + w * (s[i + 1] - s[i])
                break
    return out, (s, z)


# ═══════════════════════════════════════════════════════════════════════════
# 5 — boulders (K26 Sec. 5)
# ═══════════════════════════════════════════════════════════════════════════
def boulder_state(enu, launch_body, v, th, az):
    a, t = np.radians(az), np.radians(th)
    u = v * np.array([np.cos(t) * np.sin(a), np.cos(t) * np.cos(a), np.sin(t)])
    return np.concatenate([launch_body, enu.vec_to_body(u)[0]])


def fly(model, body, y0, t_max=8 * 3600.0, chunk=1200.0, rtol=1e-10):
    """Integrate to the first surface contact (inside test on a 1 s grid, then bisection)."""

    def rhs(t, y):
        r, v = y[:3], y[3:]
        a = model.acc(r[None, :])[0]
        return np.concatenate([v, rot_frame_acc(a, r, v)])

    atol = np.array([1e-6] * 3 + [1e-10] * 3)
    t0, y, path = 0.0, np.asarray(y0, float), []
    while t0 < t_max:
        sol = solve_ivp(rhs, (t0, t0 + chunk), y, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
        ts = np.arange(t0 + 1.0, t0 + chunk + 1e-9, 1.0)
        R = sol.sol(ts)[:3].T
        path.append(R[::20])
        near = np.where((np.linalg.norm(R, axis=1) < body.RB + 1.0) & (ts > 10.0))[0]
        hit = None
        if len(near):
            ins = body.tm.contains(R[near])
            if ins.any():
                hit = near[int(np.argmax(ins))]
        if hit is not None:
            lo, hi_ = ts[hit] - 1.0, ts[hit]
            for _ in range(30):
                mid = 0.5 * (lo + hi_)
                if body.tm.contains(sol.sol(mid)[:3][None])[0]:
                    hi_ = mid
                else:
                    lo = mid
            yl = sol.sol(lo)
            return dict(t=lo, y=yl, path=np.vstack(path))
        t0, y = sol.t[-1], sol.y[:, -1]
    return dict(t=np.nan, y=y, path=np.vstack(path))


def landing_summary(body, res):
    r, v = res["y"][:3], res["y"][3:]
    n, nf = body.mean_normal(r, 15.0)  # local plane, not one 12 m facet
    if nf == 0:
        _, _, tri = body.tm.nearest.on_surface(r[None])
        n = body.tm.face_normals[tri[0]]
    ang = np.degrees(np.arcsin(abs(v @ n) / np.linalg.norm(v)))
    lat, lon = unit_to_latlon(r)
    return dict(t_h=res["t"] / 3600.0, v=np.linalg.norm(v), ang=ang, lat=lat[0], lon=lon[0], r=r)


# ═══════════════════════════════════════════════════════════════════════════
# 6 — figures
# ═══════════════════════════════════════════════════════════════════════════
def _save(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    p = os.path.join(OUTDIR, PREFIX + name + ".pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ═══════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    t_start = time.time()
    body = Body()
    print(SEP)
    print("RYUGU / SCI — Kikuchi et al. (2026) re-examined with polyhedron, SH and CH")
    print(SEP)
    print(f"shape SFM 49k: {len(body.F)} facets, V = {body.volume / 1e9:.4f} km^3, rho = {body.rho:.1f} kg/m^3 (GM = {GM})")
    print(f"R_B = {body.RB:.1f} m  (K26: 528.5 m on its own shape)")

    p_imp, _ = body.surface_point(SCI_LAT, SCI_LON)
    up, nf = body.mean_normal(p_imp, 20.0)
    enu = ENU(p_imp, up)
    r_imp = np.linalg.norm(p_imp)
    radial = p_imp / r_imp
    print(
        f"SCI point: r = {r_imp:.1f} m = {r_imp / body.RB:.3f} R_B ({body.RB - r_imp:.1f} m inside the Brillouin sphere); "
        f"local vertical from {nf} facets, {np.degrees(np.arccos(up @ radial)):.1f} deg off radial"
    )

    hm = cached("heightmap", dict(lat=SCI_LAT, lon=SCI_LON), lambda: height_map(body, enu))
    terrain = RegularGridInterpolator((hm[0], hm[0]), hm[1])
    h0 = float(terrain([[0.0, 0.0]])[0])

    C, S = cached("sh", dict(L=SH_LMAX, Lq=SH_LQ, r0=SH_R0_FAC), lambda: sh_coefficients(body))
    sh = SH(C, S, body.RB)
    # check the SH model outside the Brillouin sphere
    chk = np.random.default_rng(5).normal(size=(400, 3))
    chk = 1.3 * body.RB * chk / np.linalg.norm(chk, axis=1)[:, None]
    gchk = body.acc(chk)
    e40 = np.linalg.norm(sh.acc(chk, SH_LMAX) - gchk, axis=1) / np.linalg.norm(gchk, axis=1)
    print(f"SH check: C00 = {C[0, 0]:.8f}; SH-{SH_LMAX} vs polyhedron at 1.3 R_B: max rel. error {e40.max():.1e}")

    # ── E1: K26 Fig. 25 ────────────────────────────────────────────────────
    print("\n" + SEP + "\nE1  SH error on and outside the Brillouin sphere (K26 Fig. 25, Appendix)\n" + SEP)

    def e1():
        lat = np.arange(-89.0, 89.1, 2.0)
        lon = np.arange(0.0, 360.0, 2.0)
        LA, LO = np.meshgrid(lat, lon, indexing="ij")
        u = np.column_stack([latlon_to_unit(a, b) for a, b in zip(LA.ravel(), LO.ravel())]).T
        out = dict(lat=lat, lon=lon)
        for rr in (body.RB, 600.0, 700.0, 800.0):
            P = rr * u
            gp = body.acc(P)
            ad = sh.acc_by_degree(P, 8)
            out[rr] = dict(
                e4=np.linalg.norm(ad[:5].sum(0) - gp, axis=1).reshape(LA.shape) / np.linalg.norm(gp, axis=1).reshape(LA.shape),
                e8=np.linalg.norm(ad.sum(0) - gp, axis=1).reshape(LA.shape) / np.linalg.norm(gp, axis=1).reshape(LA.shape),
            )
        Ps = body.RB * latlon_to_unit(SCI_LAT, SCI_LON)[None]
        gs = body.acc(Ps)
        out["sci4"] = float(np.linalg.norm(sh.acc(Ps, 4) - gs) / np.linalg.norm(gs))
        out["sci8"] = float(np.linalg.norm(sh.acc(Ps, 8) - gs) / np.linalg.norm(gs))
        return out

    E1 = cached("e1", dict(L=SH_LMAX), e1)
    print(f"{'radius':>12} | {'SH-4 max':>9} {'SH-4 med':>9} | {'SH-8 max':>9} {'SH-8 med':>9} | K26")
    k26 = {body.RB: "SH-4 up to ~8 %, a few % at SCI", 600.0: "SH-8 < 0.9 %", 700.0: "SH-8 < 0.2 %", 800.0: "SH-8 < 0.05 %"}
    for rr in (body.RB, 600.0, 700.0, 800.0):
        d = E1[rr]
        print(
            f"{rr:10.1f} m | {100 * d['e4'].max():8.2f}% {100 * np.median(d['e4']):8.2f}% | "
            f"{100 * d['e8'].max():8.3f}% {100 * np.median(d['e8']):8.3f}% | {k26[rr]}"
        )
    print(f"on R_B above the SCI point: SH-4 {100 * E1['sci4']:.2f} %, SH-8 {100 * E1['sci8']:.2f} %")

    # ── CH patch over the crater ───────────────────────────────────────────
    print("\n" + SEP + "\nCH patch over the SCI crater (residual of the paper's SH-4)\n" + SEP)
    patch, pinfo, test = cached(
        "patch_sci",
        dict(R=CYL_R, top=CYL_TOP, L=SH_CURTAIN, a=CH_ALPHAS, m=CH_MMAX, k=CH_KR, c=CH_CONDS, n=(N_FIT, N_SEL, N_TEST)),
        lambda: build_patch(body, sh, enu, hm, CYL_R, CYL_TOP, SH_CURTAIN, "SCI"),
    )
    print(
        f"cylinder R* = {CYL_R:.0f} m, base z = {pinfo['zb']:.1f} m, top z = {CYL_TOP:.0f} m (ENU), clearance {CLEAR} m\n"
        f"selected on held-out points: alpha = {pinfo['alpha']}, m < {pinfo['m_max']}, n <= {pinfo['n_max']} "
        f"(k_max R* >= {pinfo['kR']:.0f}), cond = {pinfo['cond']:.0e}: {pinfo['n_kept']} of {pinfo['n_coef']} directions kept\n"
        f"test set ({N_TEST} vacuum points): |g_model - g_poly| / |g_poly|\n"
        f"   SH-4 alone : median {100 * pinfo['ref_med']:.3f} %   max {100 * pinfo['ref_max']:.3f} %\n"
        f"   SH-4 + CH  : median {100 * pinfo['test_med']:.4f} %   p95 {100 * pinfo['test_p95']:.4f} %   max {100 * pinfo['test_max']:.4f} %"
    )

    # ── E2: error vs degree below the Brillouin sphere ─────────────────────
    print("\n" + SEP + "\nE2  Acceleration error vs SH degree inside the curtain volume (below R_B)\n" + SEP)

    def e2():
        P = test["P"]
        gp = test["g"]
        ad = sh.acc_by_degree(P, SH_LMAX)
        cum = np.cumsum(ad, axis=0)
        err = np.linalg.norm(cum - gp[None], axis=2) / np.linalg.norm(gp, axis=1)[None]
        # along the local vertical through the impact point
        hz = np.geomspace(0.5, CYL_TOP, 60)
        Pv = enu.to_body(np.column_stack([np.zeros_like(hz), np.zeros_like(hz), hz + h0]))
        gv = body.acc(Pv)
        cv = np.cumsum(sh.acc_by_degree(Pv, SH_LMAX), axis=0)
        ev_ = np.linalg.norm(cv - gv[None], axis=2) / np.linalg.norm(gv, axis=1)[None]
        ech = np.linalg.norm(cv[SH_CURTAIN] + patch.dacc(Pv) - gv, axis=1) / np.linalg.norm(gv, axis=1)
        # higher-order share at the impact point (K26 Fig. 6: ~20 % of point mass)
        P0 = enu.to_body(np.array([[0.0, 0.0, h0 + 0.5]]))
        g0 = body.acc(P0)[0]
        gpm = -GM * P0[0] / np.linalg.norm(P0[0]) ** 3
        return dict(err=err, hz=hz, ev=ev_, ech=ech, rB=np.linalg.norm(P, axis=1) / body.RB, ho=np.linalg.norm(g0 - gpm) / np.linalg.norm(gpm))

    E2 = cached("e2", dict(L=SH_LMAX, p=pinfo["n_kept"], a=pinfo["alpha"]), e2)
    err = E2["err"]
    rel_ch = None
    _, Bt = patch.basis(test["P"], with_U=False)
    rel_ch = np.linalg.norm(Bt @ patch.c - test["dg"], axis=1) / np.linalg.norm(test["g"], axis=1)
    print(
        f"curtain volume: {len(test['P'])} points, r/R_B in [{E2['rB'].min():.3f}, {E2['rB'].max():.3f}], "
        f"{100 * np.mean(E2['rB'] < 1):.0f} % inside the Brillouin sphere"
    )
    print(f"{'model':>10} {'coeffs':>7} | {'median':>9} {'p95':>9} {'max':>9}")
    for L in (2, 4, 6, 8, 10, 12, 16, 20, 24, 30, 35, 40):
        e = err[L]
        print(f"{'SH-' + str(L):>10} {(L + 1) ** 2:7d} | {100 * np.median(e):8.3f}% {100 * np.percentile(e, 95):8.3f}% {100 * e.max():8.3f}%")
    nco = (SH_CURTAIN + 1) ** 2 + pinfo["n_coef"]
    print(f"{'SH-4+CH':>10} {nco:7d} | {100 * np.median(rel_ch):8.4f}% {100 * np.percentile(rel_ch, 95):8.4f}% {100 * rel_ch.max():8.4f}%")
    Lbest_med = int(np.argmin(np.median(err, axis=1)))
    Lbest_max = int(np.argmin(err.max(axis=1)))
    print(
        f"best SH degree: {Lbest_med} by median ({100 * np.median(err[Lbest_med]):.3f} %), "
        f"{Lbest_max} by max ({100 * err[Lbest_max].max():.3f} %) — beyond that the series stops improving"
    )
    print(f"higher-order share at the impact point |g - g_PM|/|g_PM| = {100 * E2['ho']:.1f} %  (K26 Fig. 6: ~20 %)")

    # ── E3: net acceleration and dynamic slope at the impact point ─────────
    print("\n" + SEP + "\nE3  Net acceleration and dynamic slope at the impact point (K26 Fig. 26a)\n" + SEP)
    P0 = enu.to_body(np.array([[0.0, 0.0, h0 + 0.5]]))
    models_e3 = dict(
        poly=Model("poly", body),
        sh4=Model("SH-4", body, sh, 4),
        sh8=Model("SH-8", body, sh, 8),
        ch=Model("SH-4+CH", body, sh, 4, [patch]),
    )
    print(f"{'model':>10} | {'|a_net| [1e-4 m/s2]':>20} {'slope [deg]':>12} {'tilt dir [deg from N]':>22}")
    for k, m in models_e3.items():
        a = m.acc(P0)[0] - np.cross(OMEGA, np.cross(OMEGA, P0[0]))
        q = a @ enu.E
        slope = np.degrees(np.arccos(-q[2] / np.linalg.norm(q)))
        print(f"{m.name:>10} | {np.linalg.norm(a) / 1e-4:20.4f} {slope:12.2f} {np.degrees(np.arctan2(q[0], q[1])) % 360:22.1f}")
    print(f"K26: |a_net| = 1.18e-4 m/s^2, dynamic slope ~20 deg, horizontal component northward")

    # ── E4: ejecta curtain ─────────────────────────────────────────────────
    print("\n" + SEP + "\nE4  Ejecta curtain (K26 Figs. 14, 26b,c): T = %.0f s, snapshots %s s\n" % (T_CR, CURTAIN_SNAP) + SEP)
    X0, meta = curtain_initial(enu, hm)
    cmods = dict(
        poly=Model("polyhedron", body),
        sh4=Model("SH-4 (K26)", body, sh, 4),
        sh8=Model("SH-8", body, sh, 8),
        ch=Model("SH-4+CH", body, sh, 4, [patch]),
    )
    cur = {}
    for k, m in cmods.items():
        cur[k] = cached(
            f"curtain_{k}",
            dict(az=CURTAIN_AZ, nr=CURTAIN_NR, rmin=CURTAIN_RMIN, dt=CURTAIN_DT, te=CURTAIN_TEND, p=pinfo["n_kept"] if k == "ch" else 0),
            lambda m=m: propagate_curtain(m, X0, meta[:, 4], enu, hm),
        )
    cur["cg"] = propagate_curtain(None, X0, meta[:, 4], enu, hm, analytic=True)
    names = dict(poly="polyhedron", sh4="SH-4 (K26)", sh8="SH-8", ch="SH-4+CH", cg="const. g")
    E4 = {}
    print("horizontal offset of the curtain from the polyhedron curtain, over z = 5-50 m: max |ds| [m] (DCAM3 px)")
    print(f"{'model':>12} | " + " | ".join(f"{az:5.0f} deg @ {t:3.0f} s" for t in CURTAIN_SNAP for az in CURTAIN_AZ))
    for k in ("sh4", "sh8", "ch", "cg"):
        row = []
        for t in CURTAIN_SNAP:
            for az in CURTAIN_AZ:
                s_ref, _ = curtain_profile(*cur["poly"][t], meta, az, Z_LEVELS)
                s_m, _ = curtain_profile(*cur[k][t], meta, az, Z_LEVELS)
                ds = s_m - s_ref
                mx = np.nanmax(np.abs(ds)) if np.isfinite(ds).any() else np.nan
                E4[(k, t, az)] = ds
                row.append(f"{mx:7.3f} ({mx / GSD:4.2f})")
        print(f"{names[k]:>12} | " + " | ".join(f"{r:>16}" for r in row))
    # particle-level error for particles in the <50 m curtain at 497 s
    t = CURTAIN_SNAP[-1]
    Qp, al = cur["poly"][t]
    band = al & (Qp[:, 2] < 50.0)
    print(f"\nparticle position error at {t:.0f} s for the {band.sum()} particles of the <50 m curtain [m]:")
    for k in ("sh4", "sh8", "ch", "cg"):
        d = np.linalg.norm(cur[k][t][0][band] - Qp[band], axis=1)
        print(f"{names[k]:>12}: median {np.median(d):7.3f}   max {d.max():7.3f}")
    print(f"DCAM3 GSD at the curtain epochs: {GSD:.2f} m/px; K26 curtain fit RMS 2.2 px = {2.2 * GSD:.1f} m")

    # ── E5: boulders ───────────────────────────────────────────────────────
    print("\n" + SEP + "\nE5  Boulders 1 and 2: re-impact (K26 Sec. 5.4, Table 4, Fig. 24)\n" + SEP)
    launch = enu.to_body(np.array([[0.0, 0.0, h0 + 0.3]]))[0]
    bm = dict(poly=Model("polyhedron", body), sh8=Model("SH-8 (K26)", body, sh, 8), sh4=Model("SH-4", body, sh, 4))
    B = {}
    for b, d in BOULDERS.items():
        y0 = boulder_state(enu, launch, d["v"], d["th"], d["az"])
        for k, m in bm.items():
            B[(b, k)] = cached(f"boulder{b}_{k}", dict(b=d, lift=0.3), lambda m=m, y0=y0: fly(m, body, y0))
        for sgn in (-1, 1):
            mm = Model("SH-8 GM", body, sh, 8, scale=(GM + sgn * GM_SIG) / GM)
            B[(b, f"gm{sgn:+d}")] = cached(f"boulder{b}_gm{sgn:+d}", dict(b=d, lift=0.3), lambda mm=mm, y0=y0: fly(mm, body, y0))
    # CH patches: launch site (as E4, but residual of SH-8) and the SH-8-predicted landing site
    bpatches = {}
    for b in BOULDERS:
        land = landing_summary(body, B[(b, "sh8")])
        pl, _ = body.surface_point(land["lat"], land["lon"])
        upl, _ = body.mean_normal(pl, 20.0)
        enl = ENU(pl, upl)
        hml = cached(f"heightmap_land{b}", dict(lat=round(land["lat"], 3), lon=round(land["lon"], 3)), lambda enl=enl: height_map(body, enl))
        bpatches[b] = cached(
            f"patch_land{b}",
            dict(R=BOULDER_PATCH_R, top=BOULDER_PATCH_TOP, L=SH_BOULDER, lat=round(land["lat"], 3), lon=round(land["lon"], 3)),
            lambda enl=enl, hml=hml: build_patch(body, sh, enl, hml, BOULDER_PATCH_R, BOULDER_PATCH_TOP, SH_BOULDER, f"land{b}"),
        )
    p_launch, i_launch, _ = cached(
        "patch_sci8", dict(R=CYL_R, top=CYL_TOP, L=SH_BOULDER), lambda: build_patch(body, sh, enu, hm, CYL_R, CYL_TOP, SH_BOULDER, "SCI8")
    )
    for b, d in BOULDERS.items():
        y0 = boulder_state(enu, launch, d["v"], d["th"], d["az"])
        pl, il, _ = bpatches[b]
        m = Model("SH-8+CH", body, sh, 8, [p_launch, pl])
        B[(b, "ch")] = cached(f"boulder{b}_ch", dict(b=d, lift=0.3, n1=i_launch["n_kept"], n2=il["n_kept"]), lambda m=m, y0=y0: fly(m, body, y0))
        print(
            f"Boulder {b} landing patch: test median {100 * il['test_med']:.4f} %, max {100 * il['test_max']:.3f} % "
            f"(SH-8 alone: median {100 * il['ref_med']:.3f} %, max {100 * il['ref_max']:.3f} %)"
        )
    print(
        f"launch patch (SH-8 residual): test median {100 * i_launch['test_med']:.4f} %, max {100 * i_launch['test_max']:.3f} % "
        f"(SH-8 alone: median {100 * i_launch['ref_med']:.3f} %, max {100 * i_launch['ref_max']:.3f} %)"
    )

    # launch-state + GM Monte Carlo with SH-8 (K26's own dispersion), for scale
    def mc(b):
        d = BOULDERS[b]
        rng = np.random.default_rng(100 + b)
        out = []
        for _ in range(N_MC):
            v = d["v"] + rng.normal() * d["dv"] / 1.96
            th = d["th"] + rng.normal() * d["dth"] / 1.96
            az = d["az"] + rng.normal() * d["daz"] / 1.96
            sc = (GM + rng.normal() * GM_SIG) / GM
            res = fly(Model("mc", body, sh, 8, scale=sc), body, boulder_state(enu, launch, v, th, az), rtol=1e-9)
            out.append(landing_summary(body, res))
        return out

    MC = {b: cached(f"mc{b}", dict(b=BOULDERS[b], n=N_MC, lift=0.3), lambda b=b: mc(b)) for b in BOULDERS}

    order = ("poly", "sh8", "sh4", "ch", "gm-1", "gm+1")
    lab = dict(poly="polyhedron", sh8="SH-8 (K26)", sh4="SH-4", ch="SH-8+CH", **{"gm-1": "SH-8, GM-1sig", "gm+1": "SH-8, GM+1sig"})
    for b in BOULDERS:
        print(f"\nBoulder {b}:  K26 Table 4 (5-95 %): flight {K26_TABLE4[b][0]} h, impact {K26_TABLE4[b][1]} cm/s, angle {K26_TABLE4[b][2]} deg")
        truth = landing_summary(body, B[(b, "poly")])
        print(f"{'model':>16} | {'flight [h]':>10} {'v_imp [cm/s]':>12} {'angle [deg]':>11} {'lat':>7} {'lon':>7} | {'|dr| to poly [m]':>16}")
        for k in order:
            s = landing_summary(body, B[(b, k)])
            print(
                f"{lab[k]:>16} | {s['t_h']:10.3f} {100 * s['v']:12.2f} {s['ang']:11.1f} {s['lat']:7.2f} {s['lon']:7.2f} | "
                f"{np.linalg.norm(s['r'] - truth['r']):16.2f}"
            )
        R = np.array([s["r"] for s in MC[b]])
        c = R.mean(0)
        lt = np.array([s["t_h"] for s in MC[b]])
        dd = np.linalg.norm(R - c, axis=1)
        print(
            f"{'MC (K26 inputs)':>16} | {np.percentile(lt, 5):4.2f}-{np.percentile(lt, 95):4.2f} h; landing scatter about the mean: "
            f"median {np.median(dd):.1f} m, 90 % {np.percentile(dd, 90):.1f} m (N = {N_MC})"
        )
    sec_p, _ = body.surface_point(*SECONDARY)
    for b in BOULDERS:
        s = landing_summary(body, B[(b, "poly")])
        print(f"Boulder {b} polyhedron landing is {np.linalg.norm(s['r'] - sec_p):.1f} m from the Region-A secondary crater (K26 Sec. 5.5)")

    # ═══════════════════════════════════════════════════════════════════════
    # figures
    # ═══════════════════════════════════════════════════════════════════════
    files = []
    # fig1: K26 Fig. 25 reproduction
    fig, ax = plt.subplots(figsize=(FIG.TXT_W, 3.68))
    d = E1[body.RB]["e4"]
    im = ax.pcolormesh(E1["lon"], E1["lat"], 100 * d, cmap="viridis_r", shading="auto", rasterized=True)
    ax.plot(SCI_LON, SCI_LAT, "x", color="w", ms=9, mew=2.2)
    ax.plot(SCI_LON, SCI_LAT, "x", color=OKABE["ch"], ms=8, mew=1.4)
    ax.annotate("SCI", (SCI_LON, SCI_LAT), xytext=(6, 6), textcoords="offset points", color=OKABE["ch"])
    ax.set(xlabel="Longitude [deg]", ylabel="Latitude [deg]", xlim=(0, 360), ylim=(-90, 90), xticks=range(0, 361, 60), yticks=range(-90, 91, 45))
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.035)
    cb.set_label("SH-4 Acceleration Error [%]")
    files.append(_save(fig, "fig1_sh4_brillouin"))

    # fig2: error vs degree, and vs altitude
    fig, ax = plt.subplots(figsize=(FIG.TXT_W, 4.77))
    Ls = np.arange(0, SH_LMAX + 1)
    ax.semilogy(Ls, 100 * np.median(err, axis=1), "-", color=OKABE["sh4"], lw=1.8, label="SH-$N$, Median")
    ax.semilogy(Ls, 100 * err.max(axis=1), "--", color=OKABE["sh4"], lw=1.4, label="SH-$N$, max")
    ax.axhline(100 * np.median(rel_ch), color=OKABE["ch"], lw=1.8, label="SH-4 + CH, Median")
    ax.axhline(100 * rel_ch.max(), color=OKABE["ch"], lw=1.4, ls="--", label="SH-4 + CH, max")
    ax.axvline(SH_CURTAIN, color="0.6", lw=0.8, ls=":")
    ax.axvline(SH_BOULDER, color="0.6", lw=0.8, ls=":")
    ax.text(SH_CURTAIN + 0.3, ax.get_ylim()[1] * 0.5, "K26 curtain", fontsize=FIG.FS_TEXT, color="0.4", rotation=90, va="top")
    ax.text(SH_BOULDER + 0.3, ax.get_ylim()[1] * 0.5, "K26 boulders", fontsize=FIG.FS_TEXT, color="0.4", rotation=90, va="top")
    ax.set(xlabel="SH Degree $N$", ylabel=r"$|\mathbf{g}-\mathbf{g}_{\rm poly}|\,/\,|\mathbf{g}_{\rm poly}|$ [%]", xlim=(0, SH_LMAX))
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    files.append(_save(fig, "fig2_error_vs_degree"))

    fig, ax = plt.subplots(figsize=(FIG.TXT_W, 5.25))
    inpatch = E2["hz"] + h0 <= 0.92 * CYL_TOP  # above this the CH taper hands back to SH-4
    for L, c, ls in ((4, OKABE["sh4"], "-"), (8, OKABE["sh8"], "-"), (20, OKABE["green"], "--"), (SH_LMAX, OKABE["orange"], ":")):
        ax.loglog(100 * E2["ev"][L][inpatch], E2["hz"][inpatch], ls, color=c, lw=1.6, label=f"SH-{L}")
    ax.loglog(100 * E2["ech"][inpatch], E2["hz"][inpatch], "-", color=OKABE["ch"], lw=1.8, label="SH-4 + CH")
    ax.axhline(50, color="0.6", lw=0.8, ls=":")
    ax.text(ax.get_xlim()[0] * 1.3 if ax.get_xlim()[0] > 0 else 1e-4, 55, "curtain top (K26)", fontsize=FIG.FS_TEXT, color="0.4")
    ax.set(xlabel="Acceleration Error [%]", ylabel="Height Above the Impact Point [m]")
    ax.legend(frameon=False)
    files.append(_save(fig, "fig3_error_vs_height"))

    # fig4: curtain cross-sections (K26 Fig. 26b,c)
    fig, axs = plt.subplots(1, 2, figsize=(FIG.TXT_W, 2.98), sharey=True)
    yy = np.linspace(-60, 60, 241)
    terr = terrain(np.column_stack([np.zeros_like(yy), yy]))
    sty = dict(poly=(OKABE["poly"], "-", 2.2), sh4=(OKABE["sh4"], "--", 1.5), ch=(OKABE["ch"], ":", 1.8), cg=(OKABE["cg"], "-.", 1.3))
    for ax, t in zip(axs, CURTAIN_SNAP):
        ax.fill_between(yy, terr, -40, color="0.85", lw=0)
        for k, (c, ls, lw) in sty.items():
            for az in CURTAIN_AZ:
                _, prof = curtain_profile(*cur[k][t], meta, az, Z_LEVELS)
                if prof is None:
                    continue
                s, z = prof
                sgn = 1.0 if az < 90 else -1.0
                ok = z < 60
                ax.plot(sgn * s[ok], z[ok], ls, color=c, lw=lw, label=names[k] if az == CURTAIN_AZ[0] else None)
        ax.plot(0, 0, "o", color="w", mec="k", ms=5, zorder=5)
        ax.set(xlim=(-60, 60), ylim=(-15, 60), xlabel=r"$y_{\rm ENU}$ [m] (North $\rightarrow$)", title=f"{t:.0f} s")
    axs[0].set_ylabel(r"$z_{\rm ENU}$ [m]")
    axs[0].legend(frameon=False, loc="upper center")
    files.append(_save(fig, "fig4_curtain"))

    # fig5: curtain offset vs height at 497 s
    fig, ax = plt.subplots(figsize=(FIG.TXT_W, 5.01))
    t = CURTAIN_SNAP[-1]
    for k, c in (("sh4", OKABE["sh4"]), ("sh8", OKABE["sh8"]), ("ch", OKABE["ch"])):
        for az, ls in zip(CURTAIN_AZ, ("-", "--")):
            ax.plot(np.abs(E4[(k, t, az)]) / GSD, Z_LEVELS, ls, color=c, lw=1.6, label=f"{names[k]}, {'north' if az < 90 else 'south'}")
    ax.axvline(1.0, color="0.5", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set(xlabel=f"curtain offset from polyhedron at {t:.0f} s [DCAM3 px]", ylabel=r"$z_{\rm ENU}$ [m]")
    ax.legend(frameon=False)
    files.append(_save(fig, "fig5_curtain_offset"))

    # fig6: boulder landing map in the landing-site ENU frame of boulder 1 (polyhedron)
    fig, axs = plt.subplots(1, len(BOULDERS), figsize=(FIG.TXT_W, 3.58))
    for ax, b in zip(np.atleast_1d(axs), BOULDERS):
        tr = landing_summary(body, B[(b, "poly")])
        upl, _ = body.mean_normal(tr["r"], 20.0)
        el = ENU(tr["r"], upl)
        R = el.to_enu(np.array([s["r"] for s in MC[b]]))
        ax.scatter(R[:, 0], R[:, 1], s=8, color="0.75", lw=0, label="MC, K26 Inputs")
        for k, c, mk in (
            ("poly", OKABE["poly"], "o"),
            ("sh8", OKABE["sh8"], "s"),
            ("sh4", OKABE["sh4"], "D"),
            ("ch", OKABE["ch"], "^"),
            ("gm-1", OKABE["green"], "<"),
            ("gm+1", OKABE["green"], ">"),
        ):
            q = el.to_enu(B[(b, k)]["y"][:3])[0]
            pth = el.to_enu(B[(b, k)]["path"])
            if k in ("poly", "sh8", "ch"):
                near = np.linalg.norm(pth[:, :2], axis=1) < 150
                ax.plot(pth[near, 0], pth[near, 1], "-", color=c, lw=0.8, alpha=0.7)
            ax.plot(q[0], q[1], mk, color=c, ms=7, mfc="none" if k.startswith("gm") else c, mew=1.4, label=lab[k])
        sq = el.to_enu(sec_p)[0]
        ax.plot(sq[0], sq[1], "*", color=OKABE["accent"], ms=11, label="Region A (K26)")
        ax.set(xlabel="East [m]", ylabel="North [m]", title=f"Boulder {b}", aspect="equal", xlim=(-160, 160), ylim=(-160, 160))
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    files.append(_save(fig, "fig6_boulder_landing"))

    print("\nfigures:\n  " + "\n  ".join(os.path.relpath(f, HERE) for f in files))
    print(f"total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
