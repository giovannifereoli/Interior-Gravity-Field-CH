"""
Part 2 — A NETWORK of cylindrical harmonics for ARBITRARY interior mascons
==========================================================================
Author: Giovanni Fereoli / experiment build

Question (different from pt1)
-----------------------------
pt1 showed that ONE near-surface CH cylinder resolves ONE anomaly sitting under
it.  A real body has many mass concentrations at unknown, scattered locations,
and a single cylinder only helps whatever is beneath it.

    Does SH + a NETWORK of CH cylinders (near-surface data all around the body)
    let us estimate the mass fraction and position of MANY, arbitrarily placed
    anomalies — where SH alone, and SH + a single cylinder, cannot?

Interior model (same as pt1)
----------------------------
Mass lives in the CONSTANT-DENSITY POLYHEDRON scaled by β̃ = 1 − Σβ; the mascons
are the localized DEPARTURES from homogeneity, β_j = m_j/M*, positive for an
excess and negative for a deficit.  Every design matrix is therefore a contrast
against the constant-density model — what is fitted is ΔU = U_measured − U_CD —
and there is no Σβ = 1 pseudo-observation, the budget being structural.  Two
consequences for the experiment: pt1's "core" mascon stood in for the bulk, so
here the deep mascon is a genuine deep ANOMALY.  The anomalies perturb the
field by a few tenths of a per cent — the most Eros' measured COM−COF offset
(≤ 52 m) allows.

Noise and the CH block (same as pt1, see G's NOISE MODEL): ONE Doppler OD
budget for both blocks — the SH from a month at the 35-km home orbit, each
cylinder's CH from 30 low passes 3 km over it.  CH in two steps per cylinder:
step 1 (simulated OD) fits normalized CH coefficients to the acceleration
samples (α = 100, m < 6, kR = ¼, ½, 1…8: 110 coefficients, the total field to
< 1% of |g| — TABLE S1, fig 5c), step 2 fits the mascons to them with their
full covariance.

Limitation: the mass experiment holds the positions at the truth and the
position experiment holds the masses at the truth; TABLE 2c prints what freeing
both together (one (β, p) Fisher at the nominal interior) costs.

Idea
----
Place ~6 anomalies at scattered interior locations of Eros and build a NETWORK
of CH cylinders on the surface, each a patch of near-surface / low-altitude data
with its own Bessel–Fourier expansion.  Cylinders go on the surface INSIDE the
Brillouin sphere (the sides / waist), where exterior SH is weakest and CH
converges; the long-axis tips, which sit on the Brillouin sphere, are skipped.

Three observation models are compared:
    A  : SH only               (global Stokes, degree 1..L)
    A1 : SH + ONE CH cylinder  (pt1-style, single near-surface patch)
    AN : SH + the CH NETWORK   (all cylinders' data)

Since an anomaly's localized signature is captured by whatever cylinder is near
it, the NETWORK constrains every anomaly, the single cylinder only its
neighbour, and SH alone leaves them degenerate.

Both observables are linear in β (mass-fraction experiment = linear LS) and
nonlinear in position (position experiment = TRF, every anomaly's
position free in one joint fit).  All heavy machinery
(Legendre, Stokes design, Bessel basis, constant-density bulk, fits) is reused
from `global_pt1`, imported as G.

Units: Eros normalized (LU), total mass M* = 1, G = 1.
"""

from __future__ import annotations
import os
import math
import itertools
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import os as _os, sys as _sys  # shared modules live in <repo>/common
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "common"))
if __name__ == "__main__" and _os.path.isdir(_os.path.join(_ROOT, "common")):
    _os.chdir(_ROOT)  # data paths are relative to the repo root (not in a copy run elsewhere)
import figstyle as FIG  # shared figure style (MCMC journal look)
from scipy.optimize import least_squares
from scipy import stats
from scipy.linalg import block_diag

import global_pt1 as G  # reuse pt1 machinery

COLOR = G.COLOR
ACCENT = G.ACCENT
# Every panel is its own file here too (see pt1): same canvases, same saver.
FS, _save = G.FS, G._save
FIG_DIR = "figures/global_pt2"  # this script's figures
# printed sizes (new-aiaa \textwidth times the include fraction; see G.PAGE_W)
FS_BAR = (G.PAGE_W, 2.15)  # bars: 7 groups x 5 models, full width
FS_COR = (0.32 * G.PAGE_W, 2.0)  # correlation matrix + its own colour bar
FS_COR3 = (0.49 * G.PAGE_W, 3.2)  # the same for 18 position coordinates
# ── the five models' colours, named once ────────────────────────────────────
# Constrained from several directions: no orange and no pink (both read badly
# against the vermillion), and no two blues — the sky blue that sat here was too
# close to the SH blue to tell apart in a six-cell small multiple.  What is left
# that stays separable under colour-vision deficiency is blue, violet, teal,
# olive, vermillion.  The olive is Paul Tol's; the rest are figstyle's
# Okabe-Ito set, and the three shared with pt1 keep pt1's assignment.
CASE_COLORS = (COLOR[2], G.CH_VIOLET, FIG.GREEN, FIG.OLIVE, COLOR[0])

SEP = "=" * 72

# ── cylinder orientation ────────────────────────────────────────────────────
# "normal": axis along the LOCAL outward surface normal (area-weighted over the
#           footprint) and the base lifted `gap` above the highest terrain
#           inside the footprint, so every body point under the patch lies
#           below the base plane.  The basis J_m(kρ)e^{-kz} is the field of
#           sources BELOW z = 0; terrain rising into the cylinder puts sources
#           inside the domain it claims is empty.
# "radial": the pre-2026-12-26 geometry — axis along the radius vector from the
#           origin, base at surf + gap.  On Eros' curved sides the radius vector
#           is far from the surface normal and the terrain rose 0.03–0.09 LU
#           (0.6–2.0 km, up to 29 % of the cylinder height) above the base
#           plane inside four of the six footprints (C1, C2, C4, C5).
NET_AXIS = "normal"

# ═══════════════════════════════════════════════════════════════════════════
# NETWORK OF CH CYLINDERS
# ═══════════════════════════════════════════════════════════════════════════


def rot_z_to(d):
    """Rotation matrix R with R @ [0,0,1] = d  (aligns a cylinder axis to d)."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    z = np.array([0.0, 0.0, 1.0])
    if np.allclose(d, z):
        return np.eye(3)
    if np.allclose(d, -z):
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(z, d)
    s = np.linalg.norm(v)
    c = float(np.dot(z, d))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


def farthest_point_sample(pts, k, start_idx=None, seed=0):
    """
    Pick k well-spread points (greedy farthest-point sampling).  If `start_idx`
    is given the first point is fixed there (used to anchor the network at the
    body's underside); otherwise the first point is random.
    """
    rng = np.random.default_rng(seed)
    first = int(start_idx) if start_idx is not None else int(rng.integers(len(pts)))
    idx = [first]
    d = np.linalg.norm(pts - pts[first], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(pts - pts[j], axis=1))
    return np.asarray(idx)


def build_network(
    V,
    F,
    tm,
    n_cyl=6,
    radius=0.12,  # cylinder radius [LU]
    height=0.32,  # cylinder height [LU]
    gap=0.03,  # lift of the base above its surface vertex [LU]
    alpha=100.0,  # Bessel extension; the Cylinder default, named here so a
    #                 caller can change it without editing the constructor
    n_pts=500,  # field samples drawn per cylinder (σ_g ∝ √N: information fixed)
    brillouin_frac=0.80,
    seed=1,
):
    """
    Network of CH cylinders on the INSIDE-Brillouin surface of the body.

    The `brillouin_frac` parameter restricts candidate mesh vertices to those
    whose radial distance from the origin is less than `brillouin_frac * Rb`,
    where `Rb` is the maximum vertex radius. This excludes the elongated tips
    and concentrates the cylinders around the body's sides and waist.

    Farthest-point sampling is anchored at the −z (underside) extreme so the
    network is guaranteed a cylinder below the body—otherwise, on Eros's
    flat-in-z shape, the greedy sampler tends to double up on the top face.

    `gap` lifts each cylinder off the vertex it is anchored to, along the
    outward normal, so its base clears the local terrain — pt1 calls the same
    quantity `cyl_gap`.  It is 0.03 LU here against pt1's 0.005 because these
    cylinders sit on the curved sides rather than flat on the +z pole, where a
    thinner gap lets the rim cut back into the body.

    With NET_AXIS = "normal" (default) the axis is the local outward surface
    normal and `gap` is measured from the highest terrain inside the footprint
    rather than from the anchor vertex (`lift` in the returned dict is the
    extra height that took); "radial" keeps the old radius-vector geometry.

    Returns a list of dicts: {cyl, obs, dir, surf, lift}.
    """
    Rb = float(np.linalg.norm(V, axis=1).max())
    surf = V[np.linalg.norm(V, axis=1) < brillouin_frac * Rb]  # sides / waist
    start_idx = int(np.argmin(surf[:, 2]))  # anchor the first cylinder below
    idx = farthest_point_sample(surf, n_cyl, start_idx=start_idx, seed=seed)
    if NET_AXIS == "normal":
        Fa = np.asarray(F, int)
        tri = V[Fa]
        f_ctr = tri.mean(axis=1)
        f_nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # 2·area·n̂
    net = []
    for s in surf[idx]:
        lift = 0.0
        if NET_AXIS == "radial":
            d = s / np.linalg.norm(s)  # radius vector, NOT the surface normal
        elif NET_AXIS == "normal":
            near = np.linalg.norm(f_ctr - s, axis=1) < radius
            d = f_nrm[near].sum(axis=0)  # area-weighted mean normal
            d = d / np.linalg.norm(d)
            if np.dot(d, s) < 0:  # winding-agnostic: point away from the body
                d = -d
            loc = (V - s) @ rot_z_to(d)
            fp = np.hypot(loc[:, 0], loc[:, 1]) < radius
            lift = max(0.0, float(loc[fp, 2].max())) if fp.any() else 0.0
        else:
            raise ValueError(f"NET_AXIS must be 'normal' or 'radial', got {NET_AXIS!r}")
        cyl = G.Cylinder(
            center=s + (lift + gap) * d,
            radius=radius,
            height=height,
            alpha=alpha,
            R=rot_z_to(d),
        )
        obs = G.ch_sample_points(cyl, n=n_pts, seed=seed + 1)
        obs = obs[~G.inside_body(tm, V, F, obs)]  # vacuum only
        # `dir` is the cylinder AXIS (drawing, label offsets); `site` is the
        # radius vector of the anchor vertex, which NAMES where the patch sits
        # and so stays the same whichever NET_AXIS built the cylinder
        net.append(
            dict(cyl=cyl, obs=obs, dir=d, site=s / np.linalg.norm(s), surf=s, lift=lift)
        )
    return net


# I dont like this, also what does the 4% comment mean
def place_mascons(net, seed=2):
    """
    Scatter ANOMALIES for the experiment: one near-surface anomaly under each of
    the first (n_cyl-1) cylinder SITES, plus one DEEP anomaly near the centre of
    the shape (the hard case, far from every near-surface patch).

    Cylinders are not assigned to anomalies: they are near-surface data patches,
    all entering the same joint least squares, and every anomaly is estimated
    from all of them at once.  Shallow anomalies are merely PLACED under
    cylinder sites so that "covered" and "uncovered" cases both exist; the names
    say where things sit, not who owns what.

    Returns names, positions and truth mass fractions β_j = m_j/M* — a few
    tenths of a per cent each, mixed signs (over- and under-dense), NOT ratios
    summing to one: the remaining β̃ = 1 − Σβ stays in the constant-density
    polyhedron.  The draw is repeated until the anomalies' dipole |Σ β_j p_j|
    is inside Eros' measured COM−COF offset (G.COM_COF_MAX, 52 m): a network of
    few-per-cent anomalies under the surface puts the COM hundreds of metres
    off, which NEAR's tracking rules out.
    """
    names, pos = [], []
    for i, c in enumerate(net[:-1]):
        names.append(_site_name(c["site"], names))
        # under cylinder i, ON its axis, 0.28 (s·d) below the anchor vertex s —
        # i.e. at the depth below the local tangent plane that the old 0.72·s
        # had.  With a radial axis (d = ŝ) this is exactly 0.72·s; with the
        # surface-normal axis (NET_AXIS = "normal") 0.72·s would sit about one
        # cylinder radius off the axis, breaking the deliberate under-the-patch
        # pairing.
        s_, d_ = c["surf"], c["dir"]
        pos.append(s_ - 0.28 * float(s_ @ d_) * d_)
    # NOT the bulk — that is the polyhedron carrying beta~ = 1 - sum(beta).
    # This is a genuine deep ANOMALY and it is the hard case: the one anomaly
    # with no near-surface patch above it.  Its size is DRAWN below like every
    # other beta (|beta| ~ U[0.0015, 0.005], forced positive), so whatever value
    # the tables print for it is the seed's draw, not a design value.  Avoid "core"
    # in the name; in the old parameterization a "core" mascon stood in for the
    # body, and the word still reads that way.
    names.append("Deep Interior")
    pos.append(np.array([0.08, 0.0, 0.0]))
    pos = np.array(pos)
    rng = np.random.default_rng(seed)
    for _ in range(100000):
        f = rng.uniform(0.0015, 0.005, len(pos)) * rng.choice([-1.0, 1.0], len(pos))
        f[-1] = abs(f[-1])  # keep the deep one an EXCESS (a dense concentration)
        if G.com_offset(f, pos) <= G.COM_COF_MAX:
            return names, pos, f
    raise RuntimeError("no anomaly draw satisfies the COM−COF bound")


# A readable name per outward direction, in place of m0/m1/...  Farthest-point
# sampling can land two sites on the same face, so repeats get a numeral.
_DIR_NAME = {
    "+x": "East Lobe",
    "-x": "West Lobe",
    "+y": "North Flank",
    "-y": "South Flank",
    "+z": "Upper Face",
    "-z": "Underside",
}


def _site_name(d, taken):
    base = _DIR_NAME[_axis_label(d)]
    if base not in taken:
        return base
    n = sum(1 for t in taken if t.startswith(base)) + 1
    return f"{base} {'II III IV V VI'.split()[n - 2]}"


def _axis_label(d):
    ax = "xyz"[int(np.argmax(np.abs(d)))]
    return ("+" if d[np.argmax(np.abs(d))] > 0 else "-") + ax


# ═══════════════════════════════════════════════════════════════════════════
# POSITION FIT (ALL anomaly positions free at once, masses fixed) — network
# ═══════════════════════════════════════════════════════════════════════════
# Every anomaly moves in the same fit: 3N unknowns (18 for six anomalies).  The
# alternative — fit one anomaly while the other five sit at their TRUE
# positions — returns the CONDITIONAL error, the one you would get if the rest
# of the interior were already known exactly.  It never is, and positions trade
# off against each other (two anomalies can share a low-degree Stokes signature
# between them), so the conditional error is optimistic: at the nominal L_SH = 6
# the joint (marginal) error is ~3-4× larger for SH alone, 1-4× with the
# network, and it is the one an observer actually faces.
#
# Data vs unknowns.  Counting is not the problem at the nominal setup: SH gives
# 48 informative Stokes coefficients for degree 1..6 (the 54 packed entries
# include the six S̄_n0 ≡ 0), and each cylinder another 72, against 18 unknowns.
# Degree 1 adds only 3 of them, but they are the centre-of-mass offset, Σβ_j p_j
# — the one SH quantity linear in the positions.  The joint Jacobian is full
# rank in every case, condition ~10^2.5-10^3.  Counting DOES bite in the L_SH
# sweep: SH alone has 8, 15 informative coefficients at L_SH = 2, 3, fewer than
# 18, so some position combinations need the prior.
# `position_sigma_net` reports how much each anomaly's marginal sigma shrinks
# relative to its prior; rank deficiency alone does not set this ratio flag.


def _pos_forward_net(positions, masses, bulk, Lmax, Rref, ch_data, use_sh=True):
    """
    Full forward model β̃·CD + Σ β_k pt_k at the anomaly positions `positions`
    (N, 3) — all of them free.  The bulk term is an additive constant here (β̃
    is fixed with the masses), but it is written out so the forward model is the
    one the parameterization defines rather than a mascons-in-vacuum stand-in.

    `use_sh=False` drops the global block entirely — the CH-only model, which
    has no SH observation at all.
    """
    positions = np.asarray(positions, float)
    blocks = []
    if use_sh:
        # one batched Stokes evaluation for all the anomalies, not one call each
        # — see the same note in `G._pos_forward`; with 6 anomalies it matters more
        S = G.sh_stokes_basis(positions, G.SH_LMIN, Lmax, Rref)
        y_sh = G.bulk_fraction(masses) * bulk.stokes(G.SH_LMIN, Lmax, Rref)
        for mk, Sk in zip(masses, S):
            y_sh = y_sh + mk * Sk
        blocks.append(y_sh)
    for ch_op, obs in ch_data:  # each cylinder's CH coefficients
        field = G.bulk_fraction(masses) * bulk.field(obs)
        for mk, pk in zip(masses, positions):
            field = field + mk * G.point_mass_field(pk, obs)
        blocks.append(ch_op @ field)
    return blocks


def _pos_jacobian_net(positions, masses, Lmax, Rref, ch_data, use_sh=True, h=1e-5):
    """
    ∂(forward blocks)/∂(all positions): one (n_b, 3N) matrix per block, in the
    order `_pos_forward_net` returns them, columns ordered (anomaly, x/y/z) —
    i.e. `positions.ravel()`.

    Block-sparse by construction: the forward model is a SUM over anomalies, so
    column (j, a) sees anomaly j's own term only, and the bulk not at all (it
    does not move with p).  Central differences on that one term cost 1/N of a
    full forward evaluation each, which is what keeps the 3N-parameter fit about
    as cheap as fitting one anomaly at a time was.
    """
    positions = np.asarray(positions, float)
    step = h * np.eye(3)
    plus = (positions[:, None, :] + step).reshape(-1, 3)  # row 3j + a
    minus = (positions[:, None, :] - step).reshape(-1, 3)
    w = np.repeat(np.asarray(masses, float), 3) / (2 * h)
    blocks = []
    if use_sh:
        dS = G.sh_stokes_basis(plus, G.SH_LMIN, Lmax, Rref) - G.sh_stokes_basis(
            minus, G.SH_LMIN, Lmax, Rref
        )
        blocks.append(dS.T * w)
    for ch_op, obs in ch_data:
        dF = np.column_stack(
            [
                G.point_mass_field(a, obs) - G.point_mass_field(b, obs)
                for a, b in zip(plus, minus)
            ]
        )
        blocks.append((ch_op @ dF) * w)
    return blocks


def _ch_data(net, use_net, op_list):
    """[(op, obs)] for the cylinders `use_net` selects, and their indices."""
    if use_net is True:
        idx = list(range(len(net)))
    elif use_net is False or use_net is None:
        idx = []
    else:
        idx = list(use_net)
    if not idx:
        return [], idx
    # step 1's operators do not depend on the truth: `precompute_ch` builds
    # them once and every caller passes them in
    if op_list is None:
        raise ValueError("pass op_list: the CH sample maps from precompute_ch")
    return [(op_list[k], net[k]["obs"]) for k in idx], idx


# Two labels the data cannot order: a refit from the exchanged pair within this
# Δχ² of the fit (1σ for one degree of freedom).  See `position_mc_net`.
LABEL_DCHI2 = 1.0
# How far every position fit starts from the truth, per coordinate: pt1's rule
# (`G.truth_mc_position`, the same 0.03 LU).
POS_START_OFFSET = 0.03


def position_mc_net(
    P,
    beta_true,
    net,
    Lmax,
    Rref,
    sig_sh,
    sig_ch_list,
    use_net,
    bulk,
    bounds=None,
    n_mc=240,
    seed=13,
    start_offset=POS_START_OFFSET,
    op_list=None,
    use_sh=True,
    return_status=False,
    tm=None,
    V=None,
    F=None,
    data_given=None,
):
    """
    Monte-Carlo NONLINEAR least-squares (scipy TRF) recovery of ALL anomaly
    positions at once — 3N unknowns, mass fractions fixed at the truth.
    `use_net` selects the CH patches: False → no CH at all, True → the whole
    network, or a SEQUENCE OF INDICES → just those cylinders, so the mass
    experiment's reduced configurations can be run here too.  `use_sh=False`
    drops the global block, which with the full network is the CH-ONLY model.

    What moves where.  The TRUTH is `P`, and it is the caller that moves it:
    `truth_mc_position_net` redraws every anomaly inside a ball about its
    nominal site before calling this.  In here the truth is fixed; each draw
    adds noise to its data and fits.  `start_offset` is only the solver's
    INITIAL GUESS, truth + start_offset in every coordinate, pt1's rule
    (`G.truth_mc_position`, the same 0.03 LU): the position
    problem is nonlinear, so an iterative solver needs somewhere to start, and
    starting exactly on the truth would flatter it.  The mass problem has no
    such knob because it is LINEAR — its least squares is solved in closed
    form, with no iteration and so no starting point.

    `bounds` (a per-coordinate box, tiled over the anomalies) keep the solver on
    the body, so a weakly-constrained near-central anomaly degrades to a
    large-but-finite error instead of diverging.  Returns positions
    (n_mc, N, 3): still an actual fit, just robustified.

    Label matching.  Two anomalies of nearly equal mass can trade places and
    still fit the data: Upper Face and Deep Interior differ by 1.1% in β and
    sit 0.21 LU apart, and in SH + 2 CH, without the +z patch, the exchanged
    interior refits to within |Δχ²| < 1 of the fit in 399 of 400 interiors
    (lower in 183) — the data cannot say which is which.  TRF from its start
    near the truth keeps the labels almost always, but under an earlier noise
    rule it once ended exchanged, a 0.14 LU "error" that alone set the Upper
    Face RMS/1σ to 1.85.  The χ² gate below cannot see it, and refitting from every
    exchange and keeping the lower cost makes it worse (the labels become a
    coin flip).  So the fit is left as it is, and only the LABELS are matched:
    a pair is relabelled when exchanging labels lowers the pair's summed squared
    error AND a refit from the exchange stays exchanged and lands within
    LABEL_DCHI2 of the fit (a refit that runs back to the fit also returns
    Δχ² ≈ 0, but then the data do order the pair, and relabelling would
    flatter the model).  The fitted interior is the same point set either
    way.

    What the table measures.  The fit starts near the truth, so it reports the
    precision INSIDE the right basin, which is what the Fisher column
    predicts.  The basin is not always the best one: refitting from the 15
    pair exchanges of the fit found lower-χ² interiors for SH and SH + 1 CH in
    a large share of the draws, rarely with two or more patches, and in the
    full network only the Upper Face ↔ Deep Interior label tie above.  Outside
    the full network these are different interiors (masses swapped between
    sites up to 1 LU apart), so the SH and SH + 1 CH position rows hold only
    once the anomalies are identified.  (That scan was run under an earlier
    noise rule and has not been redone with the Doppler budget.)  Keeping the
    best exchange instead ("exchange restarts") was tried and rejected: it
    replaced most SH + 1 CH fits with a wrong interior.
    χ² gate and grid rescue, as in pt1 (`G.fit_positions_joint`, same
    settings).  A fit whose cost fails the gate, 2·cost > dof + γ√(2·dof),
    is refitted from the POS_GRID_STARTS lowest-cost nodes of a grid laid over
    the anomaly nearest the CH samples of this case (all of the network's for
    SH only), the others held at their start.  The grid is centred on the
    start and spans ±POS_GRID_HALF start offsets, so it knows no more than the
    start does; the lowest cost is kept.  `tm, V, F` drop nodes outside the
    body.  Label matching then runs on that fit.

    `data_given` (a list of blocks in the forward model's order) is fitted in
    place of a fresh noise draw, for every one of the n_mc draws; the pre/post
    fit spectra pass the measured coefficients of the mass fit this way.

    `return_status` also returns, per draw, 1 if any pair was relabelled,
    else 0, and the fit status: 0 = passed the gate from the start,
    1 = rescued by the grid, 2 = still fails the gate (its lowest cost kept).
    """
    ch_data, idx = _ch_data(net, use_net, op_list)
    sig_blocks = ([sig_sh] if use_sh else []) + [sig_ch_list[k] for k in idx]
    sig_all = np.concatenate(sig_blocks)
    n = len(P)
    p_true = np.asarray(P, float).copy()
    truth = _pos_forward_net(p_true, beta_true, bulk, Lmax, Rref, ch_data, use_sh)
    if bounds is None:
        bounds = (-np.inf, np.inf)
    else:
        bounds = tuple(np.tile(np.broadcast_to(b, 3), n) for b in bounds)

    def resid(x, data):
        model = _pos_forward_net(
            x.reshape(n, 3), beta_true, bulk, Lmax, Rref, ch_data, use_sh
        )
        return np.concatenate([(m - d) / s for m, d, s in zip(model, data, sig_blocks)])

    def jac(x, data):
        J = _pos_jacobian_net(x.reshape(n, 3), beta_true, Lmax, Rref, ch_data, use_sh)
        return np.vstack(J) / sig_all[:, None]

    def feasible(x):
        # TRF needs a strictly feasible start
        if np.isfinite(bounds[0]).all():
            return np.clip(x, bounds[0] + 1e-9, bounds[1] - 1e-9)
        return x

    def fit(x0, data):
        return least_squares(
            resid,
            x0,
            jac=jac,  # block-sparse central differences, see `_pos_jacobian_net`
            args=(data,),
            bounds=bounds,
            method="trf",
            # Automatically account for differently sensitive coordinates
            x_scale="jac",
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            # Allow difficult cases to converge
            max_nfev=2000,
        )

    def chi2_ok(sol):
        dof = max(sol.fun.size - sol.x.size, 1)
        return 2.0 * sol.cost <= dof + G.POS_GATE_SIGMA * math.sqrt(2.0 * dof)

    # the anomaly the grid searches: nearest the samples of this case
    obs_near = (
        np.vstack([o for _, o in ch_data])
        if ch_data
        else np.vstack([c["obs"] for c in net])
    )
    ax = start_offset * np.arange(
        -G.POS_GRID_HALF, G.POS_GRID_HALF + 0.5 * G.POS_GRID_STEP, G.POS_GRID_STEP
    )
    grid = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    lo_b = np.broadcast_to(bounds[0], (3 * n,))
    hi_b = np.broadcast_to(bounds[1], (3 * n,))

    def grid_starts(x0, data):
        # pt1's `_pos_grid_starts`: the anomaly enters linearly in its unit
        # field, so every node costs one column and no residual call
        pos = x0.reshape(n, 3)
        j = int(np.argmin([np.linalg.norm(obs_near - q, axis=1).min() for q in pos]))
        nodes = pos[j] + grid
        lo, hi = lo_b[3 * j : 3 * j + 3], hi_b[3 * j : 3 * j + 3]
        nodes = nodes[np.all((nodes > lo) & (nodes < hi), axis=1)]
        if tm is not None and len(nodes):
            nodes = nodes[G.inside_body(tm, V, F, nodes)]
        if not len(nodes):
            return j, nodes
        base = _pos_forward_net(pos, beta_true, bulk, Lmax, Rref, ch_data, use_sh)
        both = np.vstack([pos[j], nodes])
        mj = beta_true[j]
        shift = []
        if use_sh:
            S = G.sh_stokes_basis(both, G.SH_LMIN, Lmax, Rref)
            shift.append(mj * (S[1:] - S[0]).T)
        for ch_op, obs in ch_data:
            A = ch_op @ G.A_field(both, obs)
            shift.append(mj * (A[:, 1:] - A[:, :1]))
        cost = np.zeros(len(nodes))
        for b, d, da, sg in zip(base, shift, data, sig_blocks):
            cost += np.sum((((b - da)[:, None] + d) / sg[:, None]) ** 2, axis=0)
        return j, nodes[np.argsort(cost)[: G.POS_GRID_STARTS]]

    def gated_fit(x0, data):
        sol = fit(x0, data)
        if chi2_ok(sol):
            return sol, 0
        j, nodes = grid_starts(x0, data)
        best = sol
        for node in nodes:
            xs = x0.copy()
            xs[3 * j : 3 * j + 3] = node
            s2 = fit(feasible(xs), data)
            if s2.cost < best.cost:
                best = s2
        return best, (1 if chi2_ok(best) else 2)

    rng = np.random.default_rng(seed)
    out, status, fit_status = [], [], []
    for _ in range(n_mc):
        if data_given is not None:
            data = data_given
        else:
            data = [t + rng.normal(0, s, size=t.shape) for t, s in zip(truth, sig_blocks)]
        p0 = (p_true + start_offset).ravel()
        sol, fs = gated_fit(feasible(p0), data)
        fit_status.append(fs)
        # label matching (see the docstring)
        x = sol.x.reshape(n, 3).copy()
        relabelled = 0
        for j, k in itertools.combinations(range(n), 2):
            if np.sum((x[[k, j]] - p_true[[j, k]]) ** 2) >= np.sum((x[[j, k]] - p_true[[j, k]]) ** 2):
                continue
            xs = x.copy()
            xs[[j, k]] = xs[[k, j]]
            s2 = fit(feasible(xs.ravel()), data)
            xr = s2.x.reshape(n, 3)
            # a tie only if the refit STAYS exchanged: one that runs back to x
            # returns the same Δχ² ≈ 0, but says the data do order the pair
            stays = np.sum((xr[[j, k]] - xs[[j, k]]) ** 2) < np.sum((xr[[j, k]] - x[[j, k]]) ** 2)
            if stays and abs(2.0 * (s2.cost - sol.cost)) <= LABEL_DCHI2:
                x = xs
                relabelled = 1
        out.append(x)
        status.append(relabelled)
    if return_status:
        return np.asarray(out), np.asarray(status), np.asarray(fit_status)
    return np.asarray(out)


# ═══════════════════════════════════════════════════════════════════════════
# MONTE-CARLO OVER THE TRUTH  (same design as pt1's `truth_mc_masses`)
# ═══════════════════════════════════════════════════════════════════════════


def precompute_ch(P, bulk, net):
    """
    Per cylinder: step 1 (G.ch_model_for, cached) — the simulated OD solution
    for its normalized CH coefficients, whitened by their full covariance, with
    σ_g from the cylinder's Doppler budget (`chm`) — its operator `op` and the
    CH design it induces.  None depends on the truth, so all are built ONCE and
    reused for every drawn interior.
    """
    out = []
    for c in net:
        chm = G.ch_model_for(c["cyl"], c["obs"])
        out.append(
            dict(
                op=chm.op,
                chm=chm,
                obs=c["obs"],
                A=chm.op @ G.A_field_contrast(P, bulk, c["obs"]),
            )
        )
    return out


def case_blocks(pre, A_sh, sig_sh, sig_ch, n_cyl, c0, c1):
    """
    The five observation models, as lists of (design, sigma) blocks.

    CH-only sits second, right beside SH-only: the two single-observable models
    are what the three combined ones have to be read against.  Without it the
    table says the network helps and cannot say what the network IS — see the
    reach map, where SH is a broad flat field and the network a set of sharp
    peaks.
    """
    # ONE sig_sh for every case: the campaign lasts the same days in all five
    # (home orbit + every sortie, G NOISE MODEL "equal time"); the cases differ
    # only in which low passes the CH block keeps.
    base = [(A_sh, sig_sh)]
    ch = [(pre[k]["A"], sig_ch[k]) for k in range(n_cyl)]
    return {
        "SH": base,
        f"{n_cyl}-CH": ch,
        f"SH + 1 CH ({c0})": base + ch[:1],
        f"SH + 2 CH ({c0},{c1})": base + ch[:2],
        f"SH + {n_cyl}-CH": base + ch,
    }


# Which cylinders each case uses, and whether it carries the SH block at all.
# The mass fit reads its cases from `case_blocks`; the POSITION fit is nonlinear
# and has to rebuild them, so both read this instead of writing the tuple twice.
def case_config(keys, n_cyl):
    """{case: (cylinder indices, uses the SH block)} in `keys` order."""
    return dict(
        zip(
            keys,
            (
                ([], True),  # SH only
                (list(range(n_cyl)), False),  # n-CH only
                ([0], True),
                ([0, 1], True),
                (list(range(n_cyl)), True),
            ),
        )
    )


def truth_mc_masses_net(
    P,
    bulk,
    net,
    Lmax,
    Rref,
    n_cyl,
    c0,
    c1,
    n_truth=400,
    seed=101,
    mag=(0.0015, 0.005),
):
    """
    Redraw the truth MASS FRACTIONS and refit each interior in every
    observation model (σ is the OD budget's, the same for every interior).

    Identical in construction to `G.truth_mc_masses`, so pt1 and pt2 report the
    same kind of number:
      PREDICTED  sig[case]  — analytic (A^T W A)^-1, no sampling;
      REALIZED   dev[case]  — the error made fitting ONE noisy realization of
                              that interior.
    Computed independently, so comparing them is a real consistency test.  All
    four cases get fresh generators on the same seed, seeing the same SH noise.

    ONE draw per interior, as in pt1: the Monte-Carlo is over BODIES, and an
    observer gets one realization per body.  The covariance check here is
    TABLE 1's RMS/1-sigma column, over the interiors; the dense
    single-interior cloud that isolates it lives in pt1.

    beta_tilde = 1 - sum(beta) is DERIVED: its variance is 1^T C 1 and its error
    is minus the sum of the anomaly errors — never a free parameter.
    """
    rng = np.random.default_rng(seed)
    # same rule as pt1: |beta| ~ U(mag), random sign, COM−COF offset ≤ 52 m
    betas = G.draw_truth_masses(n_truth, rng, mag=mag, P=P)
    A_sh = G.A_stokes_contrast(P, bulk, G.SH_LMIN, Lmax, Rref)
    pre = precompute_ch(P, bulk, net)
    # σ comes from the OD budget, not from the truth: one set for every interior
    cases = case_blocks(
        pre, A_sh, G.sh_noise(A_sh.shape[0], Rref, cyls=[c["cyl"] for c in net]),
        [q["chm"].sigma for q in pre],
        n_cyl, c0, c1,
    )
    keys = list(cases)
    one = np.ones(len(P))

    sig = {k: np.empty((n_truth, len(P))) for k in keys}
    cor = {k: np.empty((n_truth, len(P), len(P))) for k in keys}
    bulk_sig = {k: np.empty(n_truth) for k in keys}
    dev = {k: np.empty((n_truth, len(P))) for k in keys}
    dev_bulk = {k: np.empty(n_truth) for k in keys}
    for i, b in enumerate(betas):
        for k, blocks in cases.items():
            C = G.mass_fraction_covariance(blocks)
            sig[k][i] = np.sqrt(np.diag(C))
            # SEPARABILITY, not precision: sigma says how well each anomaly is
            # known, this says whether it can be told apart from the others.
            d = np.sqrt(np.diag(C))
            cor[k][i] = C / np.outer(d, d)
            bulk_sig[k][i] = np.sqrt(one @ C @ one)
            r = np.random.default_rng(7 + i)
            e = G.ls_fit_once(blocks, b, r) - b
            dev[k][i] = e
            dev_bulk[k][i] = -e.sum()
    return dict(
        betas=betas,
        sig=sig,
        bulk_sig=bulk_sig,
        dev=dev,
        dev_bulk=dev_bulk,
        cases=keys,
        corr={k: np.median(cor[k], axis=0) for k in keys},
    )


def _jitter_inside(p, spread, V, F, tm, rng, n_try=200):
    """A truth position drawn uniformly in a ball about `p`, kept inside the body."""
    for _ in range(n_try):
        u = rng.normal(size=3)
        q = p + spread * rng.uniform() ** (1 / 3) * u / np.linalg.norm(u)
        if G.inside_body(tm, V, F, q[None, :])[0]:
            return q
    return p.copy()


def truth_mc_position_net(
    P,
    beta_true,
    bulk,
    net,
    Lmax,
    Rref,
    V,
    F,
    tm,
    n_cyl,
    keys,
    n_truth=400,
    seed=202,
    spread=0.06,
    pos_bounds=None,
):
    """
    Redraw the truth POSITIONS of every anomaly and refit ALL of them jointly
    in EVERY observation model — SH only, +1 CH, +2 CH, full network — so this
    mirrors the mass experiment, which also fits every beta at once, and the two
    read side by side.  One noisy fit per interior; the loop over interiors
    supplies the sample, as in pt1.

    Returns ({case: (n_truth, n_anom)} realized position error [LU],
    {case: (n_truth, n_anom)} the JOINT Fisher's prediction of it, ...,
    {case: number of fits whose labels were matched},
    {case: [passed the χ² gate, rescued by the grid, unresolved]}) — the first two
    columns `G.perf_table` puts side by side, so the position table reads like
    the mass one instead of quoting a different statistic — and
    {case: (3 n_anom, 3 n_anom)} the correlation matrix of that same joint
    covariance, every coordinate of every anomaly, median over interiors: the
    position twin of the mass experiment's `corr`.
    """
    rng = np.random.default_rng(seed)
    pre = precompute_ch(P, bulk, net)
    op_list = [q["op"] for q in pre]
    # σ comes from the OD budget, not from the truth: one set for every interior
    sig_sh = G.sh_noise(G._sh_count(Lmax), Rref, cyls=[c["cyl"] for c in net])
    sig_ch = [q["chm"].sigma for q in pre]
    # the same configurations the mass experiment uses
    cfg = case_config(keys, n_cyl)
    err = {k: np.empty((n_truth, len(P))) for k in keys}
    sig = {k: np.empty((n_truth, len(P))) for k in keys}
    cor = {k: np.empty((n_truth, 3 * len(P), 3 * len(P))) for k in keys}
    swaps = {k: 0 for k in keys}
    fits = {k: [0, 0, 0] for k in keys}
    ch_all, _ = _ch_data(net, True, op_list)
    for i in range(n_truth):
        # moving the anomalies moves the COM too: keep it inside NEAR's 52 m
        for _ in range(200):
            Pi = np.array([_jitter_inside(p, spread, V, F, tm, rng) for p in P])
            if G.com_offset(beta_true, Pi) <= G.COM_COF_MAX:
                break
        # One Jacobian for the whole network, sliced per case below: the
        # predicted 1σ has to come from the SAME joint estimator the fits run,
        # all 3N coordinates free, or the table's two columns would describe
        # two different experiments.  One extra Jacobian against the hundreds
        # the fits evaluate, so it is free.
        Jall = _pos_jacobian_net(Pi, beta_true, Lmax, Rref, ch_all, use_sh=True)
        for k in keys:
            idx_k, use_sh_k = cfg[k]
            C = position_covariance_net(
                Jall[0], Jall[1:], idx_k, sig_sh, sig_ch, use_sh=use_sh_k
            )
            sig[k][i] = [
                G.posterior_norm(C[3 * j : 3 * j + 3, 3 * j : 3 * j + 3])
                for j in range(len(P))
            ]
            d = np.sqrt(np.diag(C))
            cor[k][i] = C / np.outer(d, d)
            c, st, fs = position_mc_net(
                Pi,
                beta_true,
                net,
                Lmax,
                Rref,
                sig_sh,
                sig_ch,
                idx_k,
                bulk,
                bounds=pos_bounds,
                n_mc=1,
                seed=seed + 1000 * i,
                op_list=op_list,
                use_sh=use_sh_k,
                return_status=True,
                tm=tm,
                V=V,
                F=F,
            )
            swaps[k] += int(st[0])
            fits[k][int(fs[0])] += 1
            err[k][i] = np.linalg.norm(c[0] - Pi, axis=1)
    return err, sig, {k: np.median(cor[k], axis=0) for k in keys}, swaps, fits


def reach_position_joint(reach, P, beta, pre, sig_sh, sig_ch, Lmax, Rref):
    """
    The reach map's POSITION panel, redone so the test anomaly is located
    TOGETHER with the six — 3 + 18 unknowns, every mass fixed — as every other
    position result in pt2 is.  `G.reach_map` places a lone test anomaly in an
    otherwise homogeneous body, the six not in the model at all; that is pt1's
    question and stays pt1's.

    Same grid, same frozen nominal weights, same test mass and the same seed
    (1/R² on every coordinate, R the circumscribing radius) as `G.reach_map`,
    so only the joint part is new.  The test anomaly's marginal information is
    the Schur complement

        S(p) = F_tt(p) − F_t6(p) F_66⁻¹ F_6t(p) ,

    F_66 the six anomalies' 18×18 information (the same at every map point),
    F_6t the cross term.  Information adds over data sets, so each case is a sum
    of the SH and per-cylinder pieces, as in the fits.  Near one of the six the
    two signatures coincide and S collapses toward the seed: two point masses
    at one place cannot be told apart, and the map shows it.

    Returns {case: (n_z, n_x) map}, NaN outside the body, keyed like
    `reach["sigma_pos"]` so it drops in for it.
    """
    XX, ZZ = np.meshgrid(reach["x"], reach["z"], indexing="xy")
    pts = np.column_stack([XX.ravel(), np.zeros(XX.size), ZZ.ravel()])
    ins = np.flatnonzero(np.isfinite(reach["sigma"][G.SH_ONLY].ravel()))
    n_in, n6 = ins.size, 3 * len(P)
    ch_data = [(q["op"], q["obs"]) for q in pre]
    sig = [sig_sh] + list(sig_ch)
    J6 = _pos_jacobian_net(P, beta, Lmax, Rref, ch_data)
    # every grid point as its own "anomaly": column block i is point i's
    # partials alone, which is exactly the block-sparsity that function exploits
    Jt = _pos_jacobian_net(
        pts[ins], np.full(n_in, reach["beta_test"]), Lmax, Rref, ch_data
    )
    # per data set (SH, then each cylinder): F_66, F_6t, F_tt
    parts = []
    for a, b, s in zip(J6, Jt, sig):
        a, b = a / s[:, None], (b / s[:, None]).reshape(len(s), n_in, 3)
        parts.append(
            (a.T @ a, np.einsum("dj,dia->jia", a, b), np.einsum("dia,dib->iab", b, b))
        )
    seed = 1.0 / reach["pos_prior"] ** 2

    def marginal(use):
        F66 = seed * np.eye(n6) + sum(parts[u][0] for u in use)
        M = sum(parts[u][1] for u in use)
        Ftt = seed * np.eye(3) + sum(parts[u][2] for u in use)
        X = np.linalg.solve(F66, M.reshape(n6, -1)).reshape(M.shape)
        C = np.linalg.inv(Ftt - np.einsum("jia,jib->iab", M, X))
        out = np.full(XX.size, np.nan)
        out[ins] = np.sqrt(np.einsum("kii->k", C))  # posterior_norm, stacked
        return out.reshape(XX.shape)

    ch = list(range(1, len(sig)))
    return {
        G.SH_ONLY: marginal([0]),
        G.CH_ONLY: marginal(ch),
        G.SH_CH: marginal([0] + ch),
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN EXPERIMENT
# ═══════════════════════════════════════════════════════════════════════════


def run(
    Lmax_sh=6,
    n_cyl=6,
    # ── truth-mass draws (experiment A) ────────────────────────────────────
    n_truth_m=400,
    truth_mag=(0.0015, 0.005),
    seed_mass=101,
    # ── truth-position draws (experiment B) ────────────────────────────────
    n_truth_p=400,
    pos_spread=0.06,
    seed_pos=202,
    map_n=61,  # grid resolution of the reach map (x-z slice, body-masked)
    outdir=FIG_DIR,
    verbose=True,
):
    V, F, tm, Rb = G.load_eros()
    Rref = Rb
    net = build_network(V, F, tm, n_cyl=n_cyl)
    names, P, beta_true = place_mascons(net)
    bulk = G.Bulk(V, F)
    beta_bulk = G.bulk_fraction(beta_true)
    c0, c1 = _axis_label(net[0]["site"]), _axis_label(net[1]["site"])

    if verbose:
        print(SEP)
        print("  PART 2 — SH + CH NETWORK for arbitrary interior anomalies (Eros)")
        print(SEP)
        print(
            f"  Brillouin R* = {Rb:.3f} LU | {n_cyl} network cylinders | "
            f"{len(P)} anomalies"
        )
        print(
            f"  BULK: constant-density polyhedron, β̃ = 1 − Σβ = {beta_bulk:.3f}"
            " of M*"
        )
        print(
            "  noise: one Doppler OD budget for both blocks (G NOISE MODEL); CH step 1 "
            "per cylinder (LS CH coefficients), step 2 with their full covariance"
        )
        G.sh_budget_report(
            Rref, G.sh_noise(G._sh_count(Lmax_sh), Rref, cyls=[c["cyl"] for c in net]),
            G.SH_LMIN, Lmax_sh, [c["cyl"] for c in net],
        )
        print("  CH cylinder sites (farthest-point order; all enter the joint fit):")
        for i_c, c in enumerate(net):
            tag = (
                "   <- the 1-CH case"
                if i_c == 0
                else "   <- added by the 2-CH case" if i_c == 1 else ""
            )
            print(
                f"    C{i_c} {_axis_label(c['site']):>3s}  surface="
                f"{np.round(c['surf'], 3)}  |r|={np.linalg.norm(c['surf']):.2f}  "
                f"axis∠radius={np.degrees(np.arccos(np.clip(c['dir'] @ c['site'], -1, 1))):4.1f}°  "
                f"lift={c['lift']:.3f} LU  vacuum pts {len(c['obs'])}" + tag
            )
        for i_c, c in enumerate(net):
            print(f"    C{i_c}:")
            G.ch_model_report(G.ch_model_for(c["cyl"], c["obs"]), indent="      ")

    # is each cylinder's step-1 CH set valid for the TOTAL field it sees?
    step1 = [
        G.step1_check(G.ch_model_for(c["cyl"], c["obs"]), c["obs"], beta_true, P, bulk,
                      V, F, tm)
        for c in net
    ]
    ch_sets = [G.ch_set_compare(c["cyl"], c["obs"], beta_true, P, bulk, V, F, tm)
               for c in net]  # TABLE S1b

    # ── EXPERIMENT A — MASS FRACTIONS over TRUTH INTERIORS ──────────────────
    tmm = truth_mc_masses_net(
        P,
        bulk,
        net,
        Lmax_sh,
        Rref,
        n_cyl,
        c0,
        c1,
        n_truth=n_truth_m,
        seed=seed_mass,
        mag=truth_mag,
    )

    # ── EXPERIMENT B — POSITIONS over TRUTH INTERIORS ───────────────────────
    pos_bounds = (V.min(0) - 0.05, V.max(0) + 0.05)  # keep the solver on the body
    pos_err, pos_sig, pos_corr, pos_swaps, pos_fits = truth_mc_position_net(
        P,
        beta_true,
        bulk,
        net,
        Lmax_sh,
        Rref,
        V,
        F,
        tm,
        n_cyl,
        tmm["cases"],
        n_truth=n_truth_p,
        seed=seed_pos,
        spread=pos_spread,
        pos_bounds=pos_bounds,
    )

    # ── COEFFICIENT SPECTRA at the NOMINAL truth, pre/post fit ─────────────
    # One noisy realization, fitted jointly on SH + the whole network, so the
    # residual can be watched collapsing from the pre-fit discrepancy onto the
    # noise floor.  The network's CH coefficients are POOLED: every cylinder
    # carries the same mode set, so they group by m and kR exactly as a single
    # patch does in pt1.
    pre_ch = precompute_ch(P, bulk, net)
    A_sh_n = G.A_stokes_contrast(P, bulk, G.SH_LMIN, Lmax_sh, Rref)
    sig_sh_n = G.sh_noise(A_sh_n.shape[0], Rref, cyls=[c["cyl"] for c in net])
    A_ch_n = np.vstack([q["A"] for q in pre_ch])
    sig_ch_n = np.concatenate([q["chm"].sigma for q in pre_ch])
    rng_sp = np.random.default_rng(99)
    d_sh, d_ch = A_sh_n @ beta_true, A_ch_n @ beta_true  # = CS_hetero - CS_homog
    dat_sh = d_sh + rng_sp.normal(0.0, sig_sh_n)
    dat_ch = d_ch + rng_sp.normal(0.0, sig_ch_n)
    Aw = np.vstack([A_sh_n / sig_sh_n[:, None], A_ch_n / sig_ch_n[:, None]])
    yw = np.concatenate([dat_sh / sig_sh_n, dat_ch / sig_ch_n])
    beta_hat, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    # CH spectra in the coefficients themselves: each cylinder's step-1 ĉ
    # (un-whitened), √diag Σ_c and the factor T of Σ_c = T Tᵀ, pooled (T is
    # block-diagonal: the patches' noise is independent)
    homog_ch = np.concatenate([q["op"] @ bulk.field(q["obs"]) for q in pre_ch])
    model_ch = A_ch_n @ beta_hat
    cuts = np.cumsum([0] + [q["chm"].n_coef for q in pre_ch])
    cat = lambda v: np.concatenate(
        [q["chm"].to_coef @ v[a:b] for q, a, b in zip(pre_ch, cuts[:-1], cuts[1:])]
    )
    ch_sp = dict(
        sigma=np.concatenate([q["chm"].coef_sigma for q in pre_ch]),
        T=block_diag(*[q["chm"].to_coef for q in pre_ch]),
        data=cat(dat_ch),
        model=cat(model_ch),
        homog=cat(homog_ch),
    )
    ch_m = np.concatenate([q["chm"].m for q in pre_ch])
    spectra = dict(
        Lmin=G.SH_LMIN,
        Lmax=Lmax_sh,
        n_cyl=n_cyl,
        # `homog`: the homogeneous body's coefficients, so homog + data is the
        # MEASURED field (body + anomalies + noise) the power spectra plot
        sh=dict(
            sigma=sig_sh_n,
            data=dat_sh,
            model=A_sh_n @ beta_hat,
            homog=bulk.stokes(G.SH_LMIN, Lmax_sh, Rref),
        ),
        ch=ch_sp,
        # the CH data as fitted (whitened step-1 coefficients), TABLE 4
        ch_obs=dict(sigma=sig_ch_n, data=dat_ch, model=model_ch),
        # order m of every coefficient, pooled over the network in the same
        # order as ch_sp
        ch_m=ch_m,
    )
    # ── the same spectra for the POSITION fit (masses at truth) ────────────
    # The measured coefficients above (homogeneous + discrepancy + the same
    # noise), fitted for all 3N coordinates on SH + the network by
    # `position_mc_net`, from the start and through the χ² gate TABLE 2 uses:
    #     PRE-fit  = measured − model at the start (truth + POS_START_OFFSET)
    #     POST-fit = measured − model at the fitted positions
    # Stored as fig 5 reads them: pre = data, post = data − model.
    op_list = [q["op"] for q in pre_ch]
    ch_data_all, _ = _ch_data(net, True, op_list)
    meas_p = [spectra["sh"]["homog"] + dat_sh] + [
        q["op"] @ bulk.field(q["obs"]) + dat_ch[a:b]
        for q, a, b in zip(pre_ch, cuts[:-1], cuts[1:])
    ]
    x_p = position_mc_net(
        P, beta_true, net, Lmax_sh, Rref, sig_sh_n,
        [q["chm"].sigma for q in pre_ch], True, bulk,
        bounds=pos_bounds, n_mc=1, op_list=op_list, use_sh=True,
        tm=tm, V=V, F=F, data_given=meas_p,
    )[0]
    fwd = lambda x: _pos_forward_net(x, beta_true, bulk, Lmax_sh, Rref, ch_data_all, True)
    r0 = [m - f for m, f in zip(meas_p, fwd(P + POS_START_OFFSET))]  # at the start
    r1 = [m - f for m, f in zip(meas_p, fwd(x_p))]  # at the fit
    r0_ch, r1_ch = np.concatenate(r0[1:]), np.concatenate(r1[1:])
    spectra_pos = dict(
        Lmin=G.SH_LMIN,
        Lmax=Lmax_sh,
        n_cyl=n_cyl,
        sh=dict(sigma=sig_sh_n, data=r0[0], model=r0[0] - r1[0]),
        ch=dict(sigma=ch_sp["sigma"], T=ch_sp["T"], data=cat(r0_ch), model=cat(r0_ch - r1_ch)),
        p_hat=x_p,
        ch_m=ch_m,
    )
    # ── fig 5d: the mass AND position fits of EVERY model ──────────────────
    # Fig 5 shows SH + the whole network only.  The same measured coefficients
    # are fitted here in all five models, for the masses (linear, as TABLE 1)
    # and for the positions (as TABLE 2, from the same start, through the same
    # χ² gate).  The pre-fit curves do not depend on the model.  A post-fit
    # residual exists only in the blocks the model fits: `model_case` holds the
    # fitted model per case, and `cyl_case` which cylinders a case's CH curve
    # pools (the others are not fitted by it and are left out of its groups).
    # The CH residuals are kept as full pooled vectors, zero on the cylinders
    # a case does not fit, so `cat` and the pooled T apply unchanged.
    cfg = case_config(list(tmm["cases"]), n_cyl)
    sl = [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
    sp_sh_case, sp_ch_case, pos_sh_case, pos_ch_case = {}, {}, {}, {}
    cyl_case, pos_status = {}, {}
    start = P + POS_START_OFFSET
    for k, (sub, use_sh) in cfg.items():
        # mass: whitened least squares on this model's blocks
        As = ([A_sh_n] if use_sh else []) + [pre_ch[c]["A"] for c in sub]
        ys = ([dat_sh] if use_sh else []) + [dat_ch[sl[c]] for c in sub]
        ss = ([sig_sh_n] if use_sh else []) + [pre_ch[c]["chm"].sigma for c in sub]
        Awk = np.vstack([A / s[:, None] for A, s in zip(As, ss)])
        ywk = np.concatenate([y / s for y, s in zip(ys, ss)])
        b_k = np.linalg.lstsq(Awk, ywk, rcond=None)[0]
        if use_sh:
            sp_sh_case[k] = A_sh_n @ b_k
        if sub:
            cyl_case[k] = list(sub)
            sp_ch_case[k] = cat(A_ch_n @ b_k)
        # positions: the network fit restricted to this model's blocks
        meas_k = ([meas_p[0]] if use_sh else []) + [meas_p[1 + c] for c in sub]
        x_k, _, st_k = position_mc_net(
            P, beta_true, net, Lmax_sh, Rref, sig_sh_n,
            [q["chm"].sigma for q in pre_ch], list(sub), bulk,
            bounds=pos_bounds, n_mc=1, op_list=op_list, use_sh=use_sh,
            tm=tm, V=V, F=F, data_given=meas_k, return_status=True,
        )
        pos_status[k] = int(st_k[0])
        ch_k, _ = _ch_data(net, list(sub), op_list)
        f1 = _pos_forward_net(x_k[0], beta_true, bulk, Lmax_sh, Rref, ch_k, use_sh)
        f0 = _pos_forward_net(start, beta_true, bulk, Lmax_sh, Rref, ch_k, use_sh)
        r1_k = [m - f for m, f in zip(meas_k, f1)]
        r0_k = [m - f for m, f in zip(meas_k, f0)]
        if use_sh:
            pos_sh_case[k] = r0_k[0] - r1_k[0]
            r1_k, r0_k = r1_k[1:], r0_k[1:]
        if sub:
            full = [np.zeros(b - a) for a, b in zip(cuts[:-1], cuts[1:])]
            for c, r0c, r1c in zip(sub, r0_k, r1_k):
                full[c] = r0c - r1c
            pos_ch_case[k] = cat(np.concatenate(full))
    spectra["sh"]["model_case"] = sp_sh_case
    spectra["ch"]["model_case"] = sp_ch_case
    spectra["ch"]["cyl_case"] = cyl_case
    spectra_pos["sh"]["model_case"] = pos_sh_case
    spectra_pos["ch"]["model_case"] = pos_ch_case
    spectra_pos["ch"]["cyl_case"] = cyl_case
    spectra_pos["status"] = pos_status

    # ── REACH: where each model can see an anomaly at all ─────────────────
    # `G.reach_map` takes LISTS, so the whole network goes in as-is and the
    # CH information sums over the patches exactly as the joint fit does.
    sig_ch_nom = [q["chm"].sigma for q in pre_ch]
    reach = G.reach_map(
        bulk,
        [q["obs"] for q in pre_ch],
        [q["op"] for q in pre_ch],
        sig_ch_nom,
        sig_sh_n,
        Lmax_sh,
        Rref,
        V,
        F,
        tm,
        n=map_n,
    )
    # What TABLES 1-2's split design hides: one joint (β, p) Fisher per case at
    # the nominal interior, same blocks, same priors (see G.mass_position_coupling)
    J_nom = _pos_jacobian_net(
        P, beta_true, Lmax_sh, Rref, [(q["op"], q["obs"]) for q in pre_ch]
    )
    coupling = {}
    for k, (sub, use_sh) in case_config(list(tmm["cases"]), n_cyl).items():
        blocks = [(A_sh_n, J_nom[0], sig_sh_n)] if use_sh else []
        blocks += [(pre_ch[c]["A"], J_nom[1 + c], sig_ch_nom[c]) for c in sub]
        coupling[k] = G.mass_position_coupling(blocks, len(P))
    # POSITION reach, joint with the six like every other position result here;
    # the mass panel keeps pt1's lone test anomaly
    reach["sigma_pos"] = reach_position_joint(
        reach, P, beta_true, pre_ch, sig_sh_n, sig_ch_nom, Lmax_sh, Rref
    )

    # A single nominal interior, for the admissibility table
    a_min, d_surf, d_obs, b_max = G.admissibility(
        P, beta_true, beta_bulk, bulk.volume, np.vstack([c["obs"] for c in net]), tm
    )

    res = dict(
        V=V,
        F=F,
        Rb=Rb,
        net=net,
        names=names,
        P=P,
        beta_true=beta_true,
        bulk=bulk,
        beta_bulk=beta_bulk,
        n_cyl=n_cyl,
        cases=tmm["cases"],
        truth_mc=tmm,
        pos_err=pos_err,
        pos_sig=pos_sig,
        pos_corr=pos_corr,
        pos_swaps=pos_swaps,
        pos_fits=pos_fits,
        pos_spread=pos_spread,
        spectra=spectra,
        spectra_pos=spectra_pos,
        reach=reach,
        coupling=coupling,
        adm=dict(a_min=a_min, d_surf=d_surf, d_obs=d_obs, b_max=b_max),
        # not diagnostics: `sweep_lmax_sh` reads these back so the sweep runs on
        # the same configuration as the tables it extends
        Lmax_sh=Lmax_sh,
        step1=step1,
        ch_sets=ch_sets,
    )
    if verbose:
        results_report(res)
    make_plots(res, outdir=outdir)
    return res


# ═══════════════════════════════════════════════════════════════════════════
# REPORT  (figures carry no numbers; every quotable value is printed here)
# ═══════════════════════════════════════════════════════════════════════════


def _tex_num(v, nd=2):
    if v == 0 or not np.isfinite(v):
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    return rf"{v / 10 ** e:.{nd}f}\times10^{{{e}}}"


def _lognorm_fit(v):
    """
    (median, multiplicative sigma, KS p-value) of a log-normal fitted to `v` > 0.

    The SAME estimator `G.lognormal_overlay` draws, so the table and the curve on
    the figure describe one fit: mu = mean of log v, sigma = sd of log v, reported
    as the median exp(mu) and the MULTIPLICATIVE exp(sigma) — the 1-sigma band is
    [median/sigma, median*sigma], not median +/- sigma.

    The p-value is a Kolmogorov-Smirnov test of log v against the fitted normal,
    and it is worth reading before quoting a row.  At n = 600 per panel the
    log-normal is REJECTED in 11 of the 12 mass panels and 6 of the 12 position
    ones, so these fits are a summary of location and width — NOT a claim that
    the errors are log-normal.  Quote median and sigma; do not quote the shape.

    Two things drive it, both measured rather than assumed:

    SHAPE.  Both quantities are magnitudes and so are left-skewed in log, but by
    different amounts — skew(log|e|) = -1.53 against skew(log|Delta p|) = -0.92,
    where a log-normal needs 0.  The mass quantity is a SINGLE scalar |e| (one
    draw per interior), hence half-normal, with a shoulder at zero no log-normal
    follows; the position quantity is |Delta p|, a norm over THREE components,
    which self-averages and lands much closer.  With sigma held fixed, synthetic
    draws are rejected 95% of the time for |e| at n = 240 against 30% for
    |Delta p| — the shape difference is real, and it is why position still fares
    better here (6 of 12 rejected against 11 of 12).

    SAMPLE SIZE.  KS power grows with n, so this verdict is not portable.  The
    same synthetic |e| is rejected 26% of the time at n = 80 and 95% at n = 240.
    An earlier run at n = 240 (mass) against n = 80 (position) made position look
    uniformly log-normal; equalising both at 600 showed that was the smaller
    sample, not a better model.  That is why `run` now draws the same n for the
    two experiments.

    A third effect rescues individual panels: the observed value is sigma_i |z|,
    so a sigma that VARIES across interiors adds a normal term in log and drags
    the sum back toward normal.  Synthetically, |e| at n = 240 goes from 95%
    rejected at a sigma spread of x1.0 to 26% at x2.0 and 4% at x3.0.
    """
    v = np.asarray(v, float).ravel()
    lv = np.log(v[v > 0])
    ks = stats.kstest(lv, "norm", args=(lv.mean(), lv.std(ddof=1)))
    return float(np.exp(lv.mean())), float(np.exp(lv.std(ddof=1))), float(ks.pvalue)


def results_report(res):
    names, tmm, cases = res["names"], res["truth_mc"], res["cases"]
    ft, sig, bsig = res["beta_true"], tmm["sig"], tmm["bulk_sig"]
    net_k = cases[-1]
    print(f"\n{SEP}\n  RESULTS  (figures carry no numbers; quote from here)\n{SEP}")

    # ── TABLE 0 — are the truth anomalies physically realizable? ────────────
    adm = res["adm"]
    print(
        f"\n  TABLE 0 — physical admissibility of the truth anomalies "
        f"(excess ceiling Δρ/ρ = {G.EXCESS_CONTRAST:.2f})"
    )
    print(
        f"  {'anomaly':16s} {'β':>8} {'a_min':>8} {'to surf':>8} {'to obs':>8}"
        f" {'β_max':>9}  verdict"
    )
    for k, nm in enumerate(names):
        v = (
            "breaches the surface"
            if adm["a_min"][k] > adm["d_surf"][k]
            else (
                "field points inside it"
                if adm["a_min"][k] > adm["d_obs"][k]
                else "buried, clear of the data — exact"
            )
        )
        print(
            f"  {nm:16s} {ft[k]:+8.3f} {adm['a_min'][k]:8.3f} "
            f"{adm['d_surf'][k]:8.3f} {adm['d_obs'][k]:8.3f} "
            f"{adm['b_max'][k]:+9.4f}  {v}"
        )
    G.step1_table(res["step1"], [f"C{i}" for i in range(len(res["step1"]))])
    G.ch_set_table(res["ch_sets"], [f"C{i}" for i in range(len(res["ch_sets"]))])

    # ── TABLES 1 and 2 — mass fraction and position, one shape ─────────────
    # `G.perf_table` prints both, and prints them exactly as pt1 does: realized
    # RMS (what the bar charts and histograms plot) beside the analytic 1σ,
    # their ratio as the covariance check that used to be TABLE 1b, and a gain
    # ON EACH against SH alone — every configuration, not just the full network,
    # since choosing between the configurations is what this study is for.
    print(
        f"\n  TABLE 1 — mass fraction, {len(tmm['betas'])} truth interiors, error [-]"
    )
    Rm, Mm, Sm = G.perf_table(
        list(names) + ["BODY β̃ = 1−Σβ"],
        cases,
        {k: np.column_stack([tmm["dev"][k], tmm["dev_bulk"][k]]) for k in cases},
        {k: np.column_stack([sig[k], bsig[k]]) for k in cases},
        name_w=16,
        case_w=20,
    )
    g = np.median(sig[cases[0]] / sig[net_k], axis=0)
    print(
        f"  network gain vs SH, per-interior median:  min {g.min():.0f}×   median "
        f"{np.median(g):.0f}×   max {g.max():.0f}×"
    )

    pe, ps = res["pos_err"], res["pos_sig"]
    print(
        f"\n  TABLE 2 — anomaly position, {len(pe[cases[0]])} truth interiors,"
        f" error [LU]; all {3 * len(names)} coordinates fitted jointly"
    )
    Rp, Mp, Sp = G.perf_table(list(names), cases, pe, ps, name_w=16, case_w=20)
    print(
        "  position labels matched (pairs the data cannot order, |Δχ²| ≤ "
        + f"{LABEL_DCHI2:g}): "
        + ";  ".join(f"{k} {res['pos_swaps'][k]}" for k in cases)
        + f"  of {len(pe[cases[0]])}"
    )
    print(G.fit_counts_line(res["pos_fits"]))
    print(
        "  (the predicted column carries the isotropic position prior the fits'"
        " box\n  stands in for, so a model that cannot see an anomaly saturates"
        " rather than diverging)"
    )
    print(
        "\n  TABLE 2c — mass/position coupling, nominal interior (analytic Fisher):"
        "\n  TABLES 1-2 hold the other set at the truth; here β and p are free"
        " together.\n  ratio = free/known; 1.00 means the split design hides"
        " nothing for that row."
    )
    G.coupling_table(list(names), cases, res["coupling"], name_w=16, case_w=20)

    # ── TABLE 2b — the small-multiple panels' SHAPE ────────────────────────
    # TABLES 1 and 2 give every panel's location (RMS, median) and its gain;
    # what they cannot give is how WIDE each panel is, which is what decides
    # whether one draw from it can be trusted.  So this table drops the medians
    # it would otherwise repeat and keeps the spread alone — plus the gain on
    # the median, which is the same ratio as TABLE 1's, taken on the median
    # instead of the RMS, and sits a little above it because |e| is skewed.
    print(
        "\n  TABLE 2b — log-normal WIDTH of each panel of the histogram figures"
        f" ({len(tmm['betas'])} / {len(pe[cases[0]])} interiors)"
    )
    print(
        f"  {'quantity':14s} {'anomaly':16s} {'SH σx':>8} {'p':>6}"
        f" {'net σx':>8} {'p':>6} {'gain median':>12}"
    )
    for title, data in (
        ("mass fraction", {k: np.abs(tmm["dev"][k]) for k in cases}),
        ("position", pe),
    ):
        for i, nm in enumerate(names):
            ma, fa, pa = _lognorm_fit(data[cases[0]][:, i])
            mb, fb, pb = _lognorm_fit(data[net_k][:, i])
            print(
                f"  {title:14s} {nm:16s} {fa:8.2f} {pa:6.3f}"
                f" {fb:8.2f} {pb:6.3f} {G._gain(ma / mb):>12}"
            )
    print(
        "  p is a KS test of the fit; p < 0.05 rejects the log-normal.  At this n"
        " most rows\n  are rejected — |e| from one draw is half-normal and"
        " |Δp| is a 3-D norm, neither\n  log-normal.  Quote σx as a width and"
        " TABLES 1-2's median as a location, not the\n  shape (see"
        " `_lognorm_fit` for the measured skew, and why n must match between"
        " the two)."
    )

    # ── TABLE 3 — separability ─────────────────────────────────────────────
    # A component can be precisely determined and still be inseparable from its
    # neighbour: sigma and correlation answer different questions.
    cor = tmm["corr"]
    off = ~np.eye(len(names), dtype=bool)
    print(
        f"\n  TABLE 3 — separability: posterior |correlation| between anomalies"
        " (median over interiors)"
    )
    print(f"  {'observation model':22s} {'max |ρ|':>9} {'mean |ρ|':>10}   worst pair")
    for k in cases:
        M = cor[k]
        a, b = np.unravel_index(np.argmax(np.abs(M) * off), M.shape)
        print(
            f"  {k:22s} {np.abs(M[off]).max():9.3f} {np.abs(M[off]).mean():10.3f}"
            f"   {names[a]} <-> {names[b]}  ({M[a, b]:+.3f})"
        )
    MA, MB = cor[cases[0]], cor[net_k]
    a, b = np.unravel_index(np.argmax(np.abs(MA) * off), MA.shape)
    print(
        f"  worst SH pair {names[a]} <-> {names[b]}:"
        f" {MA[a, b]:+.3f} → {MB[a, b]:+.3f} with the network"
    )
    a, b = np.unravel_index(np.argmax(np.abs(MB) * off), MB.shape)
    print(
        f"  worst NETWORK pair {names[a]} <-> {names[b]}:"
        f" {MA[a, b]:+.3f} → {MB[a, b]:+.3f}"
        "   (near-surface data localizes across the line of sight, not along it)"
    )
    # the same question for the POSITION experiment, coordinate by coordinate:
    # the entries of the 18x18 map between DIFFERENT anomalies (an anomaly's own
    # x-y-z correlation says how its error ellipsoid is tilted, not whether it
    # can be told apart from a neighbour)
    cor_p = res["pos_corr"]
    xyz = [f"{n} {c}" for n in names for c in "xyz"]
    off3 = np.kron(off, np.ones((3, 3), dtype=bool))
    print(
        f"\n  TABLE 3b — position separability: posterior |correlation| between"
        " coordinates of different anomalies (median over interiors)"
    )
    print(f"  {'observation model':22s} {'max |ρ|':>9} {'mean |ρ|':>10}   worst pair")
    for k in cases:
        M = cor_p[k]
        a, b = np.unravel_index(np.argmax(np.abs(M) * off3), M.shape)
        print(
            f"  {k:22s} {np.abs(M[off3]).max():9.3f} {np.abs(M[off3]).mean():10.3f}"
            f"   {xyz[a]} <-> {xyz[b]}  ({M[a, b]:+.3f})"
        )

    # ── TABLE 4 — how much signal the joint fit consumes ───────────────────
    sp = res["spectra"]
    print("\n  TABLE 4 — data residuals at the nominal truth, whitened by σ")
    print(f"  {'observable':22s} {'PRE-fit RMS':>12} {'POST-fit RMS':>13}")
    for key, nm in (
        ("sh", f"SH (degree {G.SH_LMIN}..L)"),
        ("ch_obs", f"CH ({res['n_cyl']} patches)"),
    ):
        d = sp[key]
        pre = np.sqrt(np.mean((d["data"] / d["sigma"]) ** 2))
        post = np.sqrt(np.mean(((d["data"] - d["model"]) / d["sigma"]) ** 2))
        print(f"  {nm:22s} {pre:12.2f} {post:13.2f}")
    print(
        "  (PRE = discrepancy-to-noise; POST ≈ 1 means the fit consumed the "
        "signal and σ is the right size)"
    )

    # ── LaTeX bodies ───────────────────────────────────────────────────────
    # ── TABLE 5 — reach: what each model can see, and where ───────────────
    rm = res["reach"]
    mk_cases = [G.SH_ONLY, G.CH_ONLY, G.SH_CH]
    lbl = {
        G.SH_ONLY: "SH",
        G.CH_ONLY: f"{res['n_cyl']}-CH",
        G.SH_CH: f"SH + {res['n_cyl']}-CH",
    }
    print("\n  TABLE 5 — reach: fraction of the body each model can see")
    print(f"  {'threshold σ_β':24s} " + " ".join(f"{lbl[k]:>14}" for k in mk_cases))
    for thr in G.REACH_LEVELS_MASS:
        cells = []
        for k in mk_cases:
            v = rm["sigma"][k]
            ok = np.isfinite(v)
            cells.append(f"{100.0 * np.sum(v[ok] < thr) / max(1, ok.sum()):13.1f}%")
        print(f"  {'below ' + f'{thr:.0e}':24s} " + " ".join(f"{c:>14}" for c in cells))
    a_, b_ = rm["sigma"][G.SH_ONLY], rm["sigma"][G.CH_ONLY]
    ok = np.isfinite(a_) & np.isfinite(b_)
    ratio = (b_ / a_)[ok]
    G._reach_gain_row(rm["sigma"], mk_cases, G.SH_ONLY, w=24, cw=14, lbl=lbl)
    print(
        f"  {'dynamic range, best/worst':24s} "
        + " ".join(
            f"{G._gain(np.nanmax(v[np.isfinite(v)]) / np.nanmin(v[np.isfinite(v)])):>14}"
            for v in (rm["sigma"][k] for k in mk_cases)
        )
    )
    print(
        f"  ⇒ the network alone beats SH alone over "
        f"{100.0 * np.sum(ratio < 1) / ratio.size:.0f}% of the cross-section: up "
        f"to\n    {1.0 / ratio.min():.0f}× better under a patch, "
        + G._worst_clause(ratio, "in the gaps BETWEEN patches")
        + f".\n    Those gaps "
        f"are where the deep anomaly sits, which is why adding patches never\n"
        f"    turns it into an easy case."
    )
    # ── TABLE 5b — the same reach, for POSITION ───────────────────────────
    rp = rm["sigma_pos"]
    print(
        f"\n  TABLE 5b — reach, position: fraction of the body where a test "
        f"anomaly (β = {rm['beta_test']:.2f}), located jointly with the six, "
        "is placed to"
    )
    print(f"  {'threshold 1σ |Δp| [LU]':24s} " + " ".join(f"{lbl[k]:>14}" for k in mk_cases))
    for thr in G.REACH_LEVELS_POS:
        cells = []
        for k in mk_cases:
            v = rp[k]
            ok = np.isfinite(v)
            cells.append(f"{100.0 * np.sum(v[ok] < thr) / max(1, ok.sum()):13.1f}%")
        print(f"  {'below ' + f'{thr:.0e}':24s} " + " ".join(f"{c:>14}" for c in cells))
    G._reach_gain_row(rp, mk_cases, G.SH_ONLY, w=24, cw=14, lbl=lbl)
    a_, b_ = rp[G.SH_ONLY], rp[G.CH_ONLY]
    ok = np.isfinite(a_) & np.isfinite(b_)
    ratio = (b_ / a_)[ok]
    print(
        f"  ⇒ the network alone places it better than SH alone over "
        f"{100.0 * np.sum(ratio < 1) / ratio.size:.0f}% of the cross-section: "
        f"up to\n    {1.0 / ratio.min():.0f}× better under a patch, "
        + G._worst_clause(ratio, "in the gaps")
        + "."
    )

    print(f"\n{'-' * 74}\n  LaTeX tabular bodies\n{'-' * 74}")
    # The paper's Tables 5-6 verbatim: the same llcccccc layout as pt1's (and
    # the same helper), one sub-row per model, every model with its own gains.
    lab = dict(zip(cases, ["(A) SH", "(B) 6-CH", "(C) SH+1", "(D) SH+2", "(E) SH+6-CH"]))
    # Sentence case as in the paper ("East lobe"), numerals kept ("West lobe II")
    sent = lambda n: " ".join(
        [w if i == 0 or w.isupper() else w.lower() for i, w in enumerate(n.split())]
    )
    rows = [sent(n) for n in names]
    for cap, rws, R, M, S in (
        ("% Table 5 — network mass fraction", rows + [r"Bulk $\tilde\beta$"], Rm, Mm, Sm),
        ("% Table 6 — network position [LU]", rows, Rp, Mp, Sp),
    ):
        print(f"  {cap}")
        G.tex_perf_rows(rws, cases, R, M, S, labels=lab, num=lambda v: f"${_tex_num(v)}$")


# ═══════════════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════════════


def make_plots(res, outdir=FIG_DIR):
    """
    Three figures, in pt1's conventions: PDF, no numbers in titles (the tables
    carry them), bracketed units on every axis, "(MC)" wherever a quantity comes
    from sampling, and the analytic 1-sigma drawn on top of the realized error
    so bar-vs-tick is a visible consistency check.
    """
    os.makedirs(outdir, exist_ok=True)

    V, F, P, net, names = res["V"], res["F"], res["P"], res["net"], res["names"]
    n_cyl, cases, tmm = res["n_cyl"], res["cases"], res["truth_mc"]
    ft, bulk = res["beta_true"], res["bulk"]
    net_k = cases[-1]
    rms = lambda M: np.sqrt(np.mean(np.asarray(M) ** 2, axis=0))
    lab = [n.replace(" ", "\n", 1) for n in names]  # full name, wrapped once

    # ---- FIG 1: geometry ---------------------------------------------------
    # Geometry only, at pt1's fig-1 size.  The mass budget lived here as a
    # second panel; the truth beta_j and beta~ are in TABLE 0/1 instead.
    # pt1's scene (`G.geometry_scene`): stone shape model with the anomalies
    # under its translucent skin, six cylinders, each tagged past its far end
    # (never on the tube), the names placed where they fit.  Balls at 0.85 of
    # pt1's size: six of them, and full size they hide the shape.
    tags = [
        (c["surf"] + 0.42 * c["dir"], f"C{i_c} ({_axis_label(c['site'])})")
        for i_c, c in enumerate(net)
    ]
    G.geometry_scene(
        V, F, P, ft, names, [c["cyl"] for c in net],
        os.path.join(outdir, "global_pt2_fig1_geometry.pdf"),
        tags=tags, ball=0.85, fs=FIG.FS_NOTE, ncol=3,
    )

    # ---- FIG 1b: Bouguer map of the truth interior -------------------------
    # Same construction as pt1's, six anomalies instead of three and every
    # cylinder of the network marked: it shows at a glance which parts of the
    # surface the network covers and which heterogeneity sits under them.
    # both evaluation surfaces, as in pt1
    for _at, _stem in (
        ("sphere", "fig1b_bouguer_sphere"),
        ("surface", "fig1c_bouguer_surface"),
    ):
        G.bouguer_map(
            ft,
            P,
            bulk,
            V,
            outdir,
            "global_pt2_" + _stem + ".pdf",
            names=names,
            marks=[c["cyl"].center for c in net],
            at=_at,
            F=F,
        )

    # ---- FIG 2 / FIG 3: the two experiments, drawn identically -------------
    # Specular by construction: same four observation models, same bar chart,
    # same pooled histogram with a log-normal fit.  Read them side by side and
    # the only difference is what is being recovered — mass or position.  Bars
    # and histogram go to separate files, so each experiment is two figures.
    # One colour per model, shared by the bar panels and the histograms so a
    # reader carries the key from one figure to the next.  CH-only takes the
    # spare purple; every previously existing case keeps the colour it had.
    colmap = dict(zip(cases, CASE_COLORS))

    def _cases_panel(ax, vals, pred, ylabel, title):
        """Bars per anomaly across the four models; ticks = analytic 1σ if given."""
        n = len(vals[cases[0]])
        x = np.arange(n, dtype=float) * 1.25
        # BARS ORDERED BY SIZE, tallest first — and by ONE ordering shared by
        # every group, ranked on the median across the anomalies.  Sorting each
        # group on its own values would staircase each of them, but the same
        # model would then sit in a different slot in each group and nothing
        # could be read across the panel.  In `case_blocks` order the CH-only
        # bar interrupts the descent, which is what made the panel look
        # unsorted; the legend follows the drawing order, so the key reads as
        # the ranking too.
        order = sorted(cases, key=lambda k: -float(np.median(vals[k])))
        # five models per group now, so the bars narrow and the offsets are
        # generated rather than written out
        w = 1.05 / len(order)
        offs = (np.arange(len(order)) - (len(order) - 1) / 2) * w
        for k, off in zip(order, offs):
            ax.bar(x + off, vals[k], w, color=colmap[k], edgecolor="w", lw=0.3,
                   label=k, zorder=2)
            if pred is not None:
                ax.plot(
                    x + off, pred[k], "_", ms=4.2, mew=1.0, color="k", ls="none", zorder=6
                )
        if pred is not None:
            ax.plot(
                [],
                [],
                "_",
                ms=4.2,
                mew=1.0,
                color="k",
                ls="none",
                label=r"Analytic 1$\sigma$",
            )
        # No per-group "N×" gain label any more: on a log axis the gap between
        # the first and last bar IS the gain, the tables print it to two digits,
        # and the label had to be centred over the shortest bar of its group,
        # where it competed with the bar beside it.
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(
            lab + ([r"BODY $\tilde\beta$"] if n > len(lab) else []),
        )
        ax.tick_params(axis="x", labelsize=FIG.FS_NOTE, length=0)
        ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        # key above the axes, in the drawing order (= the ranking)
        FIG.legend_above(ax, ncol=6, fontsize=FIG.FS_NOTE, handlelength=1.2,
                         columnspacing=1.0)

    def _hist_panel(series, show, xlabel, fname):
        """
        Error distribution per anomaly, one curve per model in `show`.

        SMALL MULTIPLES, not one pooled histogram.  Pooling the six anomalies
        into a single set of curves is correct but unreadable: their sigmas span
        ~15x under SH against ~3.6x under the network, so the pooled SH curve is a
        six-component mixture ~x3.0 wide from the mixing alone.  With the
        single-draw term (x3.04) on top, each pooled curve spans ~x4.8 while the
        curves are only ~7x apart, and the separation the bar panel reports reads
        as overlap.
        One cell per anomaly removes the mixing term: inside a cell every case
        refers to the SAME sigma, so the shift between them IS that anomaly's
        gain, printed in the corner.  The shared x-axis keeps the anomaly-to-
        anomaly offsets visible as the groups sliding left and right.

        `show` is a SUBSET of the models, not all of them: the bar panel carries
        all five, but five overlapping histograms per cell is mud.  The three
        that earn a curve are the two single-observable models and the full
        network — the intermediate 1-CH and 2-CH configurations differ from the
        network by less than the single-draw scatter, so they would add ink
        without adding a distinguishable curve.
        """
        # LEFT LIMIT from a percentile, not from the minimum.  With one draw per
        # interior the plotted quantity is |e|, and |e| reaches arbitrarily close
        # to zero on a lucky draw; one such draw would stretch the log axis over
        # a decade of empty space.
        arrs = {k: np.asarray(series[k]) for k in show}
        lo = min(np.percentile(arrs[k], 2) for k in show)
        hi = max(arrs[k].max() for k in show) * 1.2
        bins = np.logspace(np.log10(lo), np.log10(hi), 26)
        # line style per case, because the log-normal overlays are all black:
        # the histograms carry the colour, the fits carry the dash pattern
        ls_of = dict(zip(show, ("-", ":", "--", "-.", (0, (3, 1, 1, 1)))))
        # Compact stand-ins for the corner box, where three full model names
        # ("SH + 6-CH") will not fit in a small multiple — compact, but the
        # cylinder count stays: a bare "CH" reads as ONE cylinder.  The joint
        # case is "SH+6-CH", NOT "net": that was its name back when only two models were
        # drawn and only one of them carried the network, and it stopped being
        # unambiguous the moment CH-only — which is equally the network — joined
        # the panel.  Named per case rather than by position, and anything not
        # in the map keeps its full name, so adding a model cannot silently
        # relabel another one.
        n_c = res["n_cyl"]
        _short = {cases[0]: "SH", cases[1]: f"{n_c}-CH", cases[-1]: f"SH+{n_c}-CH"}
        short = {k: _short.get(k, k) for k in show}
        fig, axs = plt.subplots(
            2, 3, figsize=(G.PAGE_W, 3.15), sharex=True, sharey=True, layout="constrained"
        )
        cmax = 0.0
        handles = {}
        for i, (ax, nm) in enumerate(zip(axs.ravel(), names)):
            txt = []
            for r_, k in enumerate(show):
                c, _ = np.histogram(np.clip(arrs[k][:, i], lo, None), bins=bins)
                cmax = max(cmax, c.max())
                h = FIG.hist_step(ax, np.clip(arrs[k][:, i], lo, None), bins, colmap[k],
                                  zorder=2 + r_)
                # log-normal fitted to each cell separately; the per-cell
                # values go in the corner box, the key carries the styles
                med, fac = G.lognormal_overlay(
                    ax, arrs[k][:, i], bins, FIG.shade(colmap[k], 0.35), ls=ls_of[k]
                )
                ln = ax.get_lines()[-1]
                ln.set_label("_nolegend_")
                handles.setdefault(k, (h, ln))
                ex = int(np.floor(np.log10(abs(med))))
                txt.append(
                    rf"{short[k]}: $\mu={med / 10 ** ex:.2f}\times10^{{{ex}}}$,"
                    rf" $\sigma=\times{fac:.2f}$"
                )
            ax.set_title(nm, fontsize=FIG.FS_TEXT, loc="left")
            ax.text(
                0.03,
                0.96,
                "\n".join(txt),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=FIG.FS_SMALL,
                linespacing=1.3,
                bbox=FIG.BOX,
                zorder=10,
            )
            ax.set_xscale("log")
            ax.grid(True, axis="y")
            ax.set_axisbelow(True)
        # headroom for the corner box (the axes share y, so one call sets all)
        axs[0, 0].set_ylim(0, cmax * 1.95)
        for ax in axs[-1]:
            ax.set_xlabel(xlabel)
        fig.supylabel(f"Truth Interiors  (of {len(arrs[show[0]])})  [-]",
                      fontsize=FIG.FS_LABEL)
        fig.legend(
            [handles[k] for k in show], [short[k] for k in show],
            loc="outside upper center", ncol=len(show), frameon=False,
            fontsize=FIG.FS_NOTE, handlelength=2.6,
            title="Histogram and Log-Normal Fit", title_fontsize=FIG.FS_NOTE,
            handler_map={tuple: mpl.legend_handler.HandlerTuple(ndivide=None, pad=0.0)},
        )
        G._savefig(fig, os.path.join(outdir, fname), fit=True, bbox_inches="tight")

    # FIG 2 — MASS FRACTIONS
    real, pred = {}, {}
    for k in cases:
        real[k] = np.append(rms(tmm["dev"][k]), rms(tmm["dev_bulk"][k]))
        pred[k] = np.append(rms(tmm["sig"][k]), rms(tmm["bulk_sig"][k]))
    fig, ax = plt.subplots(figsize=FS_BAR)
    _cases_panel(
        ax,
        real,
        pred,
        r"Mass-Fraction RMS Error  [-]  (MC)",
        "Each added patch constrains the anomalies it covers",
    )
    _save(fig, outdir, "global_pt2_fig2_massratio_bars.pdf")

    # one value per (interior, anomaly): with a single draw per interior that is
    # just |e|, and `dev[k]` is already (n_truth, n_anom).  NOT a mean over
    # axis 1 -- that axis is the ANOMALIES now, not the noise draws.
    per_truth = {k: np.abs(tmm["dev"][k]) for k in cases}
    # SH alone, the network alone, and the two together — see `_hist_panel`
    hist_show = [cases[0], cases[1], cases[-1]]
    _hist_panel(
        per_truth,
        hist_show,
        r"Mass-Fraction Error $|\Delta\beta|$  [-]",
        "global_pt2_fig2_massratio_hist.pdf",
    )

    # FIG 3 — POSITIONS  (same two panels, same order, same two files)
    # ticks = TABLE 2's 1σ (pred) column: RMS over the interiors of each
    # anomaly's marginal 3x3 posterior_norm, the same reduction as fig 2
    pe, ps = res["pos_err"], res["pos_sig"]
    fig, ax = plt.subplots(figsize=FS_BAR)
    _cases_panel(
        ax,
        {k: rms(pe[k]) for k in cases},
        {k: rms(ps[k]) for k in cases},
        "Position RMS Error  [LU]  (MC)",
        "The same patches, recovering position instead of mass",
    )
    _save(fig, outdir, "global_pt2_fig3_position_bars.pdf")

    _hist_panel(
        pe,
        hist_show,
        r"Position Error $|\Delta\mathbf{p}|$  [LU]",
        "global_pt2_fig3_position_hist.pdf",
    )

    # ---- FIG 3b: REACH — where each model can see an anomaly at all --------
    # The same two figures as pt1 — a test anomaly's MASS 1σ and its POSITION
    # 1σ — drawn by the same `G.reach_panels`.  The position one is JOINT: the
    # test anomaly is located together with the six (`reach_position_joint`).  With a NETWORK the CH panel is
    # no longer one hot spot but several, and the GAPS between them are the
    # part worth looking at — they are where the deep anomaly lives, and why
    # it stays the hard case however many patches are added.
    rm = res["reach"]
    n_c = res["n_cyl"]
    # the network's own labels, not pt1's: "CH only" here means all of them
    titles = {
        G.SH_ONLY: G.SH_ONLY,
        G.CH_ONLY: f"{n_c}-CH",
        G.SH_CH: f"SH + {n_c}-CH",
    }
    cyls = [c["cyl"] for c in res["net"]]
    for maps, levels, ceiling, cbar_label, fname in (
        (
            rm["sigma"],
            G.REACH_LEVELS_MASS,
            G.PRIOR_SIGMA,
            r"Mass-Fraction 1$\sigma$  [-]",
            "global_pt2_fig3b_reach_map.pdf",
        ),
        (
            rm["sigma_pos"],
            G.REACH_LEVELS_POS,
            rm["pos_prior"],
            r"Position 1$\sigma$  [LU]",
            "global_pt2_fig3b_reach_map_position.pdf",
        ),
    ):
        # the DEEP anomaly (last) is the starred one: it is the case no patch
        # reaches, where pt1 stars the near-surface target
        G.reach_panels(
            maps,
            rm["x"],
            rm["z"],
            V,
            P,
            len(P) - 1,
            cyls,
            titles,
            levels,
            ceiling,
            cbar_label,
            os.path.join(outdir, fname),
            cyl_lw=1.1,
        )

    # ---- FIG 4: separability -----------------------------------------------
    # sigma says how WELL each anomaly is known; this says whether it can be
    # told APART from the others.  A component can be precise and still be
    # inseparable from its neighbour, which is the degeneracy real interior
    # models live with: every mass element contributes to every coefficient.
    # Median over interiors, elementwise: a summary for display, not a matrix
    # to invert.  It matters that this is a median — the correlation depends on
    # the truth through the relative-noise weights, and a single interior can be
    # far from typical (the nominal one puts Upper Face <-> Deep Interior at
    # -0.96, against a median of -0.28).
    cor = tmm["corr"]
    short = [n.replace(" ", "\n", 1) for n in names]
    # one file per observation model; with no shared layout to place them, the
    # x-label names the model that a left/right position used to imply.
    # CH-only earns a panel here for the same reason it earns a column in the
    # tables: separability is where the patches differ most from the global
    # field, because a patch breaks a degeneracy by SEEING one anomaly and not
    # its neighbour, which is a thing only local data can do.  The "sh"/"net"
    # file tags are the ones this figure has always written, so they are left
    # alone and CH-only takes "ch".
    for tag, k in zip(("sh", "ch", "net"), (cases[0], cases[1], net_k)):
        fig, ax = plt.subplots(figsize=FS_COR)
        M = cor[k]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for a in range(len(names)):
            for b in range(len(names)):
                if a == b:
                    continue
                ax.text(
                    b,
                    a,
                    f"{M[a, b]:+.2f}".replace("0.", "."),
                    ha="center",
                    va="center",
                    fontsize=FIG.FS_SMALL - 1,
                    color="w" if abs(M[a, b]) > 0.55 else "0.15",
                )
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=FIG.FS_SMALL - 0.5, rotation=45, ha="right",
                           rotation_mode="anchor")
        ax.set_yticklabels(short, fontsize=FIG.FS_SMALL - 0.5)
        ax.tick_params(length=0, pad=1.5)
        ax.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="w", lw=0.6)  # white cell separators
        ax.tick_params(which="minor", length=0)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_xlabel(k, fontsize=FIG.FS_TEXT, labelpad=2)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, aspect=25)
        cb.set_label("Posterior Correlation  [-]", fontsize=FIG.FS_NOTE)
        cb.ax.tick_params(labelsize=FIG.FS_SMALL - 0.5)
        cb.outline.set_linewidth(0.4)
        G._savefig(
            fig,
            os.path.join(outdir, f"global_pt2_fig4_separability_{tag}.pdf"),
            fit=True,
            bbox_inches="tight",
        )

    # ---- FIG 4b: separability of the POSITIONS ----------------------------
    # The same map for the position experiment, every coordinate of every
    # anomaly: 6 anomalies x (x, y, z) = 18 rows, body frame (x the long axis,
    # z the spin axis), so each entry and its sign read physically.  The 3x3
    # blocks on the diagonal are an anomaly's own coordinates — how its error
    # ellipsoid is tilted; the blocks off it are the separability, as in FIG 4.
    # Median over interiors, elementwise, as FIG 4.
    cor_p = res["pos_corr"]
    n3 = 3 * len(names)
    mid = 3 * np.arange(len(names)) + 1  # centre row/column of each anomaly
    for tag, k in zip(("sh", "ch", "net"), (cases[0], cases[1], net_k)):
        fig, ax = plt.subplots(figsize=FS_COR3)
        M = cor_p[k]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        for a in range(n3):
            for b in range(n3):
                if a == b:
                    continue
                ax.text(
                    b,
                    a,
                    f"{M[a, b]:+.2f}".replace("0.", "."),
                    ha="center",
                    va="center",
                    fontsize=3.4,
                    color="w" if abs(M[a, b]) > 0.55 else "0.15",
                )
        # two-level labels: the coordinate at every row, the anomaly once per
        # block, further out
        ax.set_xticks(range(n3))
        ax.set_yticks(range(n3))
        ax.set_xticklabels(list("xyz") * len(names), fontsize=4.5)
        ax.set_yticklabels(list("xyz") * len(names), fontsize=4.5)
        ax.tick_params(pad=1.5, length=0)
        for loc, axis in ((ax.secondary_xaxis("bottom"), "x"),
                          (ax.secondary_yaxis("left"), "y")):
            (loc.set_xticks if axis == "x" else loc.set_yticks)(mid, short)
            loc.tick_params(pad=8 if axis == "x" else 7, length=0,
                            labelsize=FIG.FS_SMALL - 0.5)
            for sp in loc.spines.values():
                sp.set_visible(False)
        ax.set_xticks(np.arange(n3 + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n3 + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="w", lw=0.3)  # white cell separators
        ax.tick_params(which="minor", length=0)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        for e in 3 * np.arange(1, len(names)) - 0.5:  # anomaly boundaries
            ax.axhline(e, color="0.2", lw=0.5)
            ax.axvline(e, color="0.2", lw=0.5)
        ax.set_xlabel(k, fontsize=FIG.FS_TEXT, labelpad=16)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, aspect=30)
        cb.set_label("Posterior Correlation  [-]", fontsize=FIG.FS_NOTE)
        cb.ax.tick_params(labelsize=FIG.FS_SMALL - 0.5)
        cb.outline.set_linewidth(0.4)
        G._savefig(
            fig,
            os.path.join(outdir, f"global_pt2_fig4b_separability_position_{tag}.pdf"),
            fit=True,
            bbox_inches="tight",
        )

    # ---- FIG 5: coefficient residuals, before and after the fit ------------
    # Same construction as pt1's coefficient figure.  Per-degree (SH) and
    # per-azimuthal-order / per-kR (CH) RMS of the residual WHITENED by the
    # group's own covariance (`G.whitened_group_rms`; 1 = the noise floor):
    #     PRE-fit  = measured - homogeneous          (the discrepancy + noise)
    #     POST-fit = measured - (homogeneous + A beta_hat)
    # A post-fit curve sitting on 1 says the fit has consumed the signal and
    # sigma is the right size.
    # The network's CH coefficients are POOLED into one curve set: every
    # cylinder carries the same (n_m, n_n) mode layout, so they group by
    # azimuthal order exactly as a single patch does in pt1.  Drawing the six
    # patches separately puts 18 curves on one axes and is unreadable; the
    # per-patch numbers, if wanted, are in TABLE 4.  The patches' step-1 noise
    # is independent, so the pooled group's Σ is block-diagonal over the
    # patches (`T` below) and the whitening never mixes two patches.
    sp = res["spectra"]
    Lmin, Lmax = sp["Lmin"], sp["Lmax"]
    sh_ok = G.sh_real_mask(Lmin, Lmax)
    def _groups(key):
        if key == "ch":  # pooled by m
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
        ("sh", r"SH Degree $n$  [-]"),
        ("ch", r"CH Azimuthal Order $m$  [-]"),
    ]
    # SH by degree and CH by order only, here and in fig 5b: per kR, PRE = POST
    # even whitened (pt1's fig 4 says why)
    # the MASS fit and the POSITION fit on the same measured coefficients, as
    # in pt1's fig 4
    for sp_k, stem in ((sp, "fig5_coefficients"), (res["spectra_pos"], "fig5_coefficients_position")):
        for key, xlab in fig4_keys:
            d = sp_k[key]
            pre, post = d["data"], d["data"] - d["model"]
            xs, gr = _groups(key)
            if key == "sh":  # the S̄_n0 slots are not coefficients
                gr = [g[sh_ok[g]] for g in gr]
                wr = lambda v: G.whitened_group_rms(v, gr, sigma=d["sigma"])
            else:
                wr = lambda v: G.whitened_group_rms(v, gr, T=d["T"])
            # drawn exactly as pt1 draws it (`G.coefficient_panel`)
            G.coefficient_panel(
                xs, wr(pre), wr(post), xlab,
                os.path.join(outdir, f"global_pt2_{stem}_{key}.pdf"),
            )

    # ---- FIG 5d: fig 5 for EVERY observation model (pt1's fig 4d) ---------
    # Ten fits: five models × (mass, position).  The SH panel carries the four
    # models with the SH block, the CH panel the four with CH, each model's CH
    # curve pooled over the cylinders that model fits (SH+1 its one, SH+2 its
    # two); the pre-fit curve pools all six.
    cases = list(res["cases"])
    n_cyl = sp["n_cyl"]
    short = dict(zip(cases, ("SH", f"{n_cyl}-CH", "SH+1", "SH+2", f"SH+{n_cyl}-CH")))
    colmap = dict(zip(cases, CASE_COLORS))
    mk = dict(zip(cases, ("o", "D", "^", "v", "s")))
    n_per = len(sp["ch_m"]) // n_cyl  # every cylinder carries the same mode layout
    assert n_per * n_cyl == len(sp["ch_m"])
    for sp_k, stem in ((sp, "fig5d_coefficients_mass"),
                       (res["spectra_pos"], "fig5d_coefficients_position")):
        for key, xlab in fig4_keys:
            d = sp_k[key]
            xs, gr = _groups(key)
            if key == "sh":
                gr = [g[sh_ok[g]] for g in gr]
                pre = G.whitened_group_rms(d["data"], gr, sigma=d["sigma"])
            else:
                pre = G.whitened_group_rms(d["data"], gr, T=d["T"])
            posts = []
            for k in cases:
                if k not in d["model_case"]:
                    continue
                res_k = d["data"] - d["model_case"][k]
                if key == "sh":
                    y = G.whitened_group_rms(res_k, gr, sigma=d["sigma"])
                else:  # only the rows of the cylinders this model fits
                    rows = np.concatenate(
                        [np.arange(c * n_per, (c + 1) * n_per) for c in d["cyl_case"][k]]
                    )
                    gk = [np.intersect1d(g, rows) for g in gr]
                    y = G.whitened_group_rms(res_k, gk, T=d["T"])
                posts.append((short[k], y, colmap[k], mk[k]))
            G.coefficient_panel_cases(
                xs, pre, posts, xlab,
                os.path.join(outdir, f"global_pt2_{stem}_{key}.pdf"), ncol=3,
            )

    # ---- FIG 5b: power spectrum of the MEASURED field, and its uncertainty ----
    # pt1's fig 4b (`G.power_spectrum_plot`): the whole measured coefficients
    # (body + anomalies + noise), as power per group.  The CH network is pooled
    # as in fig 5 and divided by n_cyl, so the CH curves are the MEAN
    # single-patch spectrum and sit on the same scale as pt1's one patch.
    sh_ok = G.sh_real_mask(Lmin, Lmax)
    psd_ylab = {
        "sh": r"Power per Degree  $\sum_m (\bar C_{nm}^2+\bar S_{nm}^2)$  [-]",
        "ch": "Power per Azimuthal Order  [-]",
    }
    for key, xlab in fig4_keys:
        d = sp[key]
        xs, gr = _groups(key)
        if key == "sh":
            gr = [g[sh_ok[g]] for g in gr]
        G.power_spectrum_plot(
            xs,
            gr,
            d["homog"] + d["data"],
            d["sigma"],
            xlab,
            psd_ylab[key],
            os.path.join(outdir, f"global_pt2_fig5b_psd_{key}.pdf"),
            scale=1.0 if key == "sh" else 1.0 / sp["n_cyl"],
            meas_label=(
                "Measured: Body + Anomalies + Noise"
                if key == "sh"
                else f"Measured: Body + Anomalies + Noise, Mean over {sp['n_cyl']} Patches"
            ),
        )

    # ---- FIG 5c: is each cylinder's step-1 CH set valid for the total field?
    G.step1_check_plot(
        res["step1"], [f"C{i}" for i in range(len(res["step1"]))],
        os.path.join(outdir, "global_pt2_fig5c_step1_check.pdf"),
    )


# ═══════════════════════════════════════════════════════════════════════════
# L_SH SWEEP — DOES THE NETWORK SURVIVE A BETTER GLOBAL FIELD?
# ═══════════════════════════════════════════════════════════════════════════
# pt1 asks this of ONE patch over ONE anomaly.  The network changes the
# question in a way worth separating out: a single patch can only ever help the
# anomaly beneath it, so as L_SH rises it is racing the global field on one
# target.  The network covers most of the body, and the anomaly it CANNOT cover
# — the deep one, with no patch above it — is precisely the one the global field
# is best at.  So the two curves should behave differently, and the interesting
# number is not whether the network keeps its edge on the covered anomalies
# (pt1 already says it does) but whether it keeps any edge on the deep one.
#
# Analytic throughout — the same Fisher covariances TABLE 1 quotes — so the
# whole sweep costs one `Bulk.stokes` call at the top degree.  Each degree
# carries its OD-budget σ, as in pt1.


# Weak Gaussian seed on every position coordinate, the position twin of
# `G.PRIOR_SIGMA`: about the body's half-length, so it only matters where the
# data leave a combination of positions unconstrained (SH alone at L_SH = 2, 3).
POS_PRIOR_SIGMA = 1.0  # LU
PRIOR_RATIO_THRESHOLD = 0.95  # flag less than or equal to 5% sigma reduction


def position_covariance_net(
    J_sh, J_ch, subset, sig_sh, sig_ch, use_sh=True, prior_sigma=POS_PRIOR_SIGMA
):
    """
    Linearized JOINT covariance (3N x 3N) of every anomaly position, from SH plus
    the cylinders in `subset` — the covariance of the fit `position_mc_net`
    actually runs, all positions free together, so the sweep and TABLE 2
    describe one estimator.  Anomaly j's 3x3 MARGINAL is the diagonal block
    [3j:3j+3]; inverting that block alone instead would be the conditional
    error, with the other anomalies pinned at the truth.

    J_sh (n_sh, 3N) and J_ch (a list, one (n_coef, 3N) per cylinder) are the
    unweighted partials from `_pos_jacobian_net`; the weights are applied here,
    per coefficient, exactly as in the fits.  The bulk term does not move with p
    and is absent from them.  `prior_sigma` seeds the information so an
    under-determined case still inverts — see `position_sigma_net`.
    """
    Fi = np.eye(J_ch[0].shape[1] if len(J_ch) else J_sh.shape[1]) / prior_sigma**2
    if use_sh:
        Jw = J_sh / sig_sh[:, None]
        Fi = Fi + Jw.T @ Jw
    for k in subset:
        Jw = J_ch[k] / sig_ch[k][:, None]
        Fi = Fi + Jw.T @ Jw
    return np.linalg.inv(Fi)


def position_sigma_net(
    J_sh,
    J_ch,
    subset,
    sig_sh,
    sig_ch,
    use_sh=True,
    ratio_threshold=PRIOR_RATIO_THRESHOLD,
):
    """
    Per-anomaly position 1σ — `G.posterior_norm` of its MARGINAL 3x3 block of
    the joint covariance — and a prior-dominated flag.  Compute the covariance
    once and compare R = sigma / G.POS_PRIOR_NORM with `ratio_threshold`.
    A NORM on |Δp|, which is what TABLE 2 quotes and what the Monte Carlo
    measures; the isotropic coordinate prior is compared as the same norm.
    R near one means little uncertainty reduction; R much smaller than one
    means substantial reduction.  This summarizes each anomaly's position,
    rather than flagging its three coordinates separately.
    Returns (sigma (N,), prior_bound (N,) bool).
    """
    C = position_covariance_net(
        J_sh,
        J_ch,
        subset,
        sig_sh,
        sig_ch,
        use_sh,
        prior_sigma=POS_PRIOR_SIGMA,
    )
    sigma = np.array(
        [
            G.posterior_norm(C[3 * j : 3 * j + 3, 3 * j : 3 * j + 3])
            for j in range(len(C) // 3)
        ]
    )
    return sigma, sigma / G.POS_PRIOR_NORM >= ratio_threshold


def sweep_lmax_sh(res, L_values=None):
    """
    Mass-fraction and position 1-sigma for all four observation models as L_SH
    walks up, each degree at its own OD-budget σ.  The position sigma is each
    anomaly's marginal from the JOINT covariance, all positions free.  Geometry
    and truth come out of `res`, so the sweep and TABLE 1 describe one experiment.
    """
    net, P, beta_true, bulk = res["net"], res["P"], res["beta_true"], res["bulk"]
    n_cyl = res["n_cyl"]
    Rref, keys = res["Rb"], list(res["cases"])
    # 2..9: the plateau is established by then, and `Bulk.stokes` is a
    # quadrature whose Gauss order grows with Lmax (20 s at 14, two minutes
    # at 22).
    L_values = list(range(2, 10)) if L_values is None else list(L_values)
    Ltop = max(L_values)

    # ONE quadrature at the top degree, then sliced — the SH packing runs
    # strictly degree by degree, so the first G._sh_count(L) rows ARE the
    # degree-L truncation.  See the same note in pt1.
    cs_top = bulk.stokes(G.SH_LMIN, Ltop, Rref)
    A_sh_top = G.A_stokes(P, G.SH_LMIN, Ltop, Rref) - cs_top[:, None]
    sig_sh_top = G.sh_noise(len(cs_top), Rref, cyls=[c["cyl"] for c in net])

    # nothing about the network depends on L_SH — that is the comparison
    pre = precompute_ch(P, bulk, net)
    sig_ch = [q["chm"].sigma for q in pre]
    # the models as (cylinders, uses SH), so the mass covariance and the position
    # covariance below cannot drift apart on what a case means
    cfg = case_config(keys, n_cyl)
    # Position partials, likewise: independent of L_SH except through the SH
    # truncation, which slices them exactly as it slices A_sh_top.
    J_sh_top = _pos_jacobian_net(P, beta_true, Ltop, Rref, [], use_sh=True)[0]
    J_ch = _pos_jacobian_net(
        P, beta_true, Ltop, Rref, [(q["op"], q["obs"]) for q in pre], use_sh=False
    )
    # the two anomalies the sweep is really about: one under a patch, and the
    # deep one no patch reaches
    i_cov, i_deep = 0, len(P) - 1

    mass = {k: [] for k in keys}
    mass_prior = {k: [] for k in keys}
    pos = {k: [] for k in keys}
    pos_prior = {k: [] for k in keys}
    ncf = []
    for L in L_values:
        k_n = G._sh_count(L)
        A_sh, sig_sh = A_sh_top[:k_n], sig_sh_top[:k_n]
        for k in keys:
            idx_k, use_sh_k = cfg[k]
            blocks = ([(A_sh, sig_sh)] if use_sh_k else []) + [
                (pre[c]["A"], sig_ch[c]) for c in idx_k
            ]
            m_sig = G.posterior_sigma(
                G.mass_fraction_covariance(blocks, prior_sigma=G.PRIOR_SIGMA)
            )
            mass[k].append(m_sig)
            mass_prior[k].append(m_sig / G.PRIOR_SIGMA >= PRIOR_RATIO_THRESHOLD)
            # the JOINT position covariance, all anomalies free — the
            # linearized twin of TABLE 2's fit
            p_sig, p_pr = position_sigma_net(
                J_sh_top[:k_n],
                J_ch,
                idx_k,
                sig_sh,
                sig_ch,
                use_sh_k,
                ratio_threshold=PRIOR_RATIO_THRESHOLD,
            )
            pos[k].append(p_sig)
            pos_prior[k].append(p_pr)
        ncf.append(k_n)
    return dict(
        L=np.array(L_values),
        mass={k: np.array(v) for k, v in mass.items()},  # (n_L, n_anom)
        # Marginal uncertainty reduction: R near one is flagged "prior".
        mass_prior_ratio={k: np.array(v) / G.PRIOR_SIGMA for k, v in mass.items()},
        mass_prior={k: np.array(v) for k, v in mass_prior.items()},
        pos={k: np.array(v) for k, v in pos.items()},  # (n_L, n_anom)
        pos_prior_ratio={k: np.array(v) / G.POS_PRIOR_NORM for k, v in pos.items()},
        pos_prior={k: np.array(v) for k, v in pos_prior.items()},
        n_coef=np.array(ncf),
        keys=keys,
        names=res["names"],
        i_cov=i_cov,
        i_deep=i_deep,
        n_cyl=n_cyl,
        L_nominal=res["Lmax_sh"],
        prior_ratio_threshold=PRIOR_RATIO_THRESHOLD,
    )


def sweep_report(sw):
    """The sweep's numbers, in the same voice as `results_report`."""
    L, keys, names = sw["L"], sw["keys"], sw["names"]
    Ln = sw["L_nominal"]
    i_nom = int(np.argmin(np.abs(L - Ln)))
    sh_k, net_k = keys[0], keys[-1]
    print(f"\n{SEP}")
    print("  TABLE 6 — L_SH sweep: does the network survive a better global field?")
    print(SEP)
    print(
        f"  covered anomaly: {names[sw['i_cov']]} | deep anomaly: "
        f"{names[sw['i_deep']]}"
    )
    print(f"  {sw['n_cyl']} cylinders, CH normalized, step 1 LS; σ from the Doppler OD budget")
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
    print(
        f"  {'L':>3} {'n_coef':>7} | {'σβ covered':>14} {'gain':>7} | "
        f"{'σβ deep':>12} {'gain':>7} | {'pos deep [LU]':>14} {'gain':>7}"
    )
    mc_s, mc_n = d["mass"][sh_k][:, sw["i_cov"]], d["mass"][net_k][:, sw["i_cov"]]
    md_s, md_n = d["mass"][sh_k][:, sw["i_deep"]], d["mass"][net_k][:, sw["i_deep"]]
    pd_s = d["pos"][sh_k][:, sw["i_deep"]]
    pd_n = d["pos"][net_k][:, sw["i_deep"]]
    bad = (
        d["mass_prior"][sh_k][:, sw["i_cov"]]
        | d["mass_prior"][sh_k][:, sw["i_deep"]]
        | d["pos_prior"][sh_k][:, sw["i_deep"]]
    )
    for i, Li in enumerate(L):
        mark = "  <- main run" if i == i_nom else ""
        if bad[i]:
            mark = "  (*)" + mark
        print(
            f"  {Li:3d} {d['n_coef'][i]:7d} | {mc_n[i]:14.2e} "
            f"{G._gain(mc_s[i] / mc_n[i]):>7} | {md_n[i]:12.2e} "
            f"{G._gain(md_s[i] / md_n[i]):>7} | {pd_n[i]:14.2e} "
            f"{G._gain(pd_s[i] / pd_n[i]):>7}{mark}"
        )
    if bad.any():
        print(
            "  (*) At least one displayed SH-only sigma remains near its "
            "prior sigma;\n      the corresponding gain uses a "
            "prior-dominated baseline."
        )
    # CH-only is FLAT in L — it has no SH block to extend — so it is a fixed
    # bar the global field is trying to clear.  Quoted rather than given a
    # column: the table is already eight wide.
    ch_k = keys[1]
    print(
        f"  [{ch_k}, flat in L: covered {d['mass'][ch_k][0, sw['i_cov']]:.2e}, "
        f"deep {d['mass'][ch_k][0, sw['i_deep']]:.2e}, "
        f"deep position {d['pos'][ch_k][0, sw['i_deep']]:.2e} LU]"
    )
    for lbl, cs, tv in (
        ("covered mass", mc_s, mc_n[i_nom]),
        ("deep mass", md_s, md_n[i_nom]),
        ("deep position", pd_s, pd_n[i_nom]),
    ):
        hit = G._first_reach(L, cs, tv)
        print(
            f"  => {lbl}: SH-only would need degree {hit:.1f} to match the "
            f"L={Ln} network ({tv:.2e})"
            if hit is not None
            else f"  => {lbl}: SH-only does not reach the L={Ln} network "
            f"({tv:.2e}) at any degree up to {L[-1]}"
        )
    # the whole point of a NETWORK: how the benefit is distributed over the body
    d0 = sw
    print(f"\n  per-anomaly mass gain, SH-only / {net_k}")
    print(f"  {'anomaly':22s} {f'L={L[0]}':>9} {f'L={L[i_nom]}':>9} {f'L={L[-1]}':>9}")
    for j, nm in enumerate(names):
        g = d0["mass"][sh_k][:, j] / d0["mass"][net_k][:, j]
        pr = d0["mass_prior"][sh_k][:, j]
        tag = "  <- no patch above it" if j == sw["i_deep"] else ""
        cells = "".join(
            f"{G._gain(g[i]):>9}" if not pr[i] else f"{'(prior)':>9s}"
            for i in (0, i_nom, -1)
        )
        print(f"  {nm:22s}{cells}{tag}")


def make_sweep_plots(sw, outdir=FIG_DIR):
    """
    Posterior/prior sigma ratios R of the mass fraction and the position
    against L_SH.  One file per quantity, one cell per anomaly with every model
    in each cell, and ONE y range across the pair.

    NO GAIN PANELS.  They plotted ratios of curves already on these axes, which
    is the same information twice over — with SH-only drawn in every cell the
    reader takes the ratio off the gap.  TABLE 6 quotes the crossings.
    """
    os.makedirs(outdir, exist_ok=True)
    L, keys, names = sw["L"], sw["keys"], sw["names"]
    Ln = sw["L_nominal"]
    d_main = sw
    # the case colours pt2 uses everywhere else (see fig 2's colmap)
    # CH-only takes the spare purple; every previously existing case keeps
    # the colour a reader already knows it by.
    colmap = dict(zip(keys, CASE_COLORS))
    mk = dict(zip(keys, ("o", "D", "^", "v", "s")))

    def _grid(getter, ylab, fname, gain=False, ylim=None, flags=None, prior_ratio=False):
        """One cell per ANOMALY, every model drawn in each (`G.lsh_ratio_grid`)."""
        G.lsh_ratio_grid(
            L, Ln, names, keys, colmap, mk, keys[1],
            lambda k, j: getter(d_main, k, j), lambda k, j: flags(d_main, k, j),
            ylab, os.path.join(outdir, fname), ylim, sw["prior_ratio_threshold"],
            ncol_legend=4,
        )

    # EVERY degree is drawn, the prior-bound ones included, and tagged
    _mass_prior_g = lambda d, k, j: d["mass_prior"][k][:, j]
    _pos_prior_g = lambda d, k, j: d["pos_prior"][k][:, j]
    _mass_ratio_g = lambda d, k, j: d["mass_prior_ratio"][k][:, j]
    _pos_ratio_g = lambda d, k, j: d["pos_prior_ratio"][k][:, j]

    # ONE y range across the pair so mass and position can be read side by
    # side; R is dimensionless throughout.
    def _span(getter, gain):
        v = []
        for k in keys:
            for j in range(len(names)):
                y = np.asarray(getter(d_main, k, j), float)
                if gain:
                    y = np.asarray(getter(d_main, keys[0], j), float) / y
                v.append(y)
        v = np.concatenate(v)
        v = v[np.isfinite(v) & (v > 0)]
        return (0.6 * v.min(), 1.9 * v.max())

    mass_ratio_lim = _span(_mass_ratio_g, False)
    pos_ratio_lim = _span(_pos_ratio_g, False)
    ratio_lim = (
        min(mass_ratio_lim[0], pos_ratio_lim[0]),
        max(1.2, mass_ratio_lim[1], pos_ratio_lim[1]),
    )
    _grid(
        _mass_ratio_g,
        r"Mass-Fraction $R = \sigma_{\mathrm{post}} / \sigma_{\mathrm{prior}}$  [-]",
        "global_pt2_fig6c_lsh_mass_prior_ratio.pdf",
        ylim=ratio_lim,
        flags=_mass_prior_g,
        prior_ratio=True,
    )
    _grid(
        _pos_ratio_g,
        r"Position $R = \sigma_{\mathrm{post}} / \sigma_{\mathrm{prior}}$  [-]",
        "global_pt2_fig6d_lsh_position_prior_ratio.pdf",
        ylim=ratio_lim,
        flags=_pos_prior_g,
        prior_ratio=True,
    )


def budget_sweep_net(res, settings=G.BUDGET_SWEEP):
    """
    TABLE 7 for the network (pt1's `budget_sweep`, same settings): analytic
    mass and position σ at the nominal interior for SH, the network alone and
    SH + network, each OD budget rebuilding step 1 for every cylinder.  Masses
    with positions known, positions with masses known, as in the L_SH sweep.
    """
    net, P, beta_true, bulk = res["net"], res["P"], res["beta_true"], res["bulk"]
    n_cyl, Rref, Lmax = res["n_cyl"], res["Rb"], res["Lmax_sh"]
    keys = list(res["cases"])
    keys = [keys[0], keys[1], keys[-1]]  # SH, network alone, SH + network
    cfg = case_config(list(res["cases"]), n_cyl)
    cyls = [c["cyl"] for c in net]
    A_sh = G.A_stokes_contrast(P, bulk, G.SH_LMIN, Lmax, Rref)
    J_sh = _pos_jacobian_net(P, beta_true, Lmax, Rref, [], use_sh=True)[0]
    rows = []
    for label, kw in settings:
        with G.budget_override(**kw):
            pre = precompute_ch(P, bulk, net)
            sig_ch = [q["chm"].sigma for q in pre]
            sig_sh = G.sh_noise(A_sh.shape[0], Rref, cyls=cyls)
            J_ch = _pos_jacobian_net(
                P, beta_true, Lmax, Rref, [(q["op"], q["obs"]) for q in pre], use_sh=False
            )
            mass, pos = {}, {}
            for k in keys:
                idx_k, use_sh_k = cfg[k]
                blocks = ([(A_sh, sig_sh)] if use_sh_k else []) + [
                    (pre[c]["A"], sig_ch[c]) for c in idx_k
                ]
                mass[k] = G.posterior_sigma(
                    G.mass_fraction_covariance(blocks, prior_sigma=G.PRIOR_SIGMA)
                )
                pos[k] = position_sigma_net(J_sh, J_ch, idx_k, sig_sh, sig_ch, use_sh_k)[0]
            b = G.sh_budget(Rref, cyls)
            rows.append(dict(
                label=label, changed=next(iter(kw), None), days=b["days"],
                sa_sh=b["sigma_a_ugal"],
                sg_ch=float(np.median([q["chm"].budget["sigma_g_ugal"] for q in pre])),
                mass=mass, pos=pos,
            ))
    return dict(rows=rows, names=res["names"], target=0, cases=tuple(keys))


if __name__ == "__main__":
    res = run(
        Lmax_sh=6,
        n_cyl=6,
        # equal counts on purpose: the log-normal KS test in TABLE 2b gains
        # power with n, so mass and position must be judged on the same n
        n_truth_m=400,  # truth interiors for the mass experiment
        n_truth_p=400,  # truth interiors for the position experiment
        pos_spread=0.06,
        outdir=FIG_DIR,
        verbose=True,
    )
    # The L_SH sweep extends TABLE 1 along one axis, so it runs on the
    # experiment that produced it rather than rebuilding its own network.
    sw = sweep_lmax_sh(res)
    sweep_report(sw)
    make_sweep_plots(sw, outdir=FIG_DIR)
    # TABLE 7: printed only, no figure; σ_g CH is the median over the cylinders
    G.budget_sweep_report(
        budget_sweep_net(res), i_deep=len(res["P"]) - 1, ch_label=f"{res['n_cyl']}-CH"
    )

    print(f"\nSaved to {FIG_DIR}/ (one file per panel):")
    for _f in (
        "global_pt2_fig1_geometry.pdf",
        "global_pt2_fig1b_bouguer_sphere.pdf",
        "global_pt2_fig1c_bouguer_surface.pdf",
        "global_pt2_fig2_massratio_bars.pdf",
        "global_pt2_fig2_massratio_hist.pdf",
        "global_pt2_fig3_position_bars.pdf",
        "global_pt2_fig3_position_hist.pdf",
        "global_pt2_fig3b_reach_map.pdf",
        "global_pt2_fig3b_reach_map_position.pdf",
        "global_pt2_fig4_separability_sh.pdf",
        "global_pt2_fig4_separability_ch.pdf",
        "global_pt2_fig4_separability_net.pdf",
        "global_pt2_fig4b_separability_position_sh.pdf",
        "global_pt2_fig4b_separability_position_ch.pdf",
        "global_pt2_fig4b_separability_position_net.pdf",
        "global_pt2_fig5_coefficients_sh.pdf",
        "global_pt2_fig5_coefficients_ch.pdf",
        "global_pt2_fig5_coefficients_position_sh.pdf",
        "global_pt2_fig5_coefficients_position_ch.pdf",
        "global_pt2_fig5b_psd_sh.pdf",
        "global_pt2_fig5b_psd_ch.pdf",
        "global_pt2_fig5c_step1_check.pdf",
        "global_pt2_fig6c_lsh_mass_prior_ratio.pdf",
        "global_pt2_fig6d_lsh_position_prior_ratio.pdf",
    ):
        print("  " + _f)
    print("Done.")
    # every figure at once, the sweep ones included: `make_plots` used to
    # call this itself, before `make_sweep_plots` had drawn anything.  Skipped
    # headless (MPLBACKEND=Agg), where it can only warn.
    if mpl.get_backend().lower() != "agg":
        plt.show()
