"""
Bennu Pre-TAG / Post-TAG — Cylindrical Harmonic Gravity Fitting
===============================================================
Estimates the mass moved by the OSIRIS-REx TAG event from the *difference* of
cylindrical-harmonic coefficients fitted before and after TAG, and validates it
against the geometric ground truth (the DTM height change itself).  Units are
selected by the module-level `MODE` switch: "SI" (m, kg, s) or "NORM" (L_REF,
RHO_REF, G = 1).  The fit (acceleration rows only, plain least squares) is the
same in either system.

Scope: a REQUIREMENT study
--------------------------
OSIRIS-REx could not have measured this.  Its Doppler on the two TAG passes
gives √Σ_ΔM ≈ 1e4 × |ΔM| (`tag_doppler_budget`, printed for comparison), and
it never hovered.  The question asked here is what a FUTURE gravimetric survey
of a sampling site would need: a gravimeter-carrying spacecraft hovering at
GRAV_N_STATIONS stations ~1 m above the terrain, before and after the event,
σ_st per component per station.  `station_requirement` turns the result into
the (σ_st, N_st) a 3σ / 5σ detection needs, and `hover_requirement` into the
navigation precision and survey time that σ_st implies.  The DTMs before and
after the event are INPUTS, as they were for OSIRIS-REx: they place the
cylinder and the sheet plane, and with them gravity measures the DENSITY of
the moved material, ρ = ΔM/ΔV_DTM (the bulk density is only the synthetic
truth).

Input data
----------
`Bennu_preTag.obj` / `Bennu_afterTag.obj` are local DTM patches of the
Nightingale site (~44 x 44 m, heights 0..9.5 m, y-up, metres).  They are scan
products — holes, a detached bottom plate, slightly different extents — so NOT
usable as closed polyhedra without rebuilding.

Pipeline
--------
1.  Extract the terrain sheet from each OBJ, rotate to z-up.
2.  Rasterise both onto ONE common (x, y) grid -> h_pre, h_post.  A common grid
    guarantees a common frame, so walls/bottom cancel exactly in the pre/post
    difference (per-mesh centring/scaling would corrupt Δg).
3.  Rebuild each state as a watertight "slab" polyhedron (top = terrain, bottom
    z = 0, side walls) -> valid input for the Tsoulis/Werner method.
4.  Locate the TAG crater from Δh = h_post − h_pre and centre the analysis
    cylinder there; the expansion plane (the "sheet") sits at the signed
    vertical centroid of the differential slab inside the footprint.  This
    puts the thin-sheet reference at the centre of the mass that moved rather
    than above it at the mean pre-TAG terrain height.  Field points are drawn
    UNIFORMLY over the
    cylinder's vacuum volume — constant density per unit volume, no coordinate
    over-sampled (see `make_cylinder_field_points`) — with a lower bound that
    follows the LOCAL terrain (small clearance, point-by-point).  The plane
    sits inside the terrain's height range, so inside the crater bowl a few
    points fall slightly BELOW it (zp ≈ −0.2 m at worst for the default draws);
    exp(−k zp) stays bounded there because k_max·|zp| is small.
5.  Evaluate polyhedral gravity (U, g) at identical field points for both
    states (polyhedral_gravity: U > 0, g = +∇U, verified).
6.  Plain least-squares fit of the normalized CH coefficients per state —
    the basis of the GLOBAL scripts, UNCHANGED (ch_normalized: α = 100,
    unit-RMS columns, one radial mode per kR* ∈ {¼, ½, 1, …, 8}, orders
    m < 6: 110 coefficients) — identical design matrix -> ΔC = C_post − C_pre.
    No cutoff and no prior: every direction is kept (`ls_operator`).  The
    fitted field is the TOTAL field a gravimeter reads: the meshed patch plus
    Bennu's bulk (`bennu_bulk_field`, a point mass GM = 4.892 m³/s² at the
    mean radius below the site; the centrifugal term is known from the spin
    state, is not harmonic, and is removed before the fit).  LS being linear,
    ΔC equals the fit of the difference field: every static source — the
    bulk, the slab's artificial walls and floor — cancels EXACTLY in ΔC, which
    is why only the local patch needs meshing.  The fit uses the ACCELERATION
    rows only (gρ, gφ, gz); the potential is never observed.  Step 1
    (`step1_check`, fig8) checks each epoch's fit at held-out points against
    two criteria: GLOBAL's (max |g_CH − g|/|g| < 1 %) and a noise criterion
    (held-out RMS model error per component < σ_st, so no cross-validation
    against real stations could see it).  GLOBAL's m < 6 passes both at every
    station draw tested (table at CH_M_MAX), so nothing in the basis is tuned
    on this case.  Caveat: the cancellation assumes the Δh map captures ALL
    the mass that moved — ejecta beyond the meshed patch is not counted
    (`unmodelled_terms` bounds its leakage).
7.  Wahr-like inversion of ΔC -> ΔM and Δσ(ρ,φ), from the ONE fit on the
    N_field points of step 5 — not an average of fits on smaller draws
    (note in Section 5b).
8.  Geometric ground truth: ΔM_true = ρ_bulk ∫∫ Δh dA over the footprint,
    Δσ_true = ρ_bulk Δh — a direct validation of the inversion.
9.  Uncertainty: white noise on each epoch's stations.  The field points ARE
    the stations (N_field = GRAV_N_STATIONS per epoch, the same stations
    re-flown after the event), each carrying σ_st per component from the
    HYPOTHETICAL hovering gravimeter (tag_gravimeter_budget), carried
    exactly through the same LS fit, Σ_ΔCS = 2 σ_st² (AᵀA)⁻¹
    (field_sample_covariance).  Nothing is assumed about how the epochs'
    coefficient errors correlate, and a static background cannot change it.
    Σ_ΔCS is propagated exactly to ΔM and Δσ.
10. Monte Carlo draws ΔCS from N(CS_post-CS_pre, Σ_ΔCS), with fixed geometry,
    and inverts those coefficient realizations.  It checks the propagated
    noise dispersion, not the terrain, truncation or thin-sheet model bias.

11. Systematics and robustness (Section 4c): the ΔM error split into basis,
    sheet-height and slab-thickness terms (`systematic_budget`); ΔM against
    the sheet plane (`plane_sensitivity`); the whole pipeline re-run over
    station draws, site-centre offsets, clearance, R* and H
    (`robustness_study`); the terms the synthetic leaves out
    (`unmodelled_terms`).

Invariance
----------
The normalization and α change the coefficient VALUES only.  Plain LS is
invariant to column scaling and k = kR*/R* fixes the functions, so ΔM, the
map, Σ_ΔM and step 1 are the same for any α and any column normalization;
so is fig2c, which plots ΔC whitened per order (any rescaling inside an
order cancels in ΔC_mᵀ Σ_mm⁻¹ ΔC_m).  The sheet plane z0 is different:
moving it by δ rescales the coefficients exactly, c → c e^{−kδ}, and leaves
the FIELD unchanged, but the thin-sheet inversion puts the mass at z0, so ΔM
does depend on it (`plane_sensitivity`).

Formulae
--------
Basis (solves Laplace for sources below the sheet plane z = z0; normalized
as in ch_normalized):
    U(ρ,φ,z) = Σ c_mn φ̃_mn,  φ̃_mn = J_m(k_mn ρ) e^{−k_mn(z−z0)} {cos mφ, sin mφ} / N_mn
    k_mn = j_{m,n} / (α R*),  α = 100,  N_mn = |J_{m+1}(j_mn)| / √(2 − δ_m0)
    per order m < 6, the zeros j_mn nearest α·kR* for kR* ∈ {¼, ½, 1, …, 8}

Gradients (g = +∇U, attraction convention, matches polyhedral_gravity), per
cos column (sin column: cos → sin, −sin → +cos):
    g_ρ = ∂U/∂ρ      =  k J'_m(kρ) e^{−k(z−z0)} cos mφ / N
    g_φ = (1/ρ)∂U/∂φ = −(m/ρ) J_m(kρ) e^{−k(z−z0)} sin mφ / N
    g_z = ∂U/∂z      = −k J_m(kρ) e^{−k(z−z0)} cos mφ / N

Thin-sheet (Wahr-like) inversion — a surface-density mode σ_mn J_m(kρ) e^{imφ}
on z = z0 generates, for z > z0, U = (2πG σ_mn/k) J_m(kρ) e^{imφ} e^{−k(z−z0)},
hence σ_mn = k_mn c_mn / (2πG N_mn) and
    Δσ(ρ,φ) = Σ k/(2πG N) J_m(kρ) [ΔC cos mφ | ΔC sin mφ]
    ΔM(ρ<R*) = ∫Δσ dA = (R*/G) Σ_{m=0} J_1(k R*)/N · ΔC
(using ∫_0^{R*} J_0(kρ) ρ dρ = (R*/k) J_1(k R*); only m = 0 survives ∫dφ).
Both are dimensionally consistent in either unit system.
"""

import numpy as np
import trimesh
from scipy.special import jv as BesselJ, jvp
from scipy.interpolate import (
    LinearNDInterpolator,
    NearestNDInterpolator,
    RegularGridInterpolator,
)
import matplotlib.pyplot as plt
import matplotlib as mpl
import os as _os, sys as _sys  # shared modules live in <repo>/common
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "common"))
if __name__ == "__main__" and _os.path.isdir(_os.path.join(_ROOT, "common")):
    _os.chdir(_ROOT)  # data paths are relative to the repo root (not in a copy run elsewhere)
import figstyle as FIG  # shared figure style (MCMC journal look)
import ch_normalized as CHN  # the normalized CH basis of the GLOBAL scripts
from polyhedral_gravity import Polyhedron, PolyhedronIntegrity, GravityEvaluable
import time, os, io, warnings

# Reuse the GLOBAL experiment's step-1 check and its Doppler rule.
# Import before this module's rcParams setup so its plotting defaults win here.
from global_pt1 import (
    step1_check_plot,
    whitened_group_rms,
    STEP1_TOL,
    doppler_accel_sigma,
    budget_override,
    OD_DT_COUNT,
)

# ── physical constants (SI) ────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════
# UNIT SYSTEM — the one switch that decides how the whole script computes
# ═══════════════════════════════════════════════════════════════════════════
# "SI"   : metres, kilograms, seconds; G carries its physical value.
# "NORM" : dimensionless.  Three choices fix the system —
#             L_REF    the length unit, the analysis cylinder radius, so R* = 1
#                      and every length reads "in cylinder radii";
#             RHO_REF  the density unit, Bennu's bulk density, so rho_bulk = 1;
#             G = 1    the gravitational constant absorbed into the field scale.
#          Then  x~ = x/L,  M~ = M/(rho L^3),  sigma~ = sigma/(rho L),
#                U~ = U/(G rho L^2),  g~ = g/(G rho L),  and Poisson's equation
#          becomes lap U~ = -4 pi rho~.  That single substitution is what strips
#          G out of the inversion, the surface-density functional and the mass
#          functional.  The physical formulae transform consistently, and so
#          does the fit (acceleration rows only, plain LS).
MODE = "SI"  # "SI" or "NORM"

G_SI = 6.67430e-11  # [m³/kg/s²]  the physical constant, always
RHO_BULK_SI = 1190.0  # [kg/m³]  Bennu bulk density (Lauretta et al. 2019)
R_STAR_SI = 8.0  # [m]  the cylinder radius, and NORM's length unit
UGAL = 1.0e-8  # 1 µGal = 1e-8 m/s²  (SI only; see ACC_SCALE below)

# ── TAG Doppler budget (Section 4b, tag_doppler_budget) ────────────────────
# GLOBAL's rule, unchanged (doppler_accel_sigma): one acceleration estimate
# per free-fall track segment of length h flown at speed v, τ = h/v,
#     σ_a = √12 σ_v √Δt / τ^1.5   (⊕ the unmodelled floor TAG_SIGMA_SA,
#     OSIRIS-REx's 1e-9 m/s², pinned here since GLOBAL's nominal is NEAR's
#     1e-8: negligible either way, the TAG σ_a is Doppler-limited),
# with σ_v = TAG_SIGMA_V = 0.1 mm/s per 60 s count, set here and not taken from
# GLOBAL (whose 0.03 mm/s is NEAR's) — the OSIRIS-REx X-band value (1σ,
# "slightly conservative" against the 0.0733 mm/s radio-science requirement;
# Lauretta et al. 2017, Space Sci. Rev. 212, 925).  The only passes through
# the R* × H cylinder are those of the TAG sequence itself (Lauretta et al.
# 2022, Science 377, 285):
#   pre  — the last leg of the descent after Matchpoint (~54 m), vertical at
#          10 cm/s (10.05 cm/s at contact);
#   post — the departure at 40 cm/s after the back-away burn.  The thrusters
#          fired from 6 s to ~30 s after contact, so free fall starts a few
#          metres up: booking the whole H at 40 cm/s is generous.
# The two rehearsals turned back at ~75 m and ~40 m, and no later pass came
# below kilometres, so one pass per epoch is the whole data set.  Each pass
# is ONE segment, h = H (the longest segment the cylinder allows; σ_a falls
# as τ^-1.5, so splitting it only loses).
TAG_V_PASS = (0.10, 0.40)  # m/s: pre (descent), post (back-away)
TAG_N_PASS = (1, 1)  # passes through the cylinder: pre, post

# ── Gravimeter budget (Section 4b, tag_gravimeter_budget) ──────────────────
# With the Doppler budget above ΔM is ~10⁴× below the noise, so the analysis
# assumes a HYPOTHETICAL onboard gravimeter.  An accelerometer measures the
# specific force only: in free fall it reads ZERO gravity.  It senses g while
# the spacecraft HOVERS — the thrust nulling gravity, the station held by
# LIDAR / optical navigation — as g = a_nav − f_acc, the navigated kinematic
# acceleration minus the measured specific force (thrust, SRP, outgassing all
# sit in f_acc, so they do not bias g).  GRAV_SIGMA_UGAL per component per
# station covers both terms; 1 µGal ≈ 1 nano-g, the sensitivity class of the
# Hera/Juventas surface gravimeter GRASS (ESA).  The FIELD POINTS ARE THE
# STATIONS: GRAV_N_STATIONS per epoch, the same ones re-flown after the event,
# each with σ_st on every component — no spreading of a few stations' worth
# of information over a denser fit grid (that rule assumed a uniform cover a
# finite survey does not have, and was optimistic by ~20 % in √Σ_ΔM at m < 6).
# √Σ_ΔM ∝ GRAV_SIGMA_UGAL exactly; `station_requirement` gives it against
# N_st, and `hover_requirement` what σ_st asks of the navigation:
#     a_nav from a quadratic fit to n = T·f position fixes over a hover of T,
#     σ_a = σ_x √(720/n) / T²   ⇒   σ_x = σ_st T² √(n/720),
# 1.9 cm per fix at 1 Hz over 20 min for 1 µGal, i.e. 56 days of hovering 1 m
# above the boulders for 2000 stations × 2 epochs.  The accelerometer's bias
# must also be stable to σ_st over a station, and the thruster plumes must
# not move the regolith being measured: requirements, not modelled here.
# Station count (m < 6, 1 m clearance, 8 station draws each, 1 µGal):
#     stations per epoch      1000          2000          4000
#     √Σ_ΔM / |ΔM_true|       32 %          22 %          14 %
#     ΔM / true − 1      −3.4 ± 5.4 %  −0.8 ± 4.0 %   0.0 ± 3.2 %   (mean ± draw scatter)
#     map RMSE              14.1 %        13.3 %        12.9 %
#     survey (2 epochs)       28 d          56 d         111 d
# At 1000 the detection is not robust (4 of 8 draws at 2.7–2.8σ); 2000 puts
# it at ~4.5–5σ for twice the hovering.  The truth-error gains are small: the
# ~9 % flat-sheet systematic (`systematic_budget`) does not fall with N_st.
GRAV_SIGMA_UGAL = 1.0  # µGal per component per hover station
GRAV_N_STATIONS = 2000  # hover stations per epoch = field points of the fit
HOVER_T_MIN = 20.0  # [min] hover per station (hover_requirement)
HOVER_FIX_HZ = 1.0  # [Hz] position fixes during a hover (hover_requirement)

# ── Bennu's bulk field and spin (step 1, `unmodelled_terms`) ───────────────
# The gravimeter reads the TOTAL field, which the bulk asteroid dominates
# (~8000 µGal against ~100 µGal from the meshed patch).  It is static, so it
# cancels exactly in ΔC; it matters only for step 1, which must test the
# field a gravimeter would actually see (GLOBAL tests its whole field too).
# A point mass at the centre of mass is enough at 16 m from the surface.
# GM: Scheeres et al. (2019, Nature Astronomy 3, 352); mean radius 245 m
# (Barnouin et al. 2019, Nature Geoscience 12, 247).  The spin period and
# the site latitude (Nightingale, 56° N) size the centrifugal term — known
# from the spin state, removed before any fit (it is NOT harmonic:
# ∇·g_c = 2ω², so no CH set can carry it), and static, so it cancels too.
BENNU_GM_SI = 4.892  # [m³/s²]
BENNU_R_SITE_SI = 245.0  # [m] centre of mass to the site
BENNU_SPIN_H = 4.296  # [h] sidereal rotation period
SITE_LAT_DEG = 56.0  # [deg] Nightingale

if MODE == "NORM":
    L_REF, RHO_REF, G_W = R_STAR_SI, RHO_BULK_SI, 1.0
elif MODE == "SI":
    L_REF, RHO_REF, G_W = 1.0, 1.0, G_SI
else:
    raise ValueError(f"MODE must be 'SI' or 'NORM', got {MODE!r}")

RHO_BULK = RHO_BULK_SI / RHO_REF  # 1190 in SI, exactly 1 in NORM
PREFIX = "bennu_tag_" if MODE == "SI" else "bennu_tag_norm_"
FIG_DIR = "figures/bennu_tag"  # this script's figures

# multiply a working-unit quantity by these to get SI back
TO_SI = dict(
    length=L_REF,
    area=L_REF**2,
    volume=L_REF**3,
    density=RHO_REF,
    mass=RHO_REF * L_REF**3,
    surface_density=RHO_REF * L_REF,
    # U~ = U/(G rho L^2) and g~ = g/(G rho L); in SI every factor is 1 already
    potential=1.0 if MODE == "SI" else G_SI * RHO_REF * L_REF**2,
    acceleration=1.0 if MODE == "SI" else G_SI * RHO_REF * L_REF,
    wavenumber=1.0 / L_REF,
)

# unit strings for labels and prints: empty in NORM, where nothing has units
ACC_SCALE = UGAL if MODE == "SI" else 1.0

# Unit strings.  _U is PLAIN TEXT, for the terminal; _UL is the same set in
# mathtext, for figure labels.  Both collapse to "-" in NORM, where nothing in
# the computation carries a unit.
if MODE == "SI":
    _U = dict(
        len="m",
        mass="kg",
        sd="kg/m²",
        dens="kg/m³",
        pot="m²/s²",
        accraw="m/s²",
        acc="µGal",
        k="1/m",
    )
    _UL = dict(
        len="m",
        mass="kg",
        sd=r"kg/m$^2$",
        dens=r"kg/m$^3$",
        pot=r"m$^2$/s$^2$",
        accraw=r"m/s$^2$",
        acc=r"$\mu$Gal",
        k="1/m",
    )
else:
    _U = _UL = dict(
        len="-", mass="-", sd="-", dens="-", pot="-", accraw="-", acc="-", k="-"
    )

# ΔU over the TAG field is ~1e-7 m²/s².  Carrying that decade in the LABEL,
# the way µGal carries it for |Δg|, keeps matplotlib's floating "1e-7" offset
# text off the colourbar.
POT_SCALE = 1e-7 if MODE == "SI" else 1.0
_POT_LBL = rf"$10^{{-7}}$ {_UL['pot']}" if MODE == "SI" else _UL["pot"]

# Okabe-Ito, the colour-vision-deficiency-safe palette used by the GLOBAL
# scripts, in the same role order.
COLOR = [FIG.VERMILLION, FIG.ORANGE, FIG.BLUE, FIG.GREEN, FIG.PURPLE, FIG.SKY]
ACCENT = FIG.WINE  # structural elements (the analysis cylinder), as in GLOBAL
CH_VIOLET = FIG.VIOLET  # the CH case colour of the GLOBAL scripts


# ── CH BASIS (Section 3) ────────────────────────────────────────────────────
# The normalized basis of the GLOBAL scripts (ch_normalized), UNCHANGED:
# α = 100, unit-RMS columns, per order the Bessel zero nearest α·kR for every
# kR in CHN.KR_SET (¼, ½, 1 … 8), orders m = 0 … CH_M_MAX − 1 with
# CH_M_MAX = 6.  Fitted by plain least squares, like pt1/pt2: no cutoff, no
# prior, every direction kept.  Step 1 (`step1_check`) must pass on the TOTAL
# field (patch + Bennu's bulk, the field a gravimeter reads) with two
# criteria: GLOBAL's max |g_CH − g|/|g| < 1 %, and a held-out RMS model error
# per component below σ_st = GRAV_SIGMA_UGAL, so a cross-validation against
# real stations could not see it.  Measured on the __main__ setup (1 m
# clearance, 1000 stations, 8 station draws, 3000 held-out points; map RMSE
# in % of max|Δσ_true|; σ_ΔM at 1 µGal per station; at 2000 stations m < 6
# gives a model error of 0.61 µGal on the worst draw):
#     orders m <          2      3      4      5      6      8     10     14
#     coefficients       30     50     70     90    110    150    190    270
#     max |Δg|/|g|    0.53%  0.41%  0.38%  0.25%  0.18%  0.29%  0.23%  0.32%  (worst draw)
#     model err [µGal] 3.19   2.48   1.49   0.99   0.70   0.74   0.69   0.82  (RMS, worst draw)
#     ΔM / true − 1    +12%    +3%    −1%    +1%    −3%    −2%    −1%    −3%  (mean of 8)
#       scatter (1σ)    12%     9%    12%     8%     5%     6%     4%     3%  (station draws)
#     √Σ_ΔM / |ΔM|      21%    26%    29%    31%    32%    35%    37%    45%
#     map RMSE           14%    14%    14%    14%    14%    17%    17%    24%
# GLOBAL's 1 % criterion passes for every m; the noise criterion first passes
# at m < 5, by 1 % on the worst draw; GLOBAL's m < 6 passes with a 30 %
# margin and is the set used.  More orders do not lower the model error (it
# plateaus at ~0.6–0.8 µGal, set by the radial kR set) but do raise √Σ_ΔM and
# spoil the map: the high orders live at the rim, where the terrain stands up
# to 2.9 m above the sheet plane and the flat-sheet inversion amplifies them.
# (The earlier choice, m < 14, came from step 1 on the PATCH field alone — a
# local slab with artificial walls and floor that no gravimeter would see.)
# The set is sized for THIS cylinder: at R* = 6 m or H = 20 m the m < 6 model
# error exceeds σ_st (2.0 / 1.4 µGal) and the orders would have to be re-chosen
# (robustness study).
# Extending kR past 8 (to 12, 16, 24) ruins ΔM (ΔM/true 0.0–0.6): those modes
# carry the terrain near field, not the sheet.
CH_ALPHA = CHN.ALPHA
CH_M_MAX = 6
CH_KR_SET = CHN.KR_SET

# ── TERRAIN REFINEMENT (Section 4a) ─────────────────────────────────────────
# `wahr_invert` assumes the moved mass is a sheet ON the plane z = z_sheet.
# It is not: the slab centroid z_c = (h_pre+h_post)/2 wanders ±1.25 m (1σ)
# about the plane, and each mode is amplified by e^{+k(z_c−z_sheet)}.  That
# height SPREAD — not a mean offset, the signed centroid already sits at
# z_sheet by construction — costs ~5 points of map error and −5 % of ΔM
# (`systematic_budget`, m < 6: the true map as a sheet on the plane inverts
# to 8.6 % RMSE, draped on the slab mid-surface to 13.5 %, the real slab to
# 14.2 %), and no choice of plane removes it (`plane_sensitivity`).
# MAP_REFINE_ITERS > 0 runs damped Richardson passes that use `wahr_invert`
# itself as the preconditioner and the KNOWN pre-TAG DTM as the sheet graph.
# ΔM is NOT touched: it stays the plain `wahr_invert` value of Section 6.
# `terrain_refine_map` records the per-pass map error and data residual of the
# run itself; fig6 plots them (see `plot_refinement`) — but only when a pass
# is kept.  The iteration is not a contraction for every basis: if a pass
# raises the data residual it stops and keeps the map before it (truth-free).
# On the normalized basis that happens at the FIRST pass, at m < 6
# (‖d − TΔσ‖/‖d‖ 0.33 → 0.44) as at m < 14 (0.29 → 2.7), so the run keeps the
# flat-sheet map and fig6 is not drawn.  Smaller damping (w = 0.1, 0.25) and a
# sheet extended to 1.5–2 R* diverge as well.  Solving the terrain-draped
# sheet directly — the same 110 sheet modes on the pre-TAG graph, plain LS
# instead of the iteration — is singular (condition 1e16, map RMSE 112 %):
# 1 m above the terrain the rim modes on the real surface are not separable
# without a prior, which this setup does not use.  The REPORTED map and ΔM
# are therefore the linear flat-sheet inverse of Section 6, and its error
# budget is measured instead (`systematic_budget`).
MAP_REFINE_ITERS = 8  # 0 disables the refinement (plain flat-sheet map)
MAP_REFINE_DAMPING = 0.5  # w = 1 oscillated on the old raw basis; 0.5 converged


# Figure style (fonts, printed sizes, colours, grids) comes from figstyle, shared
# with the GLOBAL scripts and the MCMC repository.
USE_TEX = FIG.USE_TEX
FONT_SCALE = 1.0  # legacy multiplier of explicit text sizes


SEP = "=" * 65
DASH = "─" * 65

# Diagnostic panels are standalone.  The basis sweep uses small multiples,
# as in GLOBAL_pt2, so different alpha values share axes and a colour scale.
# Drawn at the printed width (new-aiaa \textwidth times the include fraction),
# so 6-8 pt text prints at 6-8 pt.
PAGE_W = FIG.AIAA_TW  # [in]
FS = (0.55 * PAGE_W, 2.35)  # standalone panel (printed at 0.55 \textwidth)
FS_ROW = (PAGE_W, 2.35)  # one row of three equal-aspect maps, full width,
# their colour bars on top


# see the GLOBAL scripts: 3-D axis labels need a pad that tracks the font scale
LPAD3D = 6.0


def _save(fig, outdir, name, pad=None, bbox=None):
    """Tight-layout and tight-crop one standalone panel to `outdir/PREFIX+name`;
    no-op if outdir is None.  As in GLOBAL, except that constrained-layout
    figures (the basis-sweep small multiples) keep their own layout engine.

    No dpi here: `savefig.dpi` (300) is set in the rcParams block above, and only
    rasterized content (the 3-D surfaces, the rasterized maps) is affected.
    """
    if not outdir:
        return
    os.makedirs(outdir, exist_ok=True)
    if fig.get_layout_engine() is None and bbox is None:
        with warnings.catch_warnings():  # 3-D axes: "not compatible" is harmless
            warnings.simplefilter("ignore", UserWarning)
            fig.tight_layout()
    kw = {"pad_inches": pad} if pad is not None else {}
    if bbox is None:  # the crop is exactly the canvas width it prints at
        FIG.fit_width(fig, pad=pad)
    buf = io.BytesIO()
    fmt = os.path.splitext(name)[1][1:] or "pdf"
    fig.savefig(buf, format=fmt, bbox_inches="tight" if bbox is None else bbox, **kw)
    _write_bytes(os.path.join(outdir, PREFIX + name), buf.getvalue())


def _write_bytes(path, data, retries=3):
    """Write a rendered figure to disk in one call, via a temp file.

    Streaming savefig straight into this OneDrive (CloudStorage) folder can die
    with TimeoutError [Errno 60] while the file provider is busy, leaving a
    corrupt PDF and killing the run before plt.show().  Figures are rendered in
    memory, written to `path.part` and renamed; a busy provider is retried, and
    a final failure only warns so the remaining figures are still shown.
    """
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


def _polar_closed(A):
    """A polar-grid field (n_rho, n_phi) ready for a gouraud map: the azimuthal
    seam closed (φ wraps at 2π) and a centre row added at ρ = 0 (the ring mean),
    so the map has no pinhole inside the first ring."""
    A = np.column_stack([A, A[:, :1]])
    with warnings.catch_warnings():  # all-NaN first ring (masked error map)
        warnings.simplefilter("ignore", RuntimeWarning)
        c = np.nanmean(A[0])
    return np.vstack([np.full((1, A.shape[1]), c), A])


# GLOBAL figure conventions, shared by every panel below
CBAR = dict(pad=0.02, fraction=0.030)  # colour bar of a standalone map


def _cbar_top(fig, mappable, ax, label):
    """
    Colour bar ABOVE one panel of a three-panel row (figs 2, 3, 4), not at its
    side: the row then reads as three equal-width panels with every key on one
    line at the top, where fig 2's spectrum keeps its legend.  One-line labels:
    a bar on top has the panel's width for its label but little height.
    """
    # An INSET of the panel, not `colorbar(ax=...)`: constrained layout puts a
    # stolen-space bar outside the row's matched top margin, so in fig 2 —
    # whose third panel has a legend, not a bar — the bars floated a legend's
    # height above their maps.  As an inset the bar is part of the panel's own
    # decorations and sits a fixed gap above it, the width of the (equal-aspect)
    # map.
    # The label is the bar's TITLE, not its x label: an x label's width never
    # counts in an axes' tight box, so one wider than the bar (fig 4's ratio)
    # was cut off by the tight crop at the figure's edge; a title counts whole,
    # and the layout makes the room for it.
    cax = ax.inset_axes([0.0, 1.04, 1.0, 0.05])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticklocation="top")
    cax.set_title(label, fontsize=mpl.rcParams["axes.labelsize"], pad=5.5)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL)
    cb.locator = mpl.ticker.MaxNLocator(nbins=5)  # no crowded ticks along the top
    return cb


def _grid(ax, **kw):
    """The shared faint grid (major ticks only), behind the data."""
    ax.grid(True, **kw)
    ax.set_axisbelow(True)


def _sigma_shade(w):
    """Colour for the noise gradient under a coefficient spectrum, `w` running
    from 1 at the 3-sigma edge to 0 at the axis (GLOBAL `_sigma_shade`).

    A blend between two cool grey-blues rather than a matplotlib colormap: the
    ramp has to sit UNDER coloured data without competing with it, so both ends
    are desaturated and the span is narrow.
    """
    lo = np.array([0.760, 0.800, 0.870])  # near the axis, the darkest
    hi = np.array([0.945, 0.957, 0.976])  # at 3 sigma, almost white
    return tuple(lo + (hi - lo) * float(np.clip(w, 0.0, 1.0)))


def sigma_bands(ax, xs, y_sig, pad=0.4, labels=True):
    """Shade the 1σ, 2σ and 3σ noise levels under a coefficient spectrum and
    set the x-limits to match (GLOBAL `sigma_bands`, same figure grammar).

    Three flat grey bands, darkest at 1σ, with a hairline at 1, 2 and 3 sigma
    so the levels can be READ off, each named once just outside the right spine.

    Carried FLAT to the frame, `pad` beyond the first and last group: stopped
    at the groups, the fill left a blank strip at either end of the axis.
    """
    xs = np.asarray(xs, float)
    y_sig = np.asarray(y_sig, float)
    xe = np.r_[xs[0] - pad, xs, xs[-1] + pad]
    ye = np.r_[y_sig[0], y_sig, y_sig[-1]]
    # flat grey bands, darkest at 1 sigma (the MCMC repository's sigma spans)
    for k, g in ((3, "0.95"), (2, "0.91"), (1, "0.86")):
        ax.fill_between(xe, 0.0, k * ye, facecolor=g, edgecolor="none", zorder=1)
    for k in (3, 2, 1):
        ax.plot(xe, k * ye, color="0.7", lw=0.4, zorder=1)
        if not labels:  # placed later by `sigma_labels`, once the limits are final
            continue
        # outside the frame: inside, the label would sit on its own hairline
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


def sigma_labels(ax, y_edge, gap_pt=7.5):
    """
    Name the 1σ, 2σ, 3σ hairlines of `sigma_bands` just outside the right
    spine, pushed apart so they never overlap: on a log axis spanning many
    decades 2σ and 3σ are 0.18 decades apart, closer than a line of text.
    Call after the axis limits and the figure layout are final.
    """
    fig = ax.get_figure()
    fig.draw_without_rendering()  # settle the layout: positions are in pixels
    pt = fig.dpi / 72.0
    ys = [ax.transData.transform((0.0, k * y_edge))[1] for k in (1, 2, 3)]
    placed = []
    for y in ys:
        placed.append(max(y, placed[-1] + gap_pt * pt) if placed else y)
    for k, y, yp in zip((1, 2, 3), ys, placed):
        ax.annotate(
            rf"{k}$\sigma$",
            xy=(1.0, k * y_edge),
            xycoords=("axes fraction", "data"),
            xytext=(4, (yp - y) / pt),
            textcoords="offset points",
            fontsize=FIG.FS_NOTE,
            color="0.45",
            ha="left",
            va="center",
            annotation_clip=False,
        )


def hist_legend(ax, ncol=2):
    """Legend ABOVE the axes, never on the data (GLOBAL `hist_legend`)."""
    ax.legend(
        ncol=ncol,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),  # centred, sized by its content (expand overlaps at print size)
        borderaxespad=0.0,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.9,
    )


def _map(ax, X, Y, Z, cmap="RdBu_r", vmin=None, vmax=None, bold=0.0):
    """GLOBAL map: gouraud colour, thin black contours at ten equal steps, and
    one bold contour at `bold` (the zero of a signed field; None for none)."""
    c = ax.pcolormesh(
        X, Y, Z, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud", rasterized=True
    )
    lv = np.linspace(vmin, vmax, 11)[1:-1]
    if bold is not None:
        lv = lv[~np.isclose(lv, bold, atol=1e-9 * (vmax - vmin))]
    Zc = np.ma.masked_invalid(Z)
    ax.contour(X, Y, Zc, levels=lv, colors="k", linewidths=0.3, alpha=0.35, zorder=2)
    if bold is not None and Zc.min() < bold < Zc.max():
        ax.contour(
            X, Y, Zc, levels=[bold], colors="k", linewidths=0.9, alpha=0.8, zorder=2
        )
    return c


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 0 — DTM UTILITIES  (terrain extraction, common grid, slab rebuild)
# ═══════════════════════════════════════════════════════════════════════════


def load_terrain_points(path: str) -> np.ndarray:
    """
    Load a TAG-site OBJ and return the terrain-sheet vertices in a z-up
    working frame [m].

    The raw OBJs hold the terrain sheet, a detached flat bottom plate (~1920 m²
    at y=0) and thousands of scan fragments; only the largest-area component
    (the sheet) is kept.

    Frame change (x, y, z)_obj -> (x, −z, y): y-up -> z-up, a +90° rotation
    about X applied identically to both meshes — NO per-mesh centring or
    scaling, so pre and post stay in the SAME metric frame.
    """
    mesh = trimesh.load(path, force="mesh")
    comps = mesh.split(only_watertight=False)
    terrain = comps[np.argmax([c.area for c in comps])]
    # The one line in the script that touches a physical unit.  The OBJ is in
    # metres; everything after this is in working units.  It is a single COMMON
    # factor applied identically to both epochs, so unlike a per-mesh centring
    # it cannot corrupt the pre/post difference.  L_REF = 1 in SI mode.
    V = np.asarray(terrain.vertices, dtype=float) / L_REF
    return np.column_stack([V[:, 0], -V[:, 2], V[:, 1]])


def common_grid(P_pre, P_post, grid_res=0.30 / L_REF, edge_margin=0.5 / L_REF):
    """
    Regular (x, y) grid over the intersection of both footprints [m].

    Returns gx (nx,), gy (ny,), GX, GY (nx, ny).
    """
    lo = np.maximum(P_pre[:, :2].min(axis=0), P_post[:, :2].min(axis=0)) + edge_margin
    hi = np.minimum(P_pre[:, :2].max(axis=0), P_post[:, :2].max(axis=0)) - edge_margin
    nx = int(round((hi[0] - lo[0]) / grid_res)) + 1
    ny = int(round((hi[1] - lo[1]) / grid_res)) + 1
    gx = np.linspace(lo[0], hi[0], nx)
    gy = np.linspace(lo[1], hi[1], ny)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    return gx, gy, GX, GY


def height_map(P, GX, GY, h_min=0.05 / L_REF):
    """
    Rasterise scattered terrain vertices to a height map h(x, y) [m].
    Linear interpolation on the Delaunay triangulation fills the scan
    holes; nearest-neighbour fills the (rare) hull gaps at the edges.
    Heights are clipped to h_min > 0 so the slab never degenerates.
    """
    h = LinearNDInterpolator(P[:, :2], P[:, 2])(GX, GY)
    bad = np.isnan(h)
    if bad.any():
        h[bad] = NearestNDInterpolator(P[:, :2], P[:, 2])(GX[bad], GY[bad])
    return np.maximum(h, h_min)


def build_slab_mesh(h, gx, gy) -> trimesh.Trimesh:
    """
    Watertight 'slab' solid from a height map: top surface z = h(x,y),
    flat bottom z = 0, vertical side walls.  Both states are built on the
    SAME grid, so bottom/walls cancel exactly in the pre/post difference.
    """
    nx, ny = h.shape
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    top = np.column_stack([GX.ravel(), GY.ravel(), h.ravel()])
    bot = np.column_stack([GX.ravel(), GY.ravel(), np.zeros(nx * ny)])
    V = np.vstack([top, bot])
    idx = np.arange(nx * ny).reshape(nx, ny)
    N = nx * ny

    a = idx[:-1, :-1].ravel()
    b = idx[1:, :-1].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[:-1, 1:].ravel()
    top_f = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    bot_f = top_f[:, ::-1] + N

    def wall(strip):
        t0, t1 = strip[:-1], strip[1:]
        b0, b1 = t0 + N, t1 + N
        return np.vstack([np.column_stack([t0, b0, b1]), np.column_stack([t0, b1, t1])])

    walls = np.vstack(
        [wall(idx[:, 0]), wall(idx[:, -1]), wall(idx[0, :]), wall(idx[-1, :])]
    )
    mesh = trimesh.Trimesh(V, np.vstack([top_f, bot_f, walls]), process=True)
    trimesh.repair.fix_normals(mesh)  # consistent outward winding, volume > 0
    assert mesh.is_watertight, "slab construction failed to close"
    assert mesh.volume > 0, "slab has negative volume (winding)"
    return mesh


def locate_tag_site(dh, GX, GY):
    """
    TAG-site centre = |Δh|-weighted centroid of the excavated (Δh < 0)
    region, over the whole common grid (no border strip is excluded).
    """
    w = np.clip(-dh, 0.0, None)
    cx = (GX * w).sum() / w.sum()
    cy = (GY * w).sum() / w.sum()
    return cx, cy


def differential_sheet_plane(h_pre, h_post, foot, fallback=None):
    """Height z0 of the thin sheet that best stands in for the mass that moved.

    The Wahr inversion collapses the change onto ONE horizontal plane, so the
    plane should sit where that mass actually is.  Per grid column (area dA)
    the moved material is the slab between h_pre and h_post:

        signed volume   dA·Δh              (Δh = h_post − h_pre; < 0 if dug)
        first moment    dA·∫ z dz = dA·(h_post² − h_pre²)/2

    Summing over the footprint and dividing gives the height of the centre of
    mass of the (net) removed/added material — the same as the centre of mass
    of a body: Σ(z·m)/Σm.  Example: a column dug from 3 m to 2 m contributes
    Δh = −1 and moment (4 − 9)/2 = −2.5, i.e. its material sat at 2.5 m, the
    middle of the removed slab.  The pre-TAG mean height (the old choice) is
    the TOP of an excavation, so it sits ~0.5 m above the moved mass here.

    Because Σ(z·m)/Σm uses SIGNED masses, excavation and deposition partly
    cancel in both sums; when they nearly balance the ratio can land anywhere.
    It then falls back to the |Δh|-weighted mid-height of the changed columns,
    which always lies inside the changed terrain.  The same fallback is used if
    the signed centroid leaves that terrain's height range.
    """
    hp = np.asarray(h_pre, float)[foot]
    hq = np.asarray(h_post, float)[foot]
    dh = hq - hp
    denom = float(np.sum(dh))
    scale = float(np.sum(np.abs(dh)))
    if not np.isfinite(denom) or scale == 0.0:
        if fallback is None:
            raise ValueError("differential slab has no finite volume change")
        return float(fallback)
    w = np.abs(dh)
    z_abs = float(np.average(0.5 * (hp + hq), weights=w))
    if abs(denom) <= 1.0e-3 * scale:
        return z_abs
    z0 = 0.5 * float(np.sum(hq * hq - hp * hp)) / denom
    moved = w > 0.0
    lo = float(np.minimum(hp, hq)[moved].min())
    hi = float(np.maximum(hp, hq)[moved].max())
    if not (np.isfinite(z0) and lo <= z0 <= hi):
        return z_abs
    return float(z0)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — POLYHEDRAL GRAVITY  (Tsoulis / Werner analytic method)
# ═══════════════════════════════════════════════════════════════════════════


def make_evaluable(mesh: trimesh.Trimesh, density: float) -> GravityEvaluable:
    """
    GravityEvaluable from a watertight z-up slab mesh [m] + density [kg/m³].
    Integrity check is disabled because `build_slab_mesh` already
    guarantees a closed, consistently outward-wound polyhedron.

    Sign convention (verified against a unit cube): U > 0 and g = +∇U
    (attraction, g_z < 0 above the body) — the same convention as the
    harmonic basis and the thin-sheet inversion below.
    """
    poly = Polyhedron(
        polyhedral_source=(
            np.asarray(mesh.vertices, dtype=float),
            np.asarray(mesh.faces, dtype=int),
        ),
        # polyhedral_gravity applies the SI G internally.  Scaling the density
        # by G_W/G_SI makes what comes back already in working units — a no-op
        # in SI mode, and the 1/G_SI that defines the normalized field in NORM.
        density=density * (G_W / G_SI),
        integrity_check=PolyhedronIntegrity.DISABLE,
    )
    return GravityEvaluable(poly)


def eval_gravity(evaluable, field_pts):
    """
    Potential and acceleration at each field point (batch, threaded).

    Returns U [m²/s²], gx, gy, gz [m/s²]  — each (N,).
    """
    results = evaluable(computation_points=np.asarray(field_pts), parallel=True)
    U = np.array([r[0] for r in results])
    g = np.array([r[1] for r in results])
    return U, g[:, 0], g[:, 1], g[:, 2]


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — FIELD POINT GENERATION
# ═══════════════════════════════════════════════════════════════════════════


def make_cylinder_field_points(
    center_xy,
    z_sheet,
    R_star,
    H,
    h_itp,
    clearance=0.5 / L_REF,
    N=2000,
    seed=1,
):
    """
    N points drawn UNIFORMLY over the vacuum volume of the cylinder ρ < R_star,
    between the local terrain (+ `clearance`) and the top z = z_sheet + H.

    "Uniform" means constant density per unit VOLUME — no coordinate is
    deliberately over-sampled:

        ρ = R*·√u     constant density per unit AREA.  (ρ = R*·u is uniform per
                      unit RADIUS, i.e. a density gradient piling points onto
                      the axis — not an unbiased sample.)
        φ ~ U(0, 2π)
        z ~ U(z_lo, H), keeping only points above the LOCAL terrain.

    The rejection step is what makes this uniform rather than merely
    uniform-per-column: the terrain under the footprint varies by several metres
    (~22 % of H here), so a fixed count per column would sample the deep crater
    ~1.3× less densely than the high ground.  Drawing z over one common range
    and rejecting below the terrain removes that gradient.

    NOTE on observability: CH modes decay as e^{−k_mn (z−z0)}, so a uniform
    sample spends most points at altitudes where the short modes are already
    negligible.  That is the deliberate price of an unbiased sample;
    `clearance` still sets how close to the surface the lowest points come.

    Returns
    -------
    rp, pp, zp : cylindrical coords about the axis; zp is height relative
                 to the sheet plane (this is the z that enters exp(−k z));
                 inside the crater bowl zp may be slightly negative   [m]
    pts_cart   : (N, 3) absolute Cartesian coordinates                [m]
    """
    rng = np.random.default_rng(seed)

    # Lowest terrain under the footprint: the bottom of the z range that has to
    # be offered so that no part of the vacuum volume is unreachable.
    g_r = np.sqrt(np.linspace(0.0, 1.0, 60)) * R_star
    g_p = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    GR, GP = np.meshgrid(g_r, g_p, indexing="ij")
    z_lo = (
        float(
            h_itp(
                np.column_stack(
                    [
                        (GR * np.cos(GP)).ravel() + center_xy[0],
                        (GR * np.sin(GP)).ravel() + center_xy[1],
                    ]
                )
            ).min()
        )
        + clearance
        - z_sheet
    )

    r_a, p_a, z_a = [], [], []
    n_have = 0
    while n_have < N:
        M = int(max(256, 1.3 * (N - n_have)))  # acceptance is ~90 % here
        r = np.sqrt(rng.uniform(0.0, R_star**2, M))
        ph = rng.uniform(0.0, 2.0 * np.pi, M)
        X = r * np.cos(ph) + center_xy[0]
        Y = r * np.sin(ph) + center_xy[1]
        z = rng.uniform(z_lo, H, M)
        ok = z >= h_itp(np.column_stack([X, Y])) + clearance - z_sheet
        r_a.append(r[ok])
        p_a.append(ph[ok])
        z_a.append(z[ok])
        n_have += int(ok.sum())

    rp = np.concatenate(r_a)[:N]
    pp = np.concatenate(p_a)[:N]
    zp = np.concatenate(z_a)[:N]
    X = rp * np.cos(pp) + center_xy[0]
    Y = rp * np.sin(pp) + center_xy[1]
    pts_cart = np.column_stack([X, Y, zp + z_sheet])
    return rp, pp, zp, pts_cart


def cart_to_cyl_g(gx, gy, phi_pts):
    """Cartesian (gx, gy) → cylindrical (gρ, gφ) about the cylinder axis."""
    gr = gx * np.cos(phi_pts) + gy * np.sin(phi_pts)
    gphi = -gx * np.sin(phi_pts) + gy * np.cos(phi_pts)
    return gr, gphi


def bennu_bulk_field(rp, zp):
    """
    Bennu's bulk attraction at the field points, (N, 3) as [gρ, gφ, gz] in the
    cylinder frame: a point mass BENNU_GM_SI at BENNU_R_SITE_SI below the sheet
    plane, on the cylinder axis.  The gravimeter reads it on top of the
    patch's field; it is static, so it cancels exactly in ΔC and matters only
    for step 1, which tests the field a gravimeter would see.
    """
    GM = BENNU_GM_SI / (TO_SI["acceleration"] * TO_SI["length"] ** 2)
    dz = zp + BENNU_R_SITE_SI / TO_SI["length"]
    r3 = np.hypot(rp, dz) ** 3
    return np.column_stack([-GM * rp / r3, np.zeros_like(rp), -GM * dz / r3])


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 — NORMALIZED CH BASIS & PLAIN LEAST SQUARES
# ═══════════════════════════════════════════════════════════════════════════
# The basis of ch_normalized (GLOBAL pt1/pt2), in the cylinder's own frame:
#   φ̃_mn = J_m(k_mn ρ) e^{−k_mn z} {cos mφ, sin mφ} / N_mn,   k_mn = j_mn/(α R*),
#   N_mn = |J_{m+1}(j_mn)| / √(2 − δ_m0)   (unit RMS over the αR* disk),
# z measured from the sheet plane.  Per order, one radial mode per kR in
# CH_KR_SET; the included wavelengths run from 2π/k_max = 2πR*/8 (6.3 m at
# R* = 8 m) to 2πR*/0.25.


def ch_basis(R_star, alpha=CH_ALPHA, m_max=CH_M_MAX, kr_set=CH_KR_SET):
    """
    The normalized CH set, one entry per COLUMN, in ch_normalized's order (per
    order m: the cos block, then the sin block; m = 0 has no sin column):
      m, j, k = j/(αR*), N   order, Bessel zero, wavenumber, normalization
      cos                    True for the cos mφ column, False for sin mφ
      pair                   index of the column with the same (m, k) and the
                             other trigonometric factor (itself for m = 0)
    """
    m_l, j_l, c_l = [], [], []
    for m, j in enumerate(CHN.mode_set(alpha, m_max, kr_set)):
        for is_cos in (True,) if m == 0 else (True, False):
            m_l += [m] * len(j)
            j_l += list(j)
            c_l += [is_cos] * len(j)
    m_a, j_a, cos_a = np.array(m_l), np.array(j_l), np.array(c_l)
    idx = {(m, j, c): i for i, (m, j, c) in enumerate(zip(m_a, j_a, cos_a))}
    pair = np.array([idx.get((m, j, not c), i) for i, (m, j, c) in enumerate(zip(m_a, j_a, cos_a))])
    return dict(
        alpha=float(alpha),
        R_star=float(R_star),
        m_max=int(m_max),
        kr_set=tuple(kr_set),
        m=m_a,
        j=j_a,
        k=j_a / (alpha * R_star),
        N=np.array([CHN.normalization(m, j) for m, j in zip(m_a, j_a)]),
        cos=cos_a,
        pair=pair,
        n_coef=len(m_a),
    )


def basis_spectral_scales(basis):
    """Characteristic scales of the included basis, in working length units:
    λ = 2π/k over all modes and over the m = 0 modes (the only ones the
    footprint mass sees); 1/k is the e-folding height of a mode."""
    k = basis["k"]
    k_min, k_max = float(k.min()), float(k.max())
    return dict(
        k_min=k_min,
        k_max=k_max,
        k_max_R=k_max * basis["R_star"],
        lambda_min=2 * np.pi / k_max,
        lambda_max=2 * np.pi / k_min,
        lambda_min_zonal=2 * np.pi / float(k[basis["m"] == 0].max()),
        efold_height_min=1 / k_max,
        efold_height_max=1 / k_min,
    )


def build_design_matrix(rho_pts, phi_pts, z_pts, basis):
    """
    (3N × n_c) design matrix of the acceleration gρ, gφ, gz at each field
    point (the potential is not observed, so it has no rows); row order per
    point i: 3i → gρ, 3i+1 → gφ, 3i+2 → gz.  z_pts are heights above the
    sheet plane.  g = ∇U of U = Σ c_mn φ̃_mn — ch_normalized's basis_block in
    cylindrical components.
    """
    m, k, N = basis["m"], basis["k"], basis["N"]
    x = np.outer(rho_pts, k)
    ez = np.exp(-np.outer(z_pts, k))
    J = BesselJ(m, x) * ez / N
    dJ = jvp(m, x) * ez / N
    mp = np.outer(phi_pts, m)
    tc = np.where(basis["cos"], np.cos(mp), np.sin(mp))
    ts = np.where(basis["cos"], np.sin(mp), -np.cos(mp))  # (1/m) ∂tc/∂φ = −ts
    rs = np.maximum(rho_pts, 1e-9)[:, None]  # guard ρ = 0 in the gφ row
    A = np.empty((3 * len(rho_pts), len(k)))
    A[0::3] = k * dJ * tc  # gρ
    A[1::3] = -(m / rs) * J * ts  # gφ
    A[2::3] = -k * J * tc  # gz
    return A


def assemble_obs_vector(gr, gphi, gz):
    """Interleave [gρ, gφ, gz] per point into a (3N,) vector."""
    b = np.zeros(3 * len(gr))
    b[0::3], b[1::3], b[2::3] = gr, gphi, gz
    return b


COND_MAX = 1e12  # an identifiable set stays far below this (measured ~1e7)


def ls_operator(A_des):
    """
    Plain least squares, ĉ = (AᵀA)⁻¹Aᵀ b — ch_normalized's CHSolution, no
    cutoff — computed through the column-equilibrated matrix A D⁻¹,
    D = diag ‖a_j‖.  In exact arithmetic the same solution; numerically the
    safe route: the unit-RMS normalization is over the αR* = 800 m disk, so
    inside the cylinder the high-m columns are many decades smaller than the
    m = 0 ones (raw condition 1e22–1e39), while the equilibrated condition is
    ~1e7.  With A D⁻¹ = U S Vᵀ:
        ĉ = W Uᵀ b,   Σ_c = σ² W Wᵀ,   W = D⁻¹ V S⁻¹.
    Raises if the set is not identifiable from the samples.
    """
    nrm = np.linalg.norm(A_des, axis=0)
    U, s, Vt = np.linalg.svd(A_des / nrm, full_matrices=False)
    cond = float(s[0] / s[-1])
    if cond > COND_MAX:
        raise ValueError(
            f"CH set not identifiable from these samples (equilibrated condition "
            f"{cond:.1e} > {COND_MAX:.0e}): lower CH_M_MAX or raise the clearance"
        )
    return dict(W=(Vt.T / s) / nrm[:, None], Ut=U.T, cond=cond)


def fit_coefficients(A_des, gr, gphi, gz, op=None):
    """
    Plain LS of the acceleration, A_des @ coeffs ≈ b (`ls_operator`; pass a
    precomputed `op` to reuse its factorization).  One unit, the three
    components alike, so no weighting.  Returns coeffs, RMS and relative RMS
    of the residual.
    """
    op = ls_operator(A_des) if op is None else op
    b = assemble_obs_vector(gr, gphi, gz)
    coeffs = op["W"] @ (op["Ut"] @ b)
    resid = A_des @ coeffs - b
    rms = np.sqrt(np.mean(resid**2))
    rel = rms / (np.sqrt(np.mean(b**2)) + 1e-30)
    return coeffs, rms, rel


def step1_check(c_pre, c_post, ev_pre, ev_post, centre, z_sheet, R_star, H, h_itp,
                basis, clearance, op=None, sigma_g=None, n_test=3000, seed=7919):
    """
    Is the CH fit valid for the field it is handed?  The fitted coefficients
    of each epoch predict the acceleration at n_test HELD-OUT points in the
    cylinder (a fresh draw, same rule as the stations), compared with the
    truth there — the TOTAL field, patch plus Bennu's bulk, as the fit saw it.
    Two criteria, both per epoch:
      GLOBAL's   e = |g_CH − g| / |g| per point, max < STEP1_TOL;
      noise      the RMS model error per component < sigma_g (σ_st): below
                 the noise of one station, so cross-validation against real
                 held-out stations could not detect it.
    The TAG change Δg is checked too: its model error (a bias) against its
    own peak |Δg| and against the noise of the predicted Δg, √2 σ_st through
    the fit (needs `op`, the `ls_operator` of the fit).
    """
    rp, pp, zp, pts = make_cylinder_field_points(
        centre, z_sheet, R_star, H, h_itp, clearance=clearance, N=n_test, seed=seed
    )
    A_t = build_design_matrix(rp, pp, zp, basis)
    g_bulk = bennu_bulk_field(rp, zp)
    g, g_fit, U = {}, {}, {}
    out = {}
    for lab, ev, c in (("pre-TAG", ev_pre, c_pre), ("post-TAG", ev_post, c_post)):
        U[lab], gx_, gy_, gz_ = eval_gravity(ev, pts)
        gr_, gphi_ = cart_to_cyl_g(gx_, gy_, pp)
        g[lab] = np.column_stack([gr_, gphi_, gz_]) + g_bulk
        g_fit[lab] = (A_t @ c).reshape(-1, 3)
        dv = g_fit[lab] - g[lab]
        e = np.linalg.norm(dv, axis=1) / np.linalg.norm(g[lab], axis=1)
        rms_abs = float(np.sqrt(np.mean(dv**2)))
        out[lab] = dict(err=e, z=zp / R_star, max=float(e.max()),
                        p99=float(np.percentile(e, 99)), rms=float(np.sqrt(np.mean(e**2))),
                        n_test=len(e), ok=bool(e.max() < STEP1_TOL), rms_abs=rms_abs,
                        ok_noise=None if sigma_g is None else bool(rms_abs < sigma_g))
    dg = g["post-TAG"] - g["pre-TAG"]
    dv = (g_fit["post-TAG"] - g_fit["pre-TAG"]) - dg
    de = np.linalg.norm(dv, axis=1)
    pk = float(np.linalg.norm(dg, axis=1).max())
    out["delta"] = dict(max=float(de.max() / pk), p99=float(np.percentile(de, 99) / pk),
                        rms=float(np.sqrt(np.mean(de**2)) / pk), peak=pk,
                        bias_rms=float(np.sqrt(np.mean(dv**2))))
    if op is not None and sigma_g is not None:
        Wt = A_t @ op["W"]  # predicted field per unit data, row by row
        out["delta"]["noise_rms"] = float(
            np.sqrt(2.0) * sigma_g * np.sqrt(np.mean(np.sum(Wt**2, axis=1)))
        )
    out["sigma_g"] = sigma_g
    # the held-out truth of the TAG change, kept for fig2 (a denser picture of
    # the same field the stations sample)
    out["held"] = dict(rp=rp, zp=zp, dU=U["post-TAG"] - U["pre-TAG"],
                       dg=np.linalg.norm(dg, axis=1))
    out["ok"] = all(out[l]["ok"] and out[l]["ok_noise"] is not False
                    for l in ("pre-TAG", "post-TAG"))
    return out


def step1_report(st):
    """Print `step1_check`'s numbers."""
    u, a = _U["acc"], ACC_SCALE
    sg = st.get("sigma_g")
    print(
        f"    step-1 check (CH fit vs the TOTAL field — patch + Bennu bulk — at "
        f"{st['pre-TAG']['n_test']} held-out points):"
    )
    for lab in ("pre-TAG", "post-TAG"):
        d = st[lab]
        noise = (f";  model error RMS {d['rms_abs'] / a:.2f} {u} per component vs "
                 f"σ_st {sg / a:.3g} {u}" if sg is not None else "")
        print(
            f"      {lab:8s}: max |Δg|/|g| = {d['max']:.3%} (tolerance {STEP1_TOL:.0%})"
            + noise + "  → " + ("valid" if d["ok"] and d["ok_noise"] is not False else "FAILS")
        )
    d = st["delta"]
    print(
        f"      TAG change Δg: model error max {d['max']:.2%} of max|Δg| "
        f"({d['peak'] / a:.1f} {u}), RMS {d['bias_rms'] / a:.3f} {u} per component"
        + (f" vs its noise {d['noise_rms'] / a:.3f} {u}" if "noise_rms" in d else "")
    )


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 — WAHR-LIKE THIN-SHEET INVERSION  (ΔM [kg], Δσ [kg/m²])
# ═══════════════════════════════════════════════════════════════════════════
# NOTE: Slepian doesn’t provide much benefit here: it produces essentially the
# same solution, but in a reduced-dimensional basis by removing poorly
# concentrated/low-information modes.


def polar_grid(R_star, n_rho=80, n_phi=120):
    """The (ρ, φ) grid every map is drawn on (ρ from 0.02 R* to 0.98 R*)."""
    rho_1d = np.linspace(0.02 * R_star, 0.98 * R_star, n_rho)
    phi_1d = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    return np.meshgrid(rho_1d, phi_1d, indexing="ij")


def wahr_invert(delta_coeffs, basis, n_rho=80, n_phi=120):
    """
    Invert ΔC = C_post − C_pre for the mass change and the surface-density
    change map, assuming the mass change is a thin sheet on the expansion
    plane z = z_sheet (see module docstring for the derivation):

        Δσ(ρ,φ)  = Σ k/(2πG N) J_m(kρ) [ΔC cos mφ | ΔC sin mφ]   (all columns)
        ΔM(ρ<R*) = (R*/G) Σ_{m=0} J_1(k R*)/N · ΔC

    i.e. Δσ = F_Δσ ΔC and ΔM = f_ΔMᵀ ΔC (`sigma_functional`, `mass_functional`).
    ΔM integrates Δσ over the cylinder FOOTPRINT (ρ < R*); mass change in the
    annulus R* < ρ < αR* is representable by the basis but not counted.

    Returns delta_M [kg], sigma_map [kg/m²] (n_rho, n_phi), RHO, PHI [m, rad].
    """
    RHO, PHI = polar_grid(basis["R_star"], n_rho, n_phi)
    delta_M = float(mass_functional(basis) @ delta_coeffs)
    sigma_map = (sigma_functional(RHO, PHI, basis) @ delta_coeffs).reshape(RHO.shape)
    return delta_M, sigma_map, RHO, PHI


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4a — TERRAIN REFINEMENT OF THE Δσ MAP: the flat-sheet bias, removed
# ═══════════════════════════════════════════════════════════════════════════
# `wahr_invert` inverts the flat-sheet forward operator W: a sheet Δσ sitting
# exactly on z = z_sheet.  The truth is a sheet on the GRAPH
#
#       z = ζ(ρ,φ) = z_sheet + (h_pre − z_sheet) + Δh/2 ,      Δh = Δσ/ρ_bulk
#
# i.e. the mid-surface of the excavated/deposited slab.  Call that forward
# operator T.  Mode by mode T = W·e^{+k_mn (ζ−z_sheet)}, so T ≠ W and the
# flat-sheet map is biased wherever ζ ≠ z_sheet.  Deconvolving the gain
# directly (inverting T on the coefficients) is hopeless — the gain matrix has
# a condition number ~10³ here and blows the map up to 86-100 % error.
#
# Richardson iteration avoids that inverse entirely.  W is used as a FIXED
# preconditioner for T:
#
#       Δσ⁰      = W d                                    (plain wahr_invert)
#       Δσ^{i+1} = Δσ^i + w · W (d − T[Δσ^i])             (w = damping)
#
# Every step is one `wahr_invert` call on a residual data vector, so the
# analysis stays exactly the Wahr thin-sheet inverse; the terrain enters only
# through the FORWARD synthesis T, which needs h_pre (known before the event)
# plus the current Δσ estimate for the Δh/2 half-thickness.  Undamped (w = 1)
# the iteration oscillated on the old raw basis; w = 0.5 converged there in ~5 passes.
def sheet_forward(sigma, zeta, RHO, PHI, centre, z_sheet, rp, pp, zp, chunk=64):
    """
    Gravity of a thin sheet of surface density `sigma` lying on the graph
    z = z_sheet + zeta(ρ,φ), evaluated at the cylinder field points
    (rp, pp, zp) and packed in the same interleaved [gρ, gφ, gz] order as
    `assemble_obs_vector`.  Direct point-mass summation over the polar cells,
    dm = Δσ · ρ Δρ Δφ, so it is the operator T described above with no
    band limit of its own.
    """
    cx, cy = centre
    d_rho = float(RHO[1, 0] - RHO[0, 0])
    d_phi = float(2.0 * np.pi / RHO.shape[1])
    dm = (sigma * RHO * d_rho * d_phi).ravel()
    src = np.column_stack(
        [
            (cx + RHO * np.cos(PHI)).ravel(),
            (cy + RHO * np.sin(PHI)).ravel(),
            (z_sheet + zeta).ravel(),
        ]
    )
    P = np.column_stack([cx + rp * np.cos(pp), cy + rp * np.sin(pp), z_sheet + zp])
    out = np.zeros(3 * len(P))
    for i in range(0, len(P), chunk):
        sl = slice(i, i + chunk)
        d = P[sl, None, :] - src[None]
        r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
        ir3 = G_W / r**3
        gx_c = -(ir3 * d[..., 0]) @ dm
        gy_c = -(ir3 * d[..., 1]) @ dm
        gz_c = -(ir3 * d[..., 2]) @ dm
        cos_p, sin_p = np.cos(pp[sl]), np.sin(pp[sl])
        out[3 * i + 0 : 3 * (i + len(r)) : 3] = gx_c * cos_p + gy_c * sin_p
        out[3 * i + 1 : 3 * (i + len(r)) : 3] = -gx_c * sin_p + gy_c * cos_p
        out[3 * i + 2 : 3 * (i + len(r)) : 3] = gz_c
    return out


def terrain_refine_map(
    sigma_map,
    RHO,
    PHI,
    field_draws,
    centre,
    z_sheet,
    h_pre_itp,
    density,
    basis,
    n_iter=MAP_REFINE_ITERS,
    damping=MAP_REFINE_DAMPING,
    sigma_true=None,  # VALIDATION ONLY: per-pass map error for the fig6 curve
    verbose=True,
):
    """
    Damped Richardson terrain refinement of the `wahr_invert` map (Section 4a).

    `field_draws` is the list [(rp, pp, zp, db), ...] of Section 5b — normally
    the run's single draw; db is its DIFFERENCED observation vector.  Each pass forward-
    models the current Δσ on the terrain graph, feeds the data residual back
    through the very same `fit_coefficients` + `wahr_invert` chain, and adds a
    damped share of the correction.

    Returns (sigma_refined, history, dM_corr, diag).  history[i] = residual
    ‖d−T Δσ‖/‖d‖ of the map after i passes, averaged over the draws — a
    truth-free convergence diagnostic, n_iter+1 long (pass 0 is the flat map,
    pass n_iter the returned one).  dM_corr is the matching correction to
    `wahr_invert`'s ΔM, accumulated from the same residual fits; it is
    reported as a DIAGNOSTIC only, since Section 4b propagates the LINEAR
    flat-sheet functional.  `diag` carries the same per-pass record in plot
    form — and, when `sigma_true` is given, the map error against it; that
    truth NEVER enters the iteration, it is only recorded alongside it.
    """
    if n_iter <= 0:
        return sigma_map, [], 0.0, {}

    XY = np.column_stack(
        [
            (centre[0] + RHO * np.cos(PHI)).ravel(),
            (centre[1] + RHO * np.sin(PHI)).ravel(),
        ]
    )
    zeta_pre = h_pre_itp(XY).reshape(RHO.shape) - z_sheet  # known pre-TAG graph
    designs = [build_design_matrix(rp, pp, zp, basis) for rp, pp, zp, _ in field_draws]
    ops = [ls_operator(A_i) for A_i in designs]
    norm0 = float(np.mean([np.linalg.norm(db) for *_, db in field_draws]))

    sigma = np.array(sigma_map, float)
    peak = float(np.max(np.abs(sigma_true))) if sigma_true is not None else np.nan

    def _err(sig):
        """|error| median/p90 and RMSE of one map, in % of max|Δσ_true|."""
        if sigma_true is None:
            return np.nan, np.nan, np.nan
        e = 100.0 * (sig - sigma_true) / peak
        return (
            float(np.median(np.abs(e))),
            float(np.percentile(np.abs(e), 90)),
            float(np.sqrt(np.mean(e**2))),
        )

    history, dM_corr = [], 0.0
    med, p90, rmse, dM_track = [], [], [], []
    n_done, states = n_iter, []
    for it in range(1, n_iter + 1):
        states.append((sigma, dM_corr))  # the map entering this pass
        for lst, v in zip((med, p90, rmse), _err(sigma)):
            lst.append(v)
        dM_track.append(dM_corr)
        # mid-slab graph: pre-TAG surface plus half the current thickness
        zeta = zeta_pre + 0.5 * sigma / density
        corr, res_norm, dM_step = [], [], []
        for A_i, op_i, (rp, pp, zp, db) in zip(designs, ops, field_draws):
            res = db - sheet_forward(sigma, zeta, RHO, PHI, centre, z_sheet, rp, pp, zp)
            res_norm.append(np.linalg.norm(res))
            c_res = fit_coefficients(A_i, res[0::3], res[1::3], res[2::3], op=op_i)[0]
            dM_i, sig_i, _, _ = wahr_invert(c_res, basis, *RHO.shape)
            corr.append(sig_i)
            dM_step.append(dM_i)
        sigma = sigma + damping * np.mean(corr, axis=0)
        dM_corr += damping * float(np.mean(dM_step))
        history.append(float(np.mean(res_norm) / (norm0 + 1e-30)))
        if verbose:
            print(f"      pass {it}: entering ‖d − T Δσ‖/‖d‖ = {history[-1]:.3f}")
        if it > 1 and history[-1] > history[-2]:
            # Truth-free stop: the last pass made the data fit WORSE (the damped
            # iteration is not a contraction for every basis).  Keep
            # the map before it; its record is re-closed below.
            n_done = it - 2
            sigma, dM_corr = states[n_done]
            for lst in (med, p90, rmse, dM_track, history):
                del lst[n_done:]
            if verbose:
                print(f"      residual rose: stopping, keeping pass {n_done}")
            break
    # Close the record on the map the run actually keeps: one more forward
    # model, no fit — otherwise every curve would stop one pass short.
    for lst, v in zip((med, p90, rmse), _err(sigma)):
        lst.append(v)
    dM_track.append(dM_corr)
    zeta = zeta_pre + 0.5 * sigma / density
    history.append(
        float(
            np.mean(
                [
                    np.linalg.norm(
                        db
                        - sheet_forward(
                            sigma, zeta, RHO, PHI, centre, z_sheet, rp, pp, zp
                        )
                    )
                    for rp, pp, zp, db in field_draws
                ]
            )
            / (norm0 + 1e-30)
        )
    )
    if verbose:
        print(f"      after {n_done} passes: ‖d − T Δσ‖/‖d‖ = {history[-1]:.3f}")
    diag = {
        "pass": list(range(n_done + 1)),
        "residual": list(history),
        "median": med,
        "p90": p90,
        "rmse": rmse,
        "dM_corr": dM_track,
        "damping": float(damping),
    }
    if sigma_true is not None:
        # The two maps as DISTRIBUTIONS: |error| of every grid cell, in % of
        # max|Δσ_true|, sorted.  fig6 plots the RMSE curve alone, so what these
        # add is the TAIL — the flat-sheet map is not uniformly mediocre, it is
        # wrong where the slab is thick — and that is reported as a P90 below.
        diag["abs_err_flat"] = np.sort(
            np.abs(100.0 * (np.asarray(sigma_map, float) - sigma_true) / peak).ravel()
        )
        diag["abs_err_refined"] = np.sort(
            np.abs(100.0 * (sigma - sigma_true) / peak).ravel()
        )
        if verbose:
            print(
                "      P90 |map error|: flat sheet "
                f"{np.percentile(diag['abs_err_flat'], 90):.1f} % "
                f"-> refined {np.percentile(diag['abs_err_refined'], 90):.1f} %"
                "  of max|Δσ|"
            )
    return sigma, history, dM_corr, diag


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4b — UNCERTAINTY PROPAGATION   Σ_ΔCS  →  Σ_Δσ(ρ,φ),  Σ_ΔM
# ═══════════════════════════════════════════════════════════════════════════
# Both products of the inversion are LINEAR functionals of the differenced
# coefficients ΔCS ∈ R^{n_c} (n_c columns of `ch_basis`):
#
#     q = f_qᵀ ΔCS          ⇒        Σ_q = f_qᵀ Σ_ΔCS f_q ,
#
# for q ∈ {Δσ(ρ,φ), ΔM}.  Nothing is linearized: unlike the global estimator,
# which must be expanded about a reference state first, these covariances are
# EXACT consequences of Σ_ΔCS.  They describe dispersion only — truncation bias,
# mass that left the footprint, and the thin-sheet idealization are systematic
# and invisible to them.  A quoted √Σ_ΔM is a conditional noise uncertainty,
# not a bound on the realized error against geometric truth.
# The analysis thus reduces to writing down f_Δσ and f_ΔM, as done below.


TAG_SIGMA_V = 1.0e-4  # m/s per 60-s count, OSIRIS-REx X-band (see the TAG Doppler budget note)
TAG_SIGMA_SA = 1.0e-9  # m/s², OSIRIS-REx unmodelled-acceleration floor (Scheeres+ 2019)


def tag_doppler_budget(H, n_pts):
    """
    Per-sample white noise for each epoch from the Doppler rule (see the TAG
    Doppler budget note at the top).  One segment per pass, h = H; its one
    acceleration estimate is spread over the 3·n_pts acceleration components
    the fit uses, σ_g = σ_a √(3 n_pts / N_pass) — GLOBAL's od_accel_budget
    with its 2R/h segments per pass set to one.  The information is
    n_pts-invariant.  Returns one dict per epoch, SI and µGal.
    """
    h = H * L_REF
    out = []
    for name, v, n_pass in zip(("pre", "post"), TAG_V_PASS, TAG_N_PASS):
        with budget_override(OD_SIGMA_V=TAG_SIGMA_V, OD_SIGMA_SA=TAG_SIGMA_SA):
            s_a, tau, s_dop = doppler_accel_sigma(h, v)
        s_g = s_a * np.sqrt(3.0 * n_pts / n_pass)
        out.append(
            dict(epoch=name, h=h, v=v, tau=tau, n_pass=n_pass,
                 sigma_dop_ugal=s_dop / UGAL, sigma_a_ugal=s_a / UGAL,
                 sigma_g_ugal=s_g / UGAL, n_pts=int(n_pts))
        )
    return out


def tag_gravimeter_budget(n_pts):
    """
    Per-station white noise for each epoch from the hovering-gravimeter
    assumption (see the gravimeter note at the top).  The n_pts field points
    ARE the stations, flown in both epochs, so every sample carries σ_st on
    each component — nothing is spread.  One dict per epoch.
    """
    return [
        dict(epoch=e, n_st=int(n_pts), sigma_st_ugal=GRAV_SIGMA_UGAL,
             sigma_g_ugal=GRAV_SIGMA_UGAL, n_pts=int(n_pts))
        for e in ("pre", "post")
    ]


def field_sample_covariance(op, n_samples, sigma_g):
    """
    Σ_ΔCS from white noise on the FIELD SAMPLES, carried through the fit itself.

    Nothing is postulated about coefficients: epoch e's samples carry
    independent white noise σ_g,e on every acceleration component (sigma_g:
    one value per epoch), and the coefficients are what the SAME plain LS
    (`ls_operator`, c = W Uᵀ b) makes of it.  Both epochs flown on the same
    points, so

        Σ_ΔCS = Σ_e σ_g,e² W Wᵀ = (Σ_e σ_g,e²) (AᵀA)⁻¹ = L Lᵀ,   L = σ W.

    Returned as the FACTOR L, never as the product: the normalized columns
    span ~30 decades inside the cylinder, so Σ_ΔCS spans ~60 and any
    operation on the explicit matrix (eigendecomposition, f Σ fᵀ) drowns the
    zonal block in round-off.  Through L every functional stays well scaled
    (fᵀL, F L).  Exact for this estimator; it does not depend on the
    coefficients, so a static background common to both epochs changes
    nothing.  Correlated sample noise (attitude, orbit error along a track)
    would need a full Σ_b; white noise is the optimistic end.
    """
    return dict(
        L_cs=float(np.sqrt(np.sum(np.square(sigma_g)))) * op["W"],
        field_sigma_g=tuple(sigma_g),
        field_n_coef=op["W"].shape[0],
        field_n_samples=int(n_samples),
    )


def sigma_functional(RHO, PHI, basis):
    """
    F_Δσ ∈ R^{N_g × n_c}: row g is f_Δσ(ρ_g, φ_g)ᵀ, column by column

        f = k/(2πG N) J_m(kρ) cos mφ   (cos column),   … sin mφ (sin column),

    the thin-sheet surface density of a unit normalized coefficient
    (σ_mn = k·A_mn/(2πG) for the raw amplitude A_mn = c_mn/N_mn).
    """
    r, ph = RHO.ravel(), PHI.ravel()
    m, k = basis["m"], basis["k"]
    mp = np.outer(ph, m)
    trig = np.where(basis["cos"], np.cos(mp), np.sin(mp))
    return k / (2.0 * np.pi * G_W * basis["N"]) * BesselJ(m, np.outer(r, k)) * trig


def mass_functional(basis):
    """
    f_ΔM ∈ R^{n_c}:  f = (R*/G) J₁(k R*)/N  on the ZONAL (m = 0) columns, zero
    everywhere else.

    Two properties explain why ΔM survives what destroys the pointwise map.
    (i) Azimuthal integration annihilates every m ≥ 1 mode exactly, so the
    columns carrying the localized structure — the ones amplified hardest in
    Σ_Δσ — never enter Σ_ΔM.  (ii) The entries carry NO factor k, where those
    of f_Δσ carry one apiece: the k from the differentiation is cancelled term
    by term by the 1/k from the radial integration.
    """
    R = basis["R_star"]
    zonal = basis["m"] == 0
    return np.where(zonal, R * BesselJ(1, basis["k"] * R) / (G_W * basis["N"]), 0.0)


def propagate_covariance(L_cs, basis, RHO, PHI):
    """
    Propagate the covariance of ΔCS = CS_post − CS_pre, given as its factor
    Σ_ΔCS = L Lᵀ (`field_sample_covariance`; rows in the column order of
    `ch_basis`), through the thin-sheet inversion:

        var(ΔM) = ‖f_ΔMᵀ L‖² ,    var(Δσ_g) = ‖F_Δσ,g L‖²  (row g of F_Δσ L).

    Only the diagonal and one correlation row of the map covariance are
    evaluated, avoiding a dense (n_grid, n_grid) allocation.  Returns:

      sigma_dM        √Σ_ΔM   [kg]        formal 1σ of the moved mass
      sigma_map_1sig  √Σ_Δσ   [kg/m²]     pointwise 1σ of the density map
      L_cs            the factor of Σ_ΔCS; sigma_cs = √diag Σ_ΔCS
      f_dM, F_sigma   the two functionals; fL, FL the same applied to L
      modal           per-mode diagnostics (kR, σ of the zonal ΔC, share of Σ_ΔM)
    """
    L = np.asarray(L_cs, float)
    if L.shape[0] != basis["n_coef"] or not np.isfinite(L).all():
        raise ValueError(f"L_cs must be a finite matrix with {basis['n_coef']} rows")

    f_dM = mass_functional(basis)
    fL = f_dM @ L
    var_dM = float(fL @ fL)

    F_sig = sigma_functional(RHO, PHI, basis)
    FL = F_sig @ L
    var_map = np.einsum("gr,gr->g", FL, FL).reshape(RHO.shape)
    sig_map = np.sqrt(var_map)

    rho_1d = RHO[:, 0]

    # modal breakdown of Σ_ΔM (zonal columns only) and of the coefficients.
    # Contributions f_i (Σ f)_i include the cross-covariances, sum to var_dM
    # and can be negative when coefficient correlations cancel mass error.
    zc = np.where(basis["m"] == 0)[0]
    sig_all = np.linalg.norm(L, axis=1)
    contribution = f_dM[zc] * (L[zc] @ fL)
    share = contribution / var_dM if var_dM > 0 else np.zeros(len(zc))
    k_all = basis["k"]

    # Spatial coherence of the map error.  Σ_Δσ = F Σ_ΔCS Fᵀ is synthesized from
    # n_c coefficients however finely the map is gridded, so it has rank ≤ n_c
    # and neighbouring points do NOT carry independent errors.  Measure it: the
    # correlation between the innermost point and the rest of its radial line,
    # against the shortest included basis wavelength 2π/k_max.
    n_phi = RHO.shape[1]
    row = FL @ FL[0]
    denom = sig_map.ravel()[0] * sig_map.ravel()
    corr_rad = np.divide(row, denom, out=np.zeros_like(row), where=denom > 0)[::n_phi]
    d_rad = rho_1d - rho_1d[0]
    below = np.where(corr_rad < np.exp(-1.0))[0]
    corr_len = float("nan")
    if var_map.ravel()[0] > 0:
        corr_len = float(d_rad[below[0]]) if below.size else float(d_rad[-1])
    scales = basis_spectral_scales(basis)

    return dict(
        L_cs=L,
        sigma_cs=sig_all,
        f_dM=f_dM,
        F_sigma=F_sig,
        fL=fL,
        FL=FL,
        var_dM=var_dM,
        sigma_dM=float(np.sqrt(var_dM)),
        sigma_map_1sig=sig_map,
        modal=dict(
            kR0=k_all[zc] * basis["R_star"],
            k0=k_all[zc],
            sigma_C0=sig_all[zc],
            share_dM=share,
            f0=f_dM[zc],
            k_all=k_all,
            sigma_all=sig_all,
        ),
        corr_rad=corr_rad,
        d_rad=d_rad,
        corr_len=corr_len,
        lam_min=scales["lambda_min"],
        lam_max=scales["lambda_max"],
        basis_scales=scales,
        rank_max=L.shape[1],
        n_grid=RHO.size,
    )


def covariance_report(cov, res, verbose=True):
    """Print the covariance analysis, including the checks the derivation implies."""
    if not verbose:
        return
    dM = res["dM_est"]
    sd = cov["sigma_dM"]
    print(
        f"\n{DASH}\n  COVARIANCE ANALYSIS  (formal 1σ — dispersion, not accuracy)\n{DASH}"
    )
    if cov.get("route") == "field":
        b = cov["budget"][0]
        print(
            f"    noise model     : hypothetical hovering gravimeter (tag_gravimeter_budget):\n"
            f"                      {b['n_st']} stations per epoch = the fit's field points, "
            f"re-flown after TAG,\n"
            f"                      {b['sigma_st_ugal']:g} µGal white noise per component per "
            f"station, through the plain LS fit\n"
            f"                      ({cov['field_n_coef']} coefficients, every direction kept)."
            f"  Σ_ΔCS does not depend on the\n"
            f"                      coefficients: a static background cannot change it."
        )
    print("    propagation     : Σ_ΔCS → fᵀ Σ_ΔCS f and diag(F Σ_ΔCS Fᵀ)")
    rel_sd = sd / abs(dM) if dM else float("nan")
    print(
        f"    √Σ_ΔM           = {sd:.3e} {_U['mass']}   "
        f"({100*rel_sd:.3g} % of ΔM = {dM:+.3e} {_U['mass']})"
    )
    print(f"    ΔM = {dM:+.3e} ± {sd:.2e} {_U['mass']}  (1σ, formal)")
    if cov.get("route") == "field" and dM:
        f = abs(dM) / (3.0 * sd)  # √Σ_ΔM ∝ σ_st exactly
        print(
            f"    3σ margin       : ΔM is a {abs(dM) / sd:.1f}σ result; with "
            f"{cov['budget'][0]['n_st']} stations 3σ holds up to σ_st = "
            f"{f * GRAV_SIGMA_UGAL:.3g} µGal\n"
            f"                      (√Σ_ΔM ∝ σ_st exactly; against the station count "
            f"see `station_requirement`)"
        )
        # OSIRIS-REx's own data, same fit: √Σ_ΔM ∝ √(Σ_e σ_g,e²)
        s_dop = np.sqrt(sum(b["sigma_g_ugal"] ** 2 for b in cov["doppler"]))
        s_grv = np.sqrt(sum(b["sigma_g_ugal"] ** 2 for b in cov["budget"]))
        pas = ", ".join(
            f"{b['epoch']} {100 * b['v']:.0f} cm/s → σ_a {b['sigma_a_ugal']:.3g} µGal"
            for b in cov["doppler"]
        )
        print(
            f"    NOT USED — what OSIRIS-REx itself had: X-band Doppler "
            f"({1e3 * TAG_SIGMA_V:g} mm/s per {OD_DT_COUNT:g} s)\n"
            f"                      on its one TAG pass per epoch ({pas})\n"
            f"                      would give √Σ_ΔM = {sd * s_dop / s_grv:.3e} {_U['mass']}"
            f" = {sd * s_dop / s_grv / abs(dM):.3g}× |ΔM|: ΔM is invisible to it"
        )
    sm = cov["sigma_map_1sig"]
    print(
        f"    √Σ_Δσ pointwise : centre {sm[0].mean():.1f}, median "
        f"{np.median(sm):.1f}, max {sm.max():.1f} {_U['sd']}  "
        f"(map peak |Δσ| = {np.abs(res['sigma_map']).max():.0f} {_U['sd']})"
    )

    md = cov["modal"]
    print("\n    zonal weights f = (R*/G) J₁(kR*)/N (the only columns ΔM sees):")
    print(
        f"    {'kR*':>5} {'k [1/m]':>9} {'f':>11} {'σ(ΔC)':>11} "
        f"{'share of Σ_ΔM':>14}"
    )
    for i in range(len(md["f0"])):
        print(
            f"    {md['kR0'][i]:5.2f} {md['k0'][i]:9.4f} {md['f0'][i]:+11.3e} "
            f"{md['sigma_C0'][i]:11.3e} {100*md['share_dM'][i]:13.1f} %"
        )
    ka, sa = md["k_all"], md["sigma_all"]
    o = np.argsort(ka)
    i_pk = int(np.argmax(sa))
    print("\n    propagated coefficient σ, listed against basis wavenumber k:")
    print(
        f"      lowest k={ka[o][0]:.3f} → σ={sa[o][0]:.2e};  "
        f"largest σ at k={ka[i_pk]:.3f} → σ={sa[i_pk]:.2e}"
    )
    print(
        "      This covariance is inferred from white noise on the field "
        "samples, through the plain LS fit."
    )
    print(
        "    → Σ_Δσ carries k² on top of that growth (the inversion is a "
        "differentiation);\n      Σ_ΔM carries none — the k from the derivative is "
        "cancelled by the 1/k from the\n      radial integral.  This does not "
        "guarantee small mass bias."
    )
    print(
        f"\n    map-error coherence: Σ_Δσ is {cov['n_grid']} × {cov['n_grid']} but has "
        f"rank ≤ {cov['rank_max']},"
    )
    print(
        f"      so the errors are correlated: 1/e correlation length "
        f"{cov['corr_len']:.2f} {_U['len']} vs shortest\n      included basis wavelength "
        f"2π/k_max = {cov['lam_min']:.2f} {_U['len']}.  Refining the grid does not buy "
        f"independent points."
    )
    st = cov.get("selftest")
    if st:
        print(
            f"\n    checks: f_ΔMᵀ·ΔCS = footprint integral of the map to {st['e_int']:.1e};"
            f"\n      equal-variance modes give an "
            f"azimuth-independent σ map to {st['aniso']:.1e} (isotropy test)."
        )
    print(
        "    NOTE: formal covariance only.  Bandlimit truncation, mass moved past "
        "ρ>R*,\n      and the thin-sheet idealization are excluded.  The Monte "
        "Carlo tests\n      propagation of the assumed CS errors, not physical accuracy."
    )


def _tex(v, nd=2):
    """A number as LaTeX scientific notation, or plain if it is O(1)."""
    if not np.isfinite(v):
        return r"\mathrm{n/a}"
    if v == 0:
        return "0"
    if float(v).is_integer() and abs(v) < 1e5:
        return f"{int(v)}"  # mode counts and the like, not 8.00
    if 1e-2 <= abs(v) < 1e4:
        return f"{v:.{nd}f}"
    e = int(np.floor(np.log10(abs(v))))
    return rf"{v / 10 ** e:.{nd}f}\times10^{{{e}}}"


def relative_error_percent(estimate, truth):
    """Signed percentage error, 100 * (estimate - truth) / truth.

    The sign is retained: positive means an overestimate relative to the
    signed reference value and negative means an underestimate.  This helper
    is used for mass-validation displays so ratios are not mistaken for
    errors.  The reference must be finite and nonzero.
    """
    estimate, truth = np.asarray(estimate, float), np.asarray(truth, float)
    if not np.all(np.isfinite(estimate)) or not np.all(np.isfinite(truth)):
        raise ValueError("estimate and truth must be finite")
    if np.any(truth == 0):
        raise ValueError("relative percentage error is undefined for truth = 0")
    return 100.0 * (estimate - truth) / truth


def latex_tables(res, cov=None):
    """
    The paper's tables, ready to paste.  The figures carry no numbers — as in
    the GLOBAL scripts — so everything quotable is emitted here instead.
    """
    R, a = res["R_star"], res["alpha"]
    cov = cov if cov is not None else res.get("cov")
    print(f"\n{SEP}\n  LaTeX tabular bodies (figures carry no numbers)\n{SEP}")

    print("\n  % Table — TAG analysis geometry")
    for lab, v, u in [
        ("Cylinder radius $R^*$", R, "m"),
        ("Cylinder height $H$", res["H"], "m"),
        ("Bessel extension $\\alpha$", a, "--"),
        ("Sheet plane $z_0$", res["z_sheet"], "m"),
        ("Azimuthal orders $M_c$", res["m_max"], "--"),
        ("Radial modes per order (one per $kR^*$)", len(res["kr_set"]), "--"),
        ("CH coefficients", res["basis"]["n_coef"], "--"),
        ("Condition number (column-equilibrated)", res["fit_cond"], "--"),
    ]:
        print(rf"  {lab} & ${_tex(v)}$ & {u} \\")

    print("\n  % Table — mass recovered by the differenced CH inversion")
    ratio = res["dM_est"] / res["dM_true"]
    mass_error = relative_error_percent(res["dM_est"], res["dM_true"])
    for lab, v, u in [
        ("Gravimetric $\\Delta M$", res["dM_est"], "kg"),
        ("Geometric truth $\\Delta M$", res["dM_true"], "kg"),
        ("Recovery ratio", ratio, "--"),
        ("Relative mass error", mass_error, "\\%"),
        ("Equivalent $\\Delta V$", res["dM_est"] / res["density"], "m$^3$"),
        ("Mean $\\Delta h$", res["dh_equiv"], "m"),
        ("Effective $\\Delta\\varrho$", res["delta_rho"], "kg\\,m$^{-3}$"),
        ("Density of the moved material $\\Delta M/\\Delta V_\\mathrm{DTM}$",
         res["rho_moved"], "kg\\,m$^{-3}$"),
        ("Relative signal $\\Delta U/U$", res["sig_ratio"], "--"),
    ]:
        print(rf"  {lab} & ${_tex(v, 3)}$ & {u} \\")

    print("\n  % Table — surface-density map quality (validation against the DTM)")
    rows = [
        ("Map RMSE, whole disc", res["map_error_rmse_peak"], "\\% of $\\max|\\Delta\\varrho|$"),
        ("Correlation with truth, whole disc", res["map_corr"], "--"),
    ]
    for lab, v, u in rows:
        print(rf"  {lab} & ${_tex(v, 3)}$ & {u} \\")

    if cov is None:
        return
    sd, dM = cov["sigma_dM"], res["dM_est"]
    rows = [
        ("Gravimeter noise per station (per component)", GRAV_SIGMA_UGAL, "$\\mu$Gal"),
        ("Hover stations per epoch (= field points)", cov["field_n_samples"], "--"),
    ]
    scale_row = (
        "noise factor at which $\\Delta M$ drops to $3\\sigma$",
        abs(dM) / (3.0 * sd) if sd else float("nan"),
        "--",
    )
    print("\n  % Table — formal uncertainty of the moved mass (dispersion only)")
    for lab, v, u in rows + [
        ("$\\sqrt{\\Sigma_{\\Delta M}}$", sd, "kg"),
        (
            "as a fraction of $\\Delta M$",
            100 * sd / abs(dM) if dM else float("nan"),
            "\\%",
        ),
        scale_row,
        ("Density of the moved material, $1\\sigma$", res["sigma_rho_moved"],
         "kg\\,m$^{-3}$"),
        ("Map-error correlation length", cov["corr_len"], "m"),
        ("Shortest included basis wavelength", cov["lam_min"], "m"),
    ]:
        cell = rf"\text{{{v}}}" if isinstance(v, str) else _tex(v, 3)
        print(rf"  {lab} & ${cell}$ & {u} \\")

    if "mc" in cov:
        mc = cov["mc"]
        print("\n  % Table — Monte-Carlo verification of the analytic covariance")
        r_dM = (
            mc["mc_sigma_dM"] / mc["an_sigma_dM"]
            if mc["an_sigma_dM"] > 0
            else float("nan")
        )
        observed = mc["an_sigma_map"] > 0
        rat = mc["mc_sigma_map"][observed] / mc["an_sigma_map"][observed]
        tol = 100.0 / np.sqrt(2.0 * mc["n_map"])  # the map is the shallower one
        for lab, v, u in [
            ("Noise realizations, $\\Delta M$", mc["n_mc"], "--"),
            ("Noise realizations, map", mc["n_map"], "--"),
            ("MC $\\sqrt{\\Sigma_{\\Delta M}}$", mc["mc_sigma_dM"], "kg"),
            ("Analytic $\\sqrt{\\Sigma_{\\Delta M}}$", mc["an_sigma_dM"], "kg"),
            ("Ratio MC/analytic", r_dM, "--"),
            (
                "Map ratio, median",
                float(np.median(rat)) if rat.size else float("nan"),
                "--",
            ),
            (
                "Map ratio, worst point",
                float(np.max(np.abs(rat - 1.0)) + 1.0) if rat.size else float("nan"),
                "--",
            ),
            ("MC precision on a std", tol, "\\%"),
        ]:
            print(rf"  {lab} & ${_tex(v, 3)}$ & {u} \\")

    print(
        "\n  % Table — zonal weight budget: only these modes enter $\\Sigma_{\\Delta M}$"
    )
    print(r"  % kR* & k [1/m] & f & sigma(dC) & share of Sigma_dM [%]")
    md = cov["modal"]
    for n in range(len(md["f0"])):
        print(
            rf"  ${_tex(md['kR0'][n])}$ & ${_tex(md['k0'][n], 3)}$ & ${_tex(md['f0'][n])}$ & "
            rf"${_tex(md['sigma_C0'][n])}$ & ${100 * md['share_dM'][n]:.1f}$ \\"
        )


def latex_tag_table(res, cov):
    """
    The paper's TAG summary table, ΔM and Δσ side by side, row for row.

    Both columns describe the SAME linear flat-sheet inverse (`wahr_invert`):
    ΔM = f_ΔMᵀ ΔCS and Δσ = F_σ ΔCS.  The map column therefore uses
    `sigma_map_flat`, never the terrain-refined map, which has no covariance.
    A map has no single value, so each row reduces it the same way:
      recovered / true  → max|Δσ| of each map
      ratio             → ratio of those peaks
      error             → median over the disc of |Δσ̂ − Δσ| / max|Δσ|
      formal 1σ         → median over the disc of √Σ_Δσ
      relative 1σ       → that median / recovered peak (ΔM: / |ΔM̂|)
      MC/analytic       → median over the disc of the pointwise std ratio
    """
    sm = np.asarray(res["sigma_map_flat"], float)
    st = np.asarray(res["sigma_true"], float)
    dM, dM_t = res["dM_est"], res["dM_true"]
    pk, pk_t = float(np.abs(sm).max()), float(np.abs(st).max())
    map_err = float(np.median(np.abs(100.0 * (sm - st) / pk_t)))
    sd_map = float(np.median(cov["sigma_map_1sig"]))

    def num(v, nd=3):
        return f"${_tex(v, nd)}$"

    kg, sd_u = "~kg", r"~kg\,m$^{-2}$"
    rows = [
        ("Recovered", num(dM) + kg, num(pk, 0) + sd_u),
        ("True", num(dM_t) + kg, num(pk_t, 0) + sd_u),
        ("Recovery ratio", num(dM / dM_t), num(pk / pk_t)),
        (
            r"Relative error",
            f"${relative_error_percent(dM, dM_t):+.2f}$\\%",
            f"${map_err:.1f}$\\%",
        ),
        (
            r"Formal $1\sigma$, hovering gravimeter",
            num(cov["sigma_dM"], 1) + kg,
            num(sd_map, 1) + sd_u,
        ),
    ]
    s_f = 100 * cov["sigma_dM"] / abs(dM)
    rows.append(
        (
            r"Formal $1\sigma$ / recovered, gravimeter",
            f"${_tex(s_f, 3)}$\\%",
            f"${_tex(100 * sd_map / pk, 3)}$\\%",
        )
    )
    n_formal = len(rows)
    mc = cov.get("mc")
    if mc is not None:
        ok = mc["an_sigma_map"] > 0
        rat = mc["mc_sigma_map"][ok] / mc["an_sigma_map"][ok]
        rows.append(
            (
                r"MC/analytic $1\sigma$ ratio",
                num(mc["mc_sigma_dM"] / mc["an_sigma_dM"]),
                num(float(np.median(rat))),
            )
        )

    print("\n  % Table — TAG summary: mass and map, row for row (flat-sheet inverse)")
    out = [
        r"\begin{table}[htbp]",
        r"\fontsize{9}{10}\selectfont",
        r"\caption{TAG Mass-Change Recovery and Formal Uncertainty}",
        r"\label{tab:tag}",
        r"\centering",
        r"\begin{tabular}{lcc}",
        r"\hline",
        r"Quantity & Mass change $\Delta M$ & Surface density $\Delta\sigma$$^a$ \\",
        r"\hline",
    ]
    # rules between recovery | formal 1σ | Monte Carlo check
    breaks = {4, n_formal}
    for i, (lab, a, b) in enumerate(rows):
        if i in breaks:
            out.append(r"\hline")
        out.append(rf"{lab} & {a} & {b} \\")
    note = (
        r"\multicolumn{3}{l}{\footnotesize $^a$\,Flat-sheet map. Recovered, true, "
        r"ratio: $\max|\Delta\sigma|$; error: median of "
        r"$|\Delta\hat\sigma-\Delta\sigma|/\max|\Delta\sigma|$;} \\"
    )
    note_b = (
        r"\multicolumn{3}{l}{\footnotesize \phantom{$^a$}\,$1\sigma$ and MC ratio: "
        r"median over the disc"
        + (
            "; MC with ${}$ / ${}$ draws".format(
                *(
                    rf"{n / 10 ** int(np.log10(n)):g}\times10^{{{int(np.log10(n))}}}"
                    for n in (mc["n_mc"], mc["n_map"])
                )
            )
            if mc is not None
            else ""
        )
        + r".} \\"
    )
    out += [r"\hline", note, note_b, r"\end{tabular}", r"\end{table}"]
    for line in out:
        print("  " + line)


def latex_review_tables(plane, sysb, req, rob=None):
    """Section 4c's tables, ready to paste (tabular bodies, as `latex_tables`)."""
    print("\n  % Table — systematic ΔM error of the flat-sheet inverse (noise-free)")
    p = sysb["parts"]
    for lab, v in [
        ("Basis and sampling (sheet on the plane)", p["basis"]),
        ("Sheet heights (sheet on the slab mid-surface)", p["heights"]),
        ("Slab thickness and mass outside the footprint", p["thickness"]),
        ("Net (this run)", sysb["real"]["dM_err"]),
    ]:
        print(rf"  {lab} & ${100 * v:+.1f}$ \% \\")
    print(rf"  RSS of the parts & ${100 * sysb['rss']:.1f}$ \% \\")
    print(rf"  Sheet-plane slope $\mathrm{{d}}(\Delta M/\Delta M_\mathrm{{true}})/\mathrm{{d}}z_0$ "
          rf"& ${100 * plane['slope_per_m']:+.1f}$ \% m$^{{-1}}$ \\")
    print(rf"  Plane from the pre-TAG DTM alone ($z_0{plane['d_pre_m']:+.2f}$ m), "
          rf"$\Delta M/\Delta M_\mathrm{{true}}$ & ${plane['ratio_pre']:.3f}$ & -- \\")

    print("\n  % Table — survey requirement: N_st & sqrt(Sigma_dM) at 1 µGal [kg] & "
          "n-sigma at 1 µGal & sigma_st for 3sigma & for 5sigma [µGal] & survey [d]")
    for r in req["rows"]:
        print(rf"  ${r['n']}$ & ${_tex(float(round(r['sd_per_ugal'] * TO_SI['mass'], -1)))}$ & "
              rf"${r['nsig_1ugal']:.1f}$ & ${r['smax3']:.2f}$ & ${r['smax5']:.2f}$ & "
              rf"${r['days']:.0f}$ \\")

    if rob is None:
        return
    print("\n  % Table — robustness: variant & dM/true & sigma/|dM| [%] & n-sigma & "
          "step-1 max [%] & model error [µGal] & map RMSE [%] & map corr")
    for r in rob["rows"]:
        print(rf"  {r['label']} & ${r['ratio']:.3f}$ & ${100 * r['rel_sd']:.1f}$ & "
              rf"${r['nsig']:.1f}$ & ${100 * r['s1_max']:.2f}$ & ${r['s1_rms']:.2f}$ & "
              rf"${r['map_rmse']:.1f}$ & ${r['map_corr']:.2f}$ \\")
    print(rf"  % station draws: ΔM/true = {rob['draw_mean']:.3f} ± {rob['draw_std']:.3f} "
          rf"(1σ, {rob['n_draws']} draws)")


def plot_requirement(req, outdir=None):
    """
    fig9: the survey a detection needs.  The largest station noise σ_st that
    still detects the design ΔM at 3σ and 5σ, against the number of stations
    per epoch (√Σ_ΔM ∝ σ_st exactly, so each curve is one fit per N_st).  The
    run sits at the marker; below the dotted line the m < 6 model error would
    exceed the station noise and the order count would have to grow.
    """
    if not outdir:
        return []
    n = np.array([r["n"] for r in req["rows"]], float)
    s3 = np.array([r["smax3"] for r in req["rows"]])
    s5 = np.array([r["smax5"] for r in req["rows"]])
    fig, ax = plt.subplots(figsize=FS)
    ax.fill_between(n, 1e-3, s3, color=FIG.tint(FIG.BLUE, 0.10), lw=0, zorder=1)
    ax.plot(n, s3, "-o", color=FIG.BLUE, lw=1.0, ms=3.2, zorder=4,
            label=r"$3\sigma$ Detection", **{k: v for k, v in FIG.marker(FIG.BLUE).items()
                                               if k != "color"})
    ax.plot(n, s5, "--s", color=FIG.VERMILLION, lw=1.0, ms=3.0, zorder=4,
            label=r"$5\sigma$ Detection", **{k: v for k, v in FIG.marker(FIG.VERMILLION).items()
                                               if k != "color"})
    ax.axhline(req["model_err"] / ACC_SCALE, color="0.35", ls=":", lw=0.8, zorder=2,
               label=rf"Step-1 Model Error ($m<{CH_M_MAX}$)")
    ax.plot(req["n_run"], GRAV_SIGMA_UGAL, marker="*", ms=8, zorder=6, ls="none",
            label="This Study", **FIG.marker(CH_VIOLET))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n, [f"{v:g}" for v in n])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    yt = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    ax.set_yticks(yt, [f"{v:g}" for v in yt])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlim(n[0] / 1.15, n[-1] * 1.15)
    ax.set_ylim(min(s5.min(), req["model_err"] / ACC_SCALE) / 1.6, s3.max() * 1.6)
    ax.set_xlabel(r"Hover Stations per Epoch $N_\mathrm{st}$  [-]")
    ax.set_ylabel(rf"Station Noise $\sigma_\mathrm{{st}}$  [{_UL['acc']}]")
    FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE)
    _grid(ax)
    _save(fig, outdir, "fig9_requirement.pdf")
    return [fig]


def covariance_mc(res, cov, n_mc=200000, n_map=20000, seed=3, batch_size=256):
    """
    Draw ΔCS ~ N(res['d_coeffs'], L Lᵀ) and invert every draw.
    No field samples, field noise or coefficient refits are used; scatter of
    the field-point geometry is a separate effect (Section 5b).

    The inversion is linear: evaluating the functionals on coefficient errors
    and adding the nominal result equals inverting each perturbed coefficient
    vector.  Both independent and correlated coefficient errors are supported.
    Map moments are accumulated in batches to avoid an n_grid*n_map allocation.
    Only res['d_coeffs'] is needed from the nominal fit; all other inputs are
    the coefficient covariance and the propagation functionals in cov.
    """
    for name, value in (("n_mc", n_mc), ("n_map", n_map), ("batch_size", batch_size)):
        minimum = 1 if name == "batch_size" else 2
        if not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    dc = np.asarray(res["d_coeffs"], float)
    if dc.ndim != 1 or not np.isfinite(dc).all():
        raise ValueError("d_coeffs must be a finite coefficient vector")
    fL, FL = cov["fL"], cov["FL"]  # the functionals applied to the factor L
    rng = np.random.default_rng(seed)
    n_map = min(n_map, n_mc)
    dM_err = np.empty(n_mc)
    map_mean = np.zeros(cov["F_sigma"].shape[0])
    map_m2 = np.zeros_like(map_mean)
    count = 0
    for start in range(0, n_mc, batch_size):
        stop = min(start + batch_size, n_mc)
        z = rng.normal(size=(stop - start, fL.size)).T  # ΔCS error = L z
        dM_err[start:stop] = fL @ z
        take = min(stop, n_map) - start
        if take > 0:
            maps = FL @ z[:, :take]
            mean = maps.mean(axis=1)
            delta = mean - map_mean
            total = count + take
            map_m2 += np.sum((maps - mean[:, None]) ** 2, axis=1)
            map_m2 += delta**2 * count * take / total
            map_mean += delta * take / total
            count = total
    nominal_mass = float(cov["f_dM"] @ dc)
    nominal_map = cov["F_sigma"] @ dc
    an_map = np.ravel(cov["sigma_map_1sig"])
    return dict(
        dM_err=dM_err,
        dM_samples=nominal_mass + dM_err,
        mc_mean_dM=nominal_mass + float(dM_err.mean()),
        mc_sigma_dM=float(dM_err.std(ddof=1)),
        an_sigma_dM=float(cov["sigma_dM"]),
        mc_mean_map=nominal_map + map_mean,
        mc_sigma_map=np.sqrt(np.maximum(map_m2 / (count - 1), 0.0)),
        an_sigma_map=an_map,
        n_mc=n_mc,
        n_map=n_map,
        seed=seed,
    )


def plot_covariance_mc(res, cov, outdir=FIG_DIR, n_mc=200000, n_map=20000, mc=None):
    """
    The predicted 1-sigma map of Delta sigma against the one the Monte-Carlo
    actually produces and the relative error between them (one row, one file),
    plus the Delta M histogram.

      ANALYTIC   sqrt(diag(F Sigma_dCS F^T)), the pointwise 1-sigma the
                 covariance predicts, before any sampling.
      NUMERICAL  the spread of `n_map` noise realizations pushed through the
                 same inversion, measured point by point.
      ERROR      100 (numerical - analytic) / analytic, in percent: the same
                 comparison the ratio panel used to make, but read straight off
                 the colour bar as a discrepancy instead of as a number near 1,
                 and on the same signed convention as the other error maps in
                 this file.  Agreement means the two differ only by Monte-Carlo
                 scatter, of size 1/sqrt(2 n_map) at this many draws; the
                 colour range is four times that, so anything structural would
                 be unmistakable.
      MASS       Delta M is a scalar, so one histogram against its predicted
                 Gaussian, in its own file.

    The two sigma maps share one colour scale; the error panel keeps its own.

    Returns (list of figures, the Monte-Carlo dict).
    """
    mc = covariance_mc(res, cov, n_mc=n_mc, n_map=n_map) if mc is None else mc
    RHO, PHI, R = res["RHO"], res["PHI"], res["R_star"]
    Xp, Yp = RHO * np.cos(PHI), RHO * np.sin(PHI)
    Xw, Yw = _polar_closed(Xp), _polar_closed(Yp)
    _wrap = _polar_closed
    tc = np.linspace(0, 2 * np.pi, 200)

    an = mc["an_sigma_map"].reshape(RHO.shape)
    nu = mc["mc_sigma_map"].reshape(RHO.shape)
    rel = 100.0 * np.divide(nu - an, an, out=np.full_like(nu, np.nan), where=an > 0)
    tol = 1.0 / np.sqrt(2.0 * mc["n_map"])

    # The three maps are one row of one file; the mass keeps its own.  Delta
    # sigma is a field and its three maps are read against each other; Delta M
    # is a scalar and needs a histogram, which in a cell of that row would have
    # the wrong shape.
    vmax = max(an.max(), nu.max())

    def _decor(ax):
        """Footprint circle, equal aspect and axis labels, on every map."""
        ax.plot(R * np.cos(tc), R * np.sin(tc), "k--", lw=0.6, alpha=0.65)
        ax.set_aspect("equal")
        ax.set_xlabel(rf"$x-x_0$  [{_UL['len']}]")
        ax.set_ylabel(rf"$y-y_0$  [{_UL['len']}]")

    fig4, axs4 = plt.subplots(1, 3, figsize=FS_ROW, layout="constrained")
    for ax, mp, lab in (
        (
            axs4[0],
            an,
            rf"Analytic $\sigma_{{\Delta\varrho}}$  [{_UL['sd']}]",
        ),
        (
            axs4[1],
            nu,
            rf"Monte-Carlo $\sigma_{{\Delta\varrho}}$  [{_UL['sd']}]",
        ),
    ):
        # one-signed uncertainty map: GLOBAL's viridis_r, no zero contour
        c = _map(ax, Xw, Yw, _wrap(mp), "viridis_r", 0.0, vmax, bold=None)
        _cbar_top(fig4, c, ax, lab)
        _decor(ax)

    ve = 400.0 * tol  # +-4 sigma of the Monte-Carlo scatter itself, in percent
    cr = _map(axs4[2], Xw, Yw, _wrap(rel), "RdBu_r", -ve, ve, bold=0.0)
    _cbar_top(
        fig4, cr, axs4[2],
        r"$(\sigma_{\Delta\varrho,\mathrm{MC}}"
        r"-\sigma_{\Delta\varrho,\mathrm{Analytic}})"
        r"/\sigma_{\Delta\varrho,\mathrm{Analytic}}$  "
        + (r"[\%]" if USE_TEX else "[%]"),
    )
    _decor(axs4[2])
    _save(fig4, outdir, "fig4_covariance_map.pdf")
    figs = [fig4]

    # ── the mass, on its own: a scalar, so one histogram against its predicted
    # Gaussian.  Kept in kg rather than normalized — the kilograms make the size
    # of the uncertainty readable straight off the axis.
    fig_m, ax = plt.subplots(figsize=FS)
    e, sd = mc["dM_err"], mc["an_sigma_dM"]
    if sd > 0:
        # MCMC histogram: translucent fill + outline; the analytic Gaussian in
        # vermillion over it (the SRIF curve of the MCMC figures), its ±1σ as
        # dashed vermillion verticals
        h_mc = FIG.hist_step(ax, e, 60, FIG.BLUE, density=True, zorder=2,
                             label="Monte-Carlo Draws")
        xg = np.linspace(e.min(), e.max(), 400)
        ax.plot(
            xg,
            np.exp(-0.5 * (xg / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
            color=FIG.VERMILLION,
            lw=1.1,
            zorder=4,
            label=r"Analytic $N(0,\sigma_{\Delta M}^{2})$",
        )
        for k in (-1, 1):
            ax.axvline(
                k * sd,
                color=FIG.VERMILLION,
                ls="--",
                lw=0.8,
                zorder=3,
                label=r"Analytic $\pm\sigma_{\Delta M}$" if k == 1 else None,
            )
    else:
        h_mc = None
        ax.axvline(0, color="k", label="Zero Assumed Mass Variance")
    ax.set_xlabel(
        rf"$\Delta M_{{\mathrm{{draw}}}}-\Delta M_{{\mathrm{{nominal}}}}$  [{_UL['mass']}]"
    )
    ax.set_ylabel(f"PDF  [1/{_U['mass']}]")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(FIG.FS_SMALL)
    _grid(ax, axis="y")
    h_, l_ = ax.get_legend_handles_labels()
    if h_mc is not None:
        h_, l_ = [h_mc] + h_, ["Monte-Carlo Draws"] + l_
    # three entries, one row above the axes (clear of the y offset text)
    FIG.legend_above(ax, h_, l_, ncol=3, y=1.05, fontsize=FIG.FS_NOTE, columnspacing=1.0)
    _save(fig_m, outdir, "fig5_covariance_mass.pdf")
    return figs + [fig_m], mc


def _selftest_covariance(res, cov):
    """
    Consistency checks the derivation implies.
      1. f_ΔMᵀ ΔCS (the closed-form J₁ integral) equals the footprint integral
         of the map F_Δσ ΔCS, by Gauss–Legendre quadrature over ρ < R*.
      2. If Σ_ΔCS is diagonal with equal cos/sin variance per (m, k), the 1σ
         map is a function of ρ ALONE (cos²+sin² = 1) — isotropic even though
         the recovered feature is not.
      3. The epochs are fitted to the TOTAL field (Bennu's bulk included);
         the ΔM of C_post − C_pre equals that of a fit to the difference
         field alone, because the static bulk cancels in ΔCS.
    """
    basis, dc = res["basis"], res["d_coeffs"]
    R = basis["R_star"]
    x, w = np.polynomial.legendre.leggauss(96)
    rq = 0.5 * R * (x + 1.0)
    pq = np.linspace(0, 2 * np.pi, 4 * basis["m_max"] + 8, endpoint=False)
    RQ, PQ = np.meshgrid(rq, pq, indexing="ij")
    sq = (sigma_functional(RQ, PQ, basis) @ dc).reshape(RQ.shape)
    dM_quad = float((0.5 * R * w * rq) @ sq.mean(axis=1)) * 2 * np.pi
    e_int = abs(dM_quad - res["dM_est"]) / (abs(res["dM_est"]) + 1e-30)
    assert e_int < 1e-8, f"mass functional ≠ footprint integral of the map ({e_int:.1e})"

    d = cov["sigma_cs"] ** 2
    d_iso = 0.5 * (d + d[basis["pair"]])  # equal cos/sin variance per (m, k)
    v = np.einsum("gk,k,gk->g", cov["F_sigma"], d_iso, cov["F_sigma"]).reshape(
        res["RHO"].shape
    )
    aniso = float(np.max(np.ptp(v, axis=1) / (np.mean(v, axis=1) + 1e-300)))
    assert aniso < 1e-9, f"equal-variance modes gave an anisotropic map ({aniso:.1e})"
    out = dict(e_int=e_int, aniso=aniso)

    op = res["fit_op"]
    f = cov["f_dM"]
    rp, pp, zp, db = res["field_draws"][0]
    dM_diff = f @ (op["W"] @ (op["Ut"] @ db))  # the fit of the DIFFERENCE field
    bg_dM = abs(f @ (res["c_post"] - res["c_pre"]) - dM_diff) / abs(dM_diff)
    # round-off only: the bulk's coefficients are ~1e3× the TAG change
    assert bg_dM < 1e-6, f"background leaked into ΔM ({bg_dM:.1e})"
    out.update(bg_dM=bg_dM, bg_depth=BENNU_R_SITE_SI)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4c — SYSTEMATICS, ROBUSTNESS AND THE SURVEY REQUIREMENT
# ═══════════════════════════════════════════════════════════════════════════
# Section 4b is noise only.  These functions measure what it leaves out — the
# thin-sheet and basis systematics, the two choices made from the DTMs (sheet
# plane, site centre), the single station draw, the cylinder's size, the terms
# the synthetic omits — and turn the noise result into the survey a detection
# needs.  None of them changes the reported ΔM or map.


def plane_sensitivity(res, deltas_m=(-0.5, -0.25, 0.25, 0.5)):
    """
    ΔM against the sheet plane, EXACT and without refitting.  Moving the plane
    by δ multiplies column k of the design by e^{kδ}, so the plain-LS
    coefficients become c e^{−kδ} — the fitted FIELD is unchanged — while the
    thin-sheet functional f_ΔM stays the same: only the depth at which the
    inverse places the mass moves.  Also the plane a PRE-TAG DTM alone gives
    (its mean height over the footprint), the choice that needs no post-TAG
    DTM.  deltas in metres.  Returns ΔM/ΔM_true per shift and the slope.
    """
    b, dc, L = res["basis"], res["d_coeffs"], TO_SI["length"]
    f, k, t = mass_functional(b), b["k"], res["dM_true"]

    def ratio(d):  # d in working length units
        return float(f @ (dc * np.exp(-k * d))) / t

    d_pre = res["z_sheet_pre_mean"] - res["z_sheet"]
    return dict(
        deltas_m=np.asarray(deltas_m, float),
        ratio=np.array([ratio(d / L) for d in deltas_m]),
        ratio_0=ratio(0.0),
        slope_per_m=-float(f @ (k * dc)) / t / L,  # d(ΔM/true)/dz0 per metre
        d_pre_m=d_pre * L,
        ratio_pre=ratio(d_pre),
    )


def systematic_budget(res):
    """
    The ΔM and map error of the flat-sheet inverse, split into parts on the
    run's own stations (same fit, same inverse, noise-free):
      basis      the TRUE Δσ map as a sheet ON the plane z0 — exactly what the
                 inverse assumes — forward-modelled (`sheet_forward`), fitted
                 and inverted: what the band-limited basis and the sampling
                 alone cost;
      heights    the same sheet draped on the slab's mid-surface
                 (h_pre + h_post)/2: what the terrain relief adds;
      thickness  the real 3-D slab (the run itself): the remainder — the
                 slab's thickness, and mass moved outside the footprint.
    The two synthetic sheets are scored against their own grid mass, the run
    against ΔM_true.  The parts are signed and partly cancel; their RSS is the
    systematic to quote.
    """
    RHO, PHI, st = res["RHO"], res["PHI"], res["sigma_true"]
    cen, z0 = (res["cx"], res["cy"]), res["z_sheet"]
    rp, pp, zp, _ = res["field_draws"][0]
    op, b = res["fit_op"], res["basis"]
    dA = RHO * (RHO[1, 0] - RHO[0, 0]) * (2.0 * np.pi / RHO.shape[1])
    m_grid = float((st * dA).sum())
    pk = float(np.abs(st).max())
    XY = np.column_stack(
        [(cen[0] + RHO * np.cos(PHI)).ravel(), (cen[1] + RHO * np.sin(PHI)).ravel()]
    )
    h_mid = 0.5 * (res["h_pre"] + res["h_post"])
    zeta_mid = RegularGridInterpolator((res["gx"], res["gy"]), h_mid)(XY).reshape(
        RHO.shape
    ) - z0
    out = dict(m_grid=m_grid)
    for name, zeta in (("basis", np.zeros_like(RHO)), ("heights", zeta_mid)):
        d = sheet_forward(st, zeta, RHO, PHI, cen, z0, rp, pp, zp)
        dM, sm, _, _ = wahr_invert(op["W"] @ (op["Ut"] @ d), b, *RHO.shape)
        out[name] = dict(dM_err=dM / m_grid - 1.0,
                         map_rmse=100.0 * float(np.sqrt(np.mean((sm - st) ** 2))) / pk)
    out["real"] = dict(dM_err=res["dM_est"] / res["dM_true"] - 1.0,
                       map_rmse=res["map_error_rmse_peak"])
    parts = dict(
        basis=out["basis"]["dM_err"],
        heights=out["heights"]["dM_err"] - out["basis"]["dM_err"],
        thickness=out["real"]["dM_err"] - out["heights"]["dM_err"],
    )
    out["parts"] = parts
    out["rss"] = float(np.sqrt(sum(v**2 for v in parts.values())))
    return out


def outside_mass_leakage(res, dist_m=(10.0, 15.0, 25.0)):
    """
    What the inverse books as FOOTPRINT mass when the mass sits OUTSIDE it:
    a point mass on the sheet plane at horizontal distance d from the axis
    (ejecta, or material shoved past R*), forward-modelled at the stations,
    fitted and inverted.  Returns the booked fraction per distance — what
    fraction of an outside mass δm leaks into ΔM.
    """
    rp, pp, zp, _ = res["field_draws"][0]
    op, f = res["fit_op"], mass_functional(res["basis"])
    out = []
    for d in dist_m:
        x, y = rp * np.cos(pp) - d / TO_SI["length"], rp * np.sin(pp)
        r3 = np.sqrt(x**2 + y**2 + zp**2) ** 3
        gx, gy, gz = -G_W * x / r3, -G_W * y / r3, -G_W * zp / r3  # unit mass
        gr, gphi = cart_to_cyl_g(gx, gy, pp)
        out.append(float(f @ (op["W"] @ (op["Ut"] @ assemble_obs_vector(gr, gphi, gz)))))
    return dict(dist_m=np.asarray(dist_m, float), fraction=np.array(out))


def hover_requirement(sigma_ugal=GRAV_SIGMA_UGAL, t_min=HOVER_T_MIN, f_hz=HOVER_FIX_HZ):
    """
    What a gravimetric σ_st asks of the hover navigation.  g = a_nav − f_acc,
    and a_nav comes from a quadratic fit to n = T·f position fixes over the
    hover: σ_a = σ_x √(720/n)/T² (the variance of the second-derivative term
    of an LS parabola through n equally spaced points), so the position
    precision per fix that keeps σ_a at σ_st is σ_x = σ_st T² √(n/720) [m].
    """
    T = 60.0 * t_min
    n = T * f_hz
    return dict(sigma_x=sigma_ugal * UGAL * T**2 * np.sqrt(n / 720.0), T_s=T, n_fix=n,
                t_min=t_min, f_hz=f_hz, sigma_ugal=sigma_ugal)


def station_requirement(res, n_list=(250, 500, 1000, 2000, 4000, 8000), seed=11):
    """
    The survey a detection needs.  For each station count N_st, the stations
    are drawn by the same rule as the run's, and √Σ_ΔM per µGal of station
    noise comes from the same plain-LS fit (the covariance needs no gravity,
    only the geometry); at the run's own N_st the run's stations are used.
    √Σ_ΔM ∝ σ_st exactly, so the largest σ_st that still detects the design
    signal at nσ is |ΔM|/(n √Σ_ΔM(1 µGal)).  The design signal is the
    geometric ΔM_true (DTM ΔV × bulk density): the mass a mission would plan
    for.  Also the survey time at HOVER_T_MIN per station, both epochs.
    """
    f = mass_functional(res["basis"])
    one_ugal = UGAL / TO_SI["acceleration"]  # 1 µGal in working units
    rows = []
    for n in sorted(set(n_list) | {res["N_field"]}):
        if n == res["N_field"]:
            op = res["fit_op"]
        else:
            rp, pp, zp, _ = make_cylinder_field_points(
                (res["cx"], res["cy"]), res["z_sheet"], res["R_star"], res["H"],
                res["h_itp"], clearance=res["clearance"], N=n, seed=seed,
            )
            op = ls_operator(build_design_matrix(rp, pp, zp, res["basis"]))
        sd = np.sqrt(2.0) * one_ugal * float(np.linalg.norm(f @ op["W"]))  # two epochs
        nsig = abs(res["dM_true"]) / sd  # significance at σ_st = 1 µGal
        rows.append(dict(n=n, sd_per_ugal=sd, nsig_1ugal=nsig, smax3=nsig / 3.0,
                         smax5=nsig / 5.0, days=2 * n * HOVER_T_MIN / 1440.0))
    return dict(rows=rows, hover=hover_requirement(), n_run=res["N_field"],
                model_err=max(res["step1"][l]["rms_abs"] for l in ("pre-TAG", "post-TAG")))


def unmodelled_terms(res):
    """
    The terms the synthetic leaves out, each sized at the site, in µGal (SI).
    Returns a list of (term, size, how it is handled).
    """
    acc = TO_SI["acceleration"] / UGAL  # working acceleration → µGal
    w = 2.0 * np.pi / (BENNU_SPIN_H * 3600.0)
    r_ax = BENNU_R_SITE_SI * np.cos(np.radians(SITE_LAT_DEG))
    g_bulk = float(np.linalg.norm(res["g_bulk"], axis=1).mean()) * acc
    g_cf = w**2 * r_ax / UGAL
    d_cf = w**2 * res["H"] * TO_SI["length"] / UGAL  # its change over the cylinder
    tide = 2.0 * 1.32712e20 / 1.495979e11**3 * res["H"] * TO_SI["length"] / UGAL
    selfg = G_SI * 10.0 / 1.0**2 / UGAL  # 10 kg of propellant 1 m from the sensor
    dV_out = res["dV_total"] - res["dV_foot"]
    leak = outside_mass_leakage(res)
    lk = ", ".join(f"{d:g} m: {100 * fr:+.0f} %" for d, fr in zip(leak["dist_m"], leak["fraction"]))
    return [
        ("Bennu bulk field", f"{g_bulk:.0f} µGal",
         "in the fitted data (step 1); static, cancels exactly in ΔC"),
        ("centrifugal (ω²r, 56° N)", f"{g_cf:.0f} µGal, varies {d_cf:.0f} µGal over H",
         "known from the spin state, removed before the fit (not harmonic: ∇·g = 2ω²); static, cancels"),
        ("solar tide over H", f"{tide:.1e} µGal", "negligible"),
        ("spacecraft self-gravity", f"{selfg:.2f} µGal per 10 kg moved 1 m from the sensor",
         "propellant used between epochs must be modelled or kept far from the sensor"),
        ("thrust, SRP, outgassing", "specific forces",
         "measured by the accelerometer itself: no bias on g; their noise is in σ_st"),
        ("thruster plumes on the regolith", "not sized",
         "a hover 1 m up must not move the surface it measures: requirement"),
        ("mass moved outside the footprint", f"{dV_out:+.2f} {_U['len']}³ inside the patch",
         "in the synthetic (systematic_budget, 'thickness')"),
        ("ejecta beyond the patch", f"booked into ΔM: {lk}",
         "fraction of an outside point mass the inverse counts as footprint mass"),
        ("moved-material density", "significance ∝ ρ_moved",
         "ΔM/ΔV_DTM is the measured density; at 800 kg/m³ the significance falls by 800/1190"),
    ], leak


def robustness_study(setup, res0, seeds=range(2, 9), centre_m=1.0,
                     clearances_m=(0.5, 1.5, 2.0), R_stars_m=(6.0, 10.0), H_m=(12.0, 20.0)):
    """
    The whole pipeline re-run with one thing changed at a time: the station
    draw (seed), the site centre (±centre_m in x and y — the centre comes from
    the DTMs' Δh), the clearance, R* and H.  Covariance on, refinement off.
    Each row: ΔM/ΔM_true, √Σ_ΔM/|ΔM|, significance, worst step-1 numbers of
    the two epochs, map RMSE and correlation.
    """
    L = TO_SI["length"]

    def row(lab, group, r):
        s1 = r["step1"]
        return dict(
            label=lab, group=group,
            ratio=r["dM_est"] / r["dM_true"],
            rel_sd=r["cov"]["sigma_dM"] / abs(r["dM_est"]),
            nsig=abs(r["dM_est"]) / r["cov"]["sigma_dM"],
            s1_max=max(s1[l]["max"] for l in ("pre-TAG", "post-TAG")),
            s1_rms=max(s1[l]["rms_abs"] for l in ("pre-TAG", "post-TAG")) / ACC_SCALE,
            ok=s1["ok"],
            map_rmse=r["map_error_rmse_peak"], map_corr=r["map_corr"],
        )

    rows = [row("baseline", "baseline", res0)]
    cx, cy = res0["cx"], res0["cy"]
    variants = [(f"seed {s}", "station draw", dict(seed=s)) for s in seeds]
    variants += [
        (f"centre {lab}", "site centre", dict(site_center=c))
        for lab, c in (
            (f"x{centre_m:+g} m", (cx + centre_m / L, cy)),
            (f"x{-centre_m:+g} m", (cx - centre_m / L, cy)),
            (f"y{centre_m:+g} m", (cx, cy + centre_m / L)),
            (f"y{-centre_m:+g} m", (cx, cy - centre_m / L)),
        )
    ]
    variants += [(f"clearance {c:g} m", "clearance", dict(clearance=c / L)) for c in clearances_m]
    variants += [(f"R* {r:g} m", "R*", dict(R_star=r / L)) for r in R_stars_m]
    variants += [(f"H {h:g} m", "H", dict(H=h / L)) for h in H_m]
    for lab, group, ov in variants:
        kw = {**setup, **ov}
        r = run_bennu_tag(**kw, do_covariance=True, refine_map=False, verbose=False)
        rows.append(row(lab, group, r))
        print(f"      {lab:<18s} ΔM/true {rows[-1]['ratio']:.3f}  ({rows[-1]['nsig']:.1f}σ)",
              flush=True)
    draws = np.array([r["ratio"] for r in rows if r["group"] in ("baseline", "station draw")])
    return dict(rows=rows, draw_mean=float(draws.mean()), draw_std=float(draws.std(ddof=1)),
                n_draws=len(draws))


def systematics_report(plane, sysb, req, terms, rob=None):
    """Print Section 4c's numbers."""
    print(f"\n{DASH}\n  SYSTEMATICS, ROBUSTNESS AND SURVEY REQUIREMENT (Section 4c)\n{DASH}")
    print(
        f"    sheet plane: ΔM/true = {plane['ratio_0']:.3f} at z0 (DTM Δ-slab centroid); "
        f"slope {100 * plane['slope_per_m']:+.1f} % per m of z0"
    )
    print("      z0 shift [m] : " + "  ".join(
        f"{d:+.2f} → {r:.3f}" for d, r in zip(plane["deltas_m"], plane["ratio"])))
    print(
        f"      pre-TAG DTM only (mean height, z0 {plane['d_pre_m']:+.2f} m): ΔM/true = "
        f"{plane['ratio_pre']:.3f} — the plane needs the post-TAG DTM"
    )
    p = sysb["parts"]
    print(
        "    ΔM systematic (noise-free, run's stations): "
        f"basis {100 * p['basis']:+.1f} %, sheet heights {100 * p['heights']:+.1f} %, "
        f"slab thickness + outside mass {100 * p['thickness']:+.1f} %\n"
        f"      → net {100 * sysb['real']['dM_err']:+.1f} %, RSS of the parts "
        f"{100 * sysb['rss']:.1f} % (quote this, not the net)"
    )
    print(
        f"    map RMSE (% of max|Δσ|): sheet on the plane {sysb['basis']['map_rmse']:.1f}, "
        f"on the mid-surface {sysb['heights']['map_rmse']:.1f}, real slab "
        f"{sysb['real']['map_rmse']:.1f}"
    )
    if rob is not None:
        print(
            f"    station draws ({rob['n_draws']}): ΔM/true {rob['draw_mean']:.3f} ± "
            f"{rob['draw_std']:.3f} (1σ) — the aliasing a single survey carries"
        )
        print(f"    {'variant':<18s} {'ΔM/true':>8s} {'σ/|ΔM|':>7s} {'nσ':>5s} "
              f"{'step1':>7s} {'err µGal':>8s} {'map %':>6s} {'corr':>5s}")
        for r in rob["rows"]:
            print(
                f"    {r['label']:<18s} {r['ratio']:8.3f} {100 * r['rel_sd']:6.1f}% "
                f"{r['nsig']:5.1f} {100 * r['s1_max']:6.3f}% {r['s1_rms']:8.2f} "
                f"{r['map_rmse']:6.1f} {r['map_corr']:5.2f}" + ("" if r["ok"] else "  step 1 FAILS")
            )
    h = req["hover"]
    print(
        f"    survey requirement (design signal ΔM_true; √Σ_ΔM ∝ σ_st exactly; "
        f"{HOVER_T_MIN:g} min per station, both epochs):"
    )
    print(f"      {'N_st':>6s} {'√Σ_ΔM(1µGal)':>13s} {'nσ @1µGal':>9s} "
          f"{'σ_st 3σ':>8s} {'σ_st 5σ':>8s} {'survey':>8s}")
    for r in req["rows"]:
        mark = "  ← this run" if r["n"] == req["n_run"] else ""
        print(
            f"      {r['n']:6d} {r['sd_per_ugal'] * TO_SI['mass']:11.3e} kg {r['nsig_1ugal']:9.1f} "
            f"{r['smax3']:6.2f} µGal {r['smax5']:6.2f} µGal {r['days']:6.1f} d" + mark
        )
    print(
        f"      hover: σ_st = {h['sigma_ugal']:g} µGal needs σ_x ≤ {100 * h['sigma_x']:.1f} cm "
        f"per position fix at {h['f_hz']:g} Hz over {h['t_min']:g} min (σ_x ∝ σ_st)"
    )
    print(
        f"      below σ_st ≈ {req['model_err'] / ACC_SCALE:.2f} µGal the m < {CH_M_MAX} model "
        f"error (step 1) would show: re-choose the orders there"
    )
    print("    unmodelled terms (sized at the site):")
    for term, size, how in terms:
        print(f"      {term:<34s} {size:<44s} {how}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════


def run_bennu_tag(
    path_pre: str = "meshes/Bennu_preTag.obj",
    path_post: str = "meshes/Bennu_afterTag.obj",
    density: float = RHO_BULK,  # bulk density (1 in NORM)
    grid_res: float = 0.30 / L_REF,  # DTM raster resolution (0.30 m)
    # Cylinder / basis parameters (SI metres)
    site_center=None,  # (x, y) [m]; None → auto-detect from Δh
    R_star: float = R_STAR_SI / L_REF,  # cylinder radius (1 in NORM)
    H: float = 16.0 / L_REF,  # cylinder height above the sheet
    clearance: float = 1.0 / L_REF,  # local terrain clearance (see __main__)
    alpha: float = CH_ALPHA,  # Bessel extension, 100 as in GLOBAL
    m_max: int = CH_M_MAX,  # azimuthal orders 0..m_max−1
    kr_set=CH_KR_SET,  # one radial mode per k·R* (ch_normalized.KR_SET)
    N_field: int = GRAV_N_STATIONS,  # field points = hover stations per epoch
    seed: int = 1,
    # covariance analysis (Section 4b)
    do_covariance: bool = True,
    refine_map: bool = True,  # terrain refinement of Δσ (Section 4a)
    verbose: bool = True,
):
    """
    Full pre/post TAG pipeline in the unit system selected by `MODE`.  Returns
    a dict of all intermediate and final results (see bottom of function).

    Fit PRE/POST coefficients once, on the same N_field points (the hover
    stations) for both epochs, to the TOTAL field (patch + Bennu's bulk,
    `bennu_bulk_field`).  Each epoch's fit is checked against held-out field
    points (`step1_check`, res["step1"]).  Separately, build Σ_ΔCS from white
    noise on the stations, σ_st from the hovering-gravimeter budget (tag_gravimeter_budget),
    pushed through the fit (field_sample_covariance), then propagate
    it to mass and density.  Call covariance_mc(res, res['cov']) to draw coefficient
    realizations; field points and gravity are not redrawn in that Monte Carlo.
    Neither number includes terrain or thin-sheet model bias.

    The sheet plane is the signed vertical centroid of the pre/post
    differential slab.  This removes the systematic upward offset that occurs
    when the mean pre-TAG height is used for a predominantly excavated source.

    The basis is the normalized set of the GLOBAL scripts (`ch_basis`), fitted
    by plain least squares (`ls_operator`): no cutoff, no prior.
    """
    if verbose:
        print(SEP)
        print("  BENNU TAG site — Cylindrical Harmonic Mass-Change Estimation")
        print("  (all quantities SI: m, kg, s)")
        print(SEP)

    # ── 1. TERRAIN → COMMON GRID → WATERTIGHT SLABS ────────────────────
    if verbose:
        print("\n[1] Rebuilding watertight slabs from DTM patches …")
    P_pre = load_terrain_points(path_pre)
    P_post = load_terrain_points(path_post)
    gx, gy, GX, GY = common_grid(P_pre, P_post, grid_res=grid_res)
    h_pre = height_map(P_pre, GX, GY)
    h_post = height_map(P_post, GX, GY)
    dh = h_post - h_pre
    dA = (gx[1] - gx[0]) * (gy[1] - gy[0])

    mesh_pre = build_slab_mesh(h_pre, gx, gy)
    mesh_post = build_slab_mesh(h_post, gx, gy)
    if verbose:
        print(f"    grid: {len(gx)} × {len(gy)} @ {grid_res} m")
        print(
            f"    pre : {len(mesh_pre.faces):6d} faces, V = {mesh_pre.volume:9.2f} {_U['len']}³"
        )
        print(
            f"    post: {len(mesh_post.faces):6d} faces, V = {mesh_post.volume:9.2f} {_U['len']}³"
        )
        print(
            f"    total ΔV (patch)  = {mesh_post.volume - mesh_pre.volume:+8.2f} {_U['len']}³"
        )

    # ── 2. TAG SITE & CYLINDER GEOMETRY ────────────────────────────────
    if site_center is None:
        site_center = locate_tag_site(dh, GX, GY)
    cx, cy = site_center
    r_grid = np.hypot(GX - cx, GY - cy)
    foot = r_grid < R_star
    z_sheet_pre_mean = float(h_pre[foot].mean())
    z_sheet = differential_sheet_plane(
        h_pre, h_post, foot, fallback=z_sheet_pre_mean
    )  # expansion plane [m]
    h_env = np.maximum(h_pre, h_post)

    basis = ch_basis(R_star, alpha, m_max, kr_set)
    scales = basis_spectral_scales(basis)

    # geometric ground truth (what the inversion should recover)
    dV_foot = float(dh[foot].sum() * dA)
    dM_true = density * dV_foot
    dV_total = float(dh.sum() * dA)
    if verbose:
        print(f"\n[2] TAG site (auto): ({cx:+.2f}, {cy:+.2f}) m")
        print(f"    cylinder R* = {R_star} m, H = {H} m")
        print(
            f"    basis: normalized CH (α = {alpha:g}), orders m < {m_max}, "
            f"kR* ∈ {{{', '.join(f'{v:g}' for v in kr_set)}}} → {basis['n_coef']} coefficients"
        )
        print(
            f"    included k range: {scales['k_min']:.4f}–{scales['k_max']:.4f} {_U['k']}"
        )
        print(
            f"    included λ range: {scales['lambda_min']:.3f}–{scales['lambda_max']:.3f} {_U['len']}"
        )
        print(
            f"    shortest m=0 wavelength (mass): {scales['lambda_min_zonal']:.3f} {_U['len']}"
        )
        print(
            f"    sheet plane z0 = {z_sheet:.2f} m "
            f"(signed Δ-slab centroid; pre-TAG mean = {z_sheet_pre_mean:.2f} m)"
        )
        print(f"    GROUND TRUTH  ΔV(ρ<R*) = {dV_foot:+.2f} {_U['len']}³")
        print(
            f"                  ΔM(ρ<R*) = {dM_true:+.4e} {_U['mass']}  (ρ={density} {_U['dens']})"
        )
        print(f"                  ΔV(patch) = {dV_total:+.2f} {_U['len']}³")

    # ── 3./4./5. FIELD POINTS, GRAVITY, NOMINAL COEFFICIENT FIT ──────────
    if verbose:
        print(f"\n[3] Building GravityEvaluable objects …", end=" ", flush=True)
    t0 = time.time()
    ev_pre = make_evaluable(mesh_pre, density)
    ev_post = make_evaluable(mesh_post, density)
    if verbose:
        print(f"done ({time.time()-t0:.1f}s)")

    h_itp = RegularGridInterpolator((gx, gy), h_env)
    if verbose:
        print(f"\n[4] Nominal field points + gravity + CS fit ({N_field} pts) …")
    t0 = time.time()
    rp, pp, zp, pts_cart = make_cylinder_field_points(
        (cx, cy),
        z_sheet,
        R_star,
        H,
        h_itp,
        clearance=clearance,
        N=N_field,
        seed=seed,
    )
    h_under = h_itp(pts_cart[:, :2])
    assert (pts_cart[:, 2] > h_under).all(), "field points intersect terrain"

    U_pre, gx_pre, gy_pre, gz_pre = eval_gravity(ev_pre, pts_cart)
    U_post, gx_post, gy_post, gz_post = eval_gravity(ev_post, pts_cart)
    gr_pre, gphi_pre = cart_to_cyl_g(gx_pre, gy_pre, pp)
    gr_post, gphi_post = cart_to_cyl_g(gx_post, gy_post, pp)
    A_des = build_design_matrix(rp, pp, zp, basis)
    op = ls_operator(A_des)
    # The gravimeter reads the TOTAL field: patch + Bennu's bulk.  The bulk is
    # the same in both epochs, so it cancels exactly in ΔC (and in db below);
    # it is added so that step 1 tests the field that would really be fitted.
    g_bulk = bennu_bulk_field(rp, zp)
    c_pre, rms_pre, rel_pre = fit_coefficients(
        A_des, gr_pre + g_bulk[:, 0], gphi_pre + g_bulk[:, 1], gz_pre + g_bulk[:, 2], op=op
    )
    c_post, rms_post, rel_post = fit_coefficients(
        A_des, gr_post + g_bulk[:, 0], gphi_post + g_bulk[:, 1], gz_post + g_bulk[:, 2], op=op
    )
    d_coeffs = c_post - c_pre
    db = assemble_obs_vector(gr_post - gr_pre, gphi_post - gphi_pre, gz_post - gz_pre)
    rel_delta = float(
        np.linalg.norm(A_des @ d_coeffs - db) / (np.linalg.norm(db) + 1e-30)
    )

    if verbose:
        print(f"    done ({time.time()-t0:.1f}s)")
        print(f"    field z above sheet ∈ [{zp.min():.2f}, {zp.max():.2f}] m")
        z_q10 = np.percentile(zp, 10)
        print(
            f"    fit: plain LS, {A_des.shape[0]} acceleration rows, condition "
            f"{op['cond']:.2e} (column-equilibrated)"
        )
        print(f"    observability k_max·z_q10 = {scales['k_max'] * z_q10:.2f}")
        print(
            f"    |g| total ≈ {np.linalg.norm(g_bulk, axis=1).mean() / ACC_SCALE:.0f} "
            f"{_U['acc']} (Bennu bulk) + patch; rel RMS fit residual  pre = "
            f"{rel_pre:.3e},  post = {rel_post:.3e}"
        )
        print(f"    rel RMS  Δ-field fit (acceleration) = {rel_delta:.3e}")

    # ── 5a. STEP-1 CHECK: does the CH fit reproduce the field off the samples?
    sigma_st = GRAV_SIGMA_UGAL * UGAL / TO_SI["acceleration"]
    step1 = step1_check(
        c_pre, c_post, ev_pre, ev_post, (cx, cy), z_sheet, R_star, H, h_itp,
        basis, clearance, op=op, sigma_g=sigma_st,
    )
    if verbose:
        step1_report(step1)

    # ── 5b. ONE FIT, NOT AN ENSEMBLE OF SMALLER ONES ───────────────────
    # Both epochs are fitted once, on the same N_field points.  An earlier
    # version averaged fits on independent smaller draws; measured on the old
    # raw basis, its mean mass error was flat in N_field (a truncation +
    # thin-sheet bias no sampling removes) and only the scatter fell, as
    # ≈ N^-0.3, the same for K·N pooled points as for K averaged fits.  The
    # pooled single fit is the simpler estimator and the one kept.
    field_draws = [(rp, pp, zp, db)]

    # ── 6. WAHR INVERSION ──────────────────────────────────────────────
    dM_est, sigma_map, RHO, PHI = wahr_invert(d_coeffs, basis)
    sigma_map_flat = sigma_map.copy()  # plain thin-sheet-on-z_sheet inverse

    # True surface-density change on the same polar grid.  Computed here, ahead
    # of the refinement, only so the refinement can RECORD its error pass by
    # pass (fig6); the iteration itself never sees it.
    dh_itp = RegularGridInterpolator((gx, gy), dh, bounds_error=False, fill_value=0.0)
    sigma_true = density * dh_itp(
        np.column_stack(
            [(cx + RHO * np.cos(PHI)).ravel(), (cy + RHO * np.sin(PHI)).ravel()]
        )
    ).reshape(RHO.shape)

    # ── TERRAIN REFINEMENT OF THE MAP (Section 4a) ─────────────────────
    # Same inverse, better forward: the moved mass is a sheet on the terrain
    # graph, not on the plane.  ΔM and the Section 4b covariance stay on the
    # plain wahr path — only the MAP is refined.
    refine_history, dM_refine_corr, refine_diag = [], 0.0, {}
    if refine_map and MAP_REFINE_ITERS > 0:
        if verbose:
            print(
                f"    terrain refinement of Δσ: {MAP_REFINE_ITERS} damped passes "
                f"(w = {MAP_REFINE_DAMPING}) using the pre-TAG DTM"
            )
        h_pre_itp = RegularGridInterpolator(
            (gx, gy), h_pre, bounds_error=False, fill_value=float(h_pre[foot].mean())
        )
        sigma_map, refine_history, dM_refine_corr, refine_diag = terrain_refine_map(
            sigma_map,
            RHO,
            PHI,
            field_draws,
            (cx, cy),
            z_sheet,
            h_pre_itp,
            density,
            basis,
            sigma_true=sigma_true,
            verbose=verbose,
        )

    # ── 6b. COVARIANCE PROPAGATION (Section 4b) ────────────────────────
    # Σ_ΔCS from white noise on each epoch's samples, pushed through the fit
    # (field_sample_covariance) — no assumption on how the epochs' coefficient
    # errors correlate.
    cov = None
    if do_covariance:
        n_pts = A_des.shape[0] // 3
        budget = tag_gravimeter_budget(n_pts)  # σ_st on every station
        sg = [b["sigma_g_ugal"] * UGAL / TO_SI["acceleration"] for b in budget]
        route = field_sample_covariance(op, n_pts, sg)
        route.update(route="field", budget=budget, doppler=tag_doppler_budget(H, n_pts))
        cov = propagate_covariance(route["L_cs"], basis, RHO, PHI)
        cov.update({k: v for k, v in route.items() if k != "L_cs"})

    # ── 7. DERIVED QUANTITIES & TRUTH COMPARISON ───────────────────────

    # Map error, normalised by the ONE scale the field has.  A POINTWISE
    # relative error 100(Δσ̂−Δσ)/Δσ is not usable here: Δσ_true is signed and
    # crosses zero over most of the disc, so the quotient blows up wherever
    # the terrain barely moved, and every summary built on it then depends on
    # a threshold chosen to hide that blow-up — the threshold, not the
    # inversion, sets the number.  Normalising by max|Δσ_true| instead is
    # defined at every point, needs no mask and no tuned constant, and keeps
    # one fixed denominator so cells, bases and refinement passes stay
    # comparable.  RMSE/peak (already the honest summary) is the same
    # quantity's quadratic mean.
    map_truth_peak = float(np.max(np.abs(sigma_true)))
    map_error_percent = (
        100.0 * (sigma_map - sigma_true) / map_truth_peak
        if map_truth_peak > 0
        else np.full_like(sigma_true, np.nan, dtype=float)
    )
    map_abs_error = np.abs(map_error_percent)
    map_error_bias = float(np.mean(map_error_percent))
    map_error_median = float(np.median(map_abs_error))
    map_error_p90 = float(np.percentile(map_abs_error, 90))
    map_error_rmse_peak = float(np.sqrt(np.mean(map_error_percent**2)))
    map_corr = float(np.corrcoef(sigma_map.ravel(), sigma_true.ravel())[0, 1])

    # ── central-peak recovery diagnostic ──────────────────────────────
    # The recovered Δσ is bandlimited: upward continuation suppresses short
    # modes and the inversion can smooth a sharp central peak.  Quantify it
    # separately from mass recovery; the finite-footprint integral is not
    # guaranteed to be preserved by truncation or the thin-sheet model.
    core = RHO[:, 0] < 1.0 / L_REF  # ρ < 1 m in either unit system
    sigma_peak_rec = float(sigma_map[core].mean())
    sigma_peak_true = float(sigma_true[core].mean())
    sigma_peak_true_pix = density * float(
        dh[np.hypot(GX - cx, GY - cy) < 1.0 / L_REF].min()
    )
    z_resolution = float(zp.min())  # field-point altitude above expansion plane
    if verbose:
        print(
            f"    Δσ central peak (ρ<1 m): recovered {sigma_peak_rec:+.0f} vs "
            f"true {sigma_peak_true:+.0f} {_U['sd']} "
            f"({sigma_peak_rec/sigma_peak_true:.2f}×; deepest pixel "
            f"{sigma_peak_true_pix:+.0f})"
        )
        print(
            f"    → peak deficit {1-sigma_peak_rec/sigma_peak_true:.0%}; "
            f"check ΔM separately below. Peak and integral accuracy can differ."
        )
        print(
            f"    map error / peak |Δσ| (whole disc, no threshold): "
            f"median |e| {map_error_median:.1f}%, p90 {map_error_p90:.1f}%, "
            f"RMSE {map_error_rmse_peak:.1f}%, mean (bias) {map_error_bias:+.1f}%, "
            f"correlation with truth {map_corr:.2f}"
        )
        if refine_history:
            # same statistic for both maps: median/p90/p98 of |error| / peak
            def _abs_stats(sm):
                e = np.abs(100.0 * (sm - sigma_true) / map_truth_peak)
                return np.median(e), np.percentile(e, 90), np.percentile(e, 98)

            f_med, f_p90, f_p98 = _abs_stats(sigma_map_flat)
            r_med, r_p90, r_p98 = _abs_stats(sigma_map)
            print(
                f"    |error|/peak  flat sheet : median {f_med:5.1f}%  "
                f"p90 {f_p90:5.1f}%  p98 {f_p98:5.1f}%"
            )
            print(
                f"                  terrain-ref: median {r_med:5.1f}%  "
                f"p90 {r_p90:5.1f}%  p98 {r_p98:5.1f}%   "
                f"(‖d−TΔσ‖/‖d‖ {refine_history[0]:.3f} → {refine_history[-1]:.3f})"
            )
            print(
                f"    ΔM diagnostic: terrain-refined ΔM = {dM_est + dM_refine_corr:.4e} "
                f"{_U['mass']} ({100*((dM_est+dM_refine_corr)/dM_true - 1):+.2f} % vs "
                f"{100*(dM_est/dM_true - 1):+.2f} % flat sheet); the reported ΔM and "
                f"its Section 4b covariance stay on the LINEAR flat-sheet functional"
            )

    V_cyl = np.pi * R_star**2 * H
    # With the DTMs as inputs, ΔV is known and gravity measures the DENSITY of
    # what moved: the quantity a sampling mission would want from this.
    rho_moved = dM_est / dV_foot
    delta_rho = dM_est / V_cyl  # effective density change in cylinder [kg/m³]
    dh_equiv = dM_est / (density * np.pi * R_star**2)  # mean elevation change [m]

    dU = U_post - U_pre
    dgz = gz_post - gz_pre
    sig_ratio = np.std(dU) / (np.sqrt(np.mean(U_pre**2)) + 1e-30)
    coeff_ratio = np.linalg.norm(d_coeffs) / (np.linalg.norm(c_pre) + 1e-30)

    if verbose:
        mass_error_percent = relative_error_percent(dM_est, dM_true)
        print(f"\n{DASH}\n  RESULTS (SI)\n{DASH}")
        print(f"  ΔM  gravimetric       = {dM_est:+.4e} {_U['mass']}")
        print(
            f"  ΔM  geometric truth   = {dM_true:+.4e} {_U['mass']}   (ρ·∫Δh dA, ρ<R*)"
        )
        print(f"  recovery ratio        = {dM_est / dM_true:8.3f}")
        print(f"  relative mass error   = {mass_error_percent:+8.2f} %")
        print(f"  ΔV  equivalent        = {dM_est/density:+.2f} {_U['len']}³")
        print(f"  mean Δh over footprint= {dh_equiv:+.4f} m")
        print(
            f"  Δρ_eff (ΔM/V_cyl)     = {delta_rho:+.4f} {_U['dens']}  (V_cyl={V_cyl:.0f} {_U['len']}³)"
        )
        print(f"  Δgz RMS               = {np.std(dgz)/ACC_SCALE:.2f} {_U['acc']}")
        rho_txt = f"{rho_moved:.0f}" + (
            f" ± {cov['sigma_dM'] / abs(dV_foot):.0f}" if cov is not None else "")
        print(
            f"  density of the moved material ΔM/ΔV_DTM = {rho_txt} {_U['dens']} "
            f"(1σ formal; ΔV_DTM = {dV_foot:+.2f} {_U['len']}³, synthetic truth "
            f"{density:g})"
        )
        print(DASH)

    res = dict(
        step1=step1,
        # geometry / DTM
        mesh_pre=mesh_pre,
        mesh_post=mesh_post,
        gx=gx,
        gy=gy,
        h_pre=h_pre,
        h_post=h_post,
        dh=dh,
        density=density,
        # cylinder
        cx=cx,
        cy=cy,
        z_sheet=z_sheet,
        z_sheet_pre_mean=z_sheet_pre_mean,
        R_star=R_star,
        H=H,
        alpha=alpha,
        m_max=m_max,
        kr_set=tuple(kr_set),
        basis=basis,
        # field points and the sampling settings
        rp=rp,
        pp=pp,
        zp=zp,
        pts_cart=pts_cart,
        clearance=clearance,
        N_field=N_field,
        seed=seed,
        field_draws=field_draws,  # the single draw's coordinates and Δ-field
        # gravity
        U_pre=U_pre,
        U_post=U_post,
        gz_pre=gz_pre,
        gz_post=gz_post,
        gr_pre=gr_pre,
        gphi_pre=gphi_pre,
        gr_post=gr_post,
        gphi_post=gphi_post,
        dU=dU,
        dgz=dgz,
        # fit
        design_matrix=A_des,  # nominal coefficient-fit diagnostics only
        fit_objective="unweighted",
        basis_scales=scales,
        fit_op=op,
        fit_cond=op["cond"],
        c_pre=c_pre,
        c_post=c_post,
        d_coeffs=d_coeffs,
        rms_pre=rms_pre,
        rms_post=rms_post,
        rel_pre=rel_pre,
        rel_post=rel_post,
        rel_delta=rel_delta,
        # inversion + truth
        dM_est=dM_est,
        dM_true=dM_true,
        dV_foot=dV_foot,
        dV_total=dV_total,
        sigma_map=sigma_map,
        sigma_map_flat=sigma_map_flat,
        refine_history=refine_history,
        refine_diag=refine_diag,
        dM_refined=dM_est + dM_refine_corr,
        sigma_true=sigma_true,
        # covariance analysis (None if do_covariance=False)
        cov=cov,
        sigma_dM=None if cov is None else cov["sigma_dM"],
        sigma_map_1sig=None if cov is None else cov["sigma_map_1sig"],
        sigma_peak_rec=sigma_peak_rec,
        sigma_peak_true=sigma_peak_true,
        sigma_peak_true_pix=sigma_peak_true_pix,
        map_error_percent=map_error_percent,  # 100 (est - true) / max|true|
        map_truth_peak=map_truth_peak,
        map_error_bias=map_error_bias,
        map_error_median=map_error_median,
        map_error_p90=map_error_p90,
        map_error_rmse_peak=map_error_rmse_peak,
        map_corr=map_corr,
        z_resolution=z_resolution,
        RHO=RHO,
        PHI=PHI,
        # derived
        V_cyl=V_cyl,
        delta_rho=delta_rho,
        dh_equiv=dh_equiv,
        sig_ratio=sig_ratio,
        coeff_ratio=coeff_ratio,
        mass_error_percent=relative_error_percent(dM_est, dM_true),
        rho_moved=rho_moved,
        sigma_rho_moved=None if cov is None else cov["sigma_dM"] / abs(dV_foot),
        g_bulk=g_bulk,
        h_itp=h_itp,
    )

    if cov is not None:
        cov["selftest"] = _selftest_covariance(res, cov)
        covariance_report(cov, res, verbose=verbose)  # reads cov["selftest"]

    return res


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 — DIAGNOSTIC PLOTS  (SI units)
# ═══════════════════════════════════════════════════════════════════════════


def plot_results(res, outdir=None):
    """Geometry, gravity change (3 panels) and recovered vs true Δσ (3 panels),
    each panel its own file.  Returns the list of figures."""
    R, H = res["R_star"], res["H"]
    cx, cy, z0 = res["cx"], res["cy"], res["z_sheet"]
    gx, gy = res["gx"], res["gy"]
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    rp, zp = res["rp"], res["zp"]
    # fig2 (a, b) draw the TAG change from the stations AND the step-1
    # held-out points: the same true field, sampled 4× denser for the picture
    held = res["step1"].get("held")
    RHO, PHI = res["RHO"], res["PHI"]
    Xp, Yp = RHO * np.cos(PHI), RHO * np.sin(PHI)
    sm, st = res["sigma_map"], res["sigma_true"]
    dU, dgz = res["dU"], res["dgz"]
    # |Delta g|, the magnitude of the acceleration change, rather than its
    # vertical component alone: the fit consumes all three components, so the
    # figure should show what changed, not one projection of it.
    dgvec = np.sqrt(
        (res["gr_post"] - res["gr_pre"]) ** 2
        + (res["gphi_post"] - res["gphi_pre"]) ** 2
        + dgz**2
    )

    if outdir:
        os.makedirs(outdir, exist_ok=True)

    def _draw_cylinder(ax, color=ACCENT, alpha=0.13, n_th=48, lw=0.9, label=None):
        """GLOBAL `draw_cylinder`: translucent lateral wall, the two end rings
        and eight generatrices, so the wall reads as a wall and not as a tint.

        The wall is deliberately faint (both halves are painted over the site,
        so the tint compounds) and the LINES carry the shape: they are what
        stays legible once the surface is 13 % opaque.
        """
        th = np.linspace(0.0, 2.0 * np.pi, n_th)
        TH, ZZ = np.meshgrid(th, [z0, z0 + H])
        ax.plot_surface(
            cx + R * np.cos(TH),
            cy + R * np.sin(TH),
            ZZ,
            color=color,
            alpha=alpha,
            linewidth=0,
            shade=False,
            zorder=6,
        )
        for t in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):  # generatrices
            ax.plot(
                [cx + R * np.cos(t)] * 2,
                [cy + R * np.sin(t)] * 2,
                [z0, z0 + H],
                color=color,
                lw=0.45,
                alpha=0.6,
                zorder=7,
            )
        for z in (z0, z0 + H):  # end rings, so the footprint reads at grazing angles
            ax.plot(
                cx + R * np.cos(th),
                cy + R * np.sin(th),
                np.full_like(th, z),
                color=color,
                lw=lw,
                alpha=0.95,
                zorder=8,
                label=label if z == z0 else None,
            )

    # ── FIGURE 1 — geometry ────────────────────────────────────────────
    # One axes, not three.  The pre- and post-TAG terrains differ only by the
    # crater, so side by side they read as the same picture twice; colouring a
    # single surface by Delta h shows precisely what changed and nothing that
    # did not.  The field points and the analysis cylinder go on the same axes,
    # so what moved and the volume it is measured over are one frame.
    W1 = 0.62 * PAGE_W  # printed width
    fig1 = plt.figure(figsize=(1.6 * W1, 1.3 * W1))
    # orthographic camera, transparent panes, small ticks (the MCMC scenes);
    # drawn in call order, so the cylinder lies over the terrain
    ax = FIG.new_3d(fig1, view=(28.0, -60.0))
    dh = np.nan_to_num(res["h_post"] - res["h_pre"])
    W = 1.9 * R
    ix, iy = np.abs(gx - cx) <= W, np.abs(gy - cy) <= W
    sel = np.ix_(ix, iy)
    GXc, GYc, hc, dhc = GX[sel], GY[sel], res["h_pre"][sel], dh[sel]
    _inside = np.hypot(GXc - cx, GYc - cy) <= R
    v = float(np.percentile(np.abs(dhc[_inside]), 99)) or 1.0
    norm = mpl.colors.Normalize(-v, v)
    cmap = plt.get_cmap("RdBu_r")
    # Δh colour over SHADED RELIEF: the terrain's own slopes lit from the
    # upper left, so boulders and the crater rim read as relief and not only
    # as colour
    from matplotlib.colors import LightSource

    step = float(gx[1] - gx[0])
    hs = LightSource(azdeg=315, altdeg=40).hillshade(hc, vert_exag=2.0, dx=step, dy=step)
    rgb = cmap(norm(dhc))[..., :3] * (0.55 + 0.45 * hs)[..., None]
    surf = ax.plot_surface(
        GXc, GYc, hc, facecolors=rgb, rstride=1, cstride=1, linewidth=0,
        antialiased=False, shade=False, zorder=1,
    )
    surf.set_rasterized(True)
    _draw_cylinder(ax, label=r"Analysis Cylinder $R^*,\,H$")
    ax.set_xlim(cx - W, cx + W)
    ax.set_ylim(cy - W, cy + W)
    ax.set_zlim(0, z0 + H)
    ax.set_box_aspect(np.array([2.0 * W, 2.0 * W, z0 + H], float))
    L_ = _UL["len"]
    FIG.style_3d(ax, labels=(f"$x$ [{L_}]", f"$y$ [{L_}]", f"$z$ [{L_}]"))
    cax = fig1.add_axes([0.9, 0.3, 0.02, 0.4])
    cbar_src = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar_src.set_array([])
    cb1 = fig1.colorbar(cbar_src, cax=cax)
    cb1.set_label(rf"$\Delta h$  [{L_}]", fontsize=FIG.FS_TEXT)
    cb1.ax.tick_params(labelsize=FIG.FS_SMALL)
    leg1 = fig1.legend(loc="lower center", fontsize=FIG.FS_NOTE, borderaxespad=0.0)

    def _attach(bb):  # colour bar right of the drawn box, legend above it
        Wf, Hf = fig1.get_size_inches()
        cax.set_position([(bb.x1 + 0.12) / Wf, (bb.y0 + 0.2 * bb.height) / Hf,
                          0.07 / Wf, 0.6 * bb.height / Hf])
        leg1.set_bbox_to_anchor(((bb.x0 + 0.5 * bb.width) / Wf, (bb.y1 + 0.02) / Hf),
                                transform=fig1.transFigure)

    crop1 = FIG.fit_3d(fig1, ax, W1, _attach, decorations=[cax, leg1])
    _save(fig1, outdir, "fig1_geometry.pdf", bbox=crop1)

    # ── FIGURE 2 — what TAG changed ────────────────────────────────────
    # Everything static cancels in the difference, so the differences ARE the
    # measurement: the absolute field panel was showing the background the
    # estimator never sees.  The first two panels are the differenced
    # observables the fit consumes; the third is what they become after
    # projection onto the Bessel-Fourier basis, i.e. the vector the mass
    # functional acts on.  Three panels, one story, ONE file: they are read in
    # sequence, and three files made the reader assemble the sequence by hand.
    def _field_cyl(ax, vals, label, diverging=True):
        # CONTINUOUS field, not the cloud that samples it.  The draw is 3-D and
        # random, so one (rho, z) is visited at many phi and by different
        # numbers of points; plotted as dots, the panel showed the sampler's
        # density as much as the field.  Averaging the draw into equal-area
        # (rho, z) cells and Gouraud-shading the result draws the axisymmetric
        # part of the differenced field — the part the m = 0 modes that carry
        # ΔM act on — with no gaps and no stipple.
        # ~13 points per cell whatever the station count (26 × 30 at 10000)
        sc_n = np.sqrt(len(rp) / 10000.0)
        n_r, n_z = max(8, round(26 * sc_n)), max(9, round(30 * sc_n))
        r_edges = np.sqrt(np.linspace(0.0, rp.max() ** 2, n_r + 1))  # equal area
        z_edges = np.linspace(zp.min(), zp.max(), n_z + 1)
        bins = [r_edges, z_edges]
        tot = np.histogram2d(rp, zp, bins=bins, weights=vals)[0]
        cnt = np.histogram2d(rp, zp, bins=bins)[0]
        M = np.divide(tot, cnt, out=np.full(tot.shape, np.nan), where=cnt > 0)
        rc = 0.5 * (r_edges[:-1] + r_edges[1:])
        zc = 0.5 * (z_edges[:-1] + z_edges[1:])
        hole = ~np.isfinite(M)
        if hole.any():  # an empty cell would punch a white hole in the shading
            Rc, Zc = np.meshgrid(rc, zc, indexing="ij")
            M[hole] = NearestNDInterpolator(
                np.column_stack([Rc[~hole], Zc[~hole]]), M[~hole]
            )(np.column_stack([Rc[hole], Zc[hole]]))
        if diverging:
            v = np.percentile(np.abs(M), 99)
            kw = dict(cmap="RdBu_r", vmin=-v, vmax=v)
        else:  # a magnitude is one-signed, so a sequential map, not RdBu
            kw = dict(cmap="viridis_r", vmin=0.0, vmax=np.percentile(M, 99))
        sc = ax.pcolormesh(rc, zc, M.T, shading="gouraud", rasterized=True, **kw)
        _cbar_top(ax.get_figure(), sc, ax, label)
        ax.axhline(0.0, color="0.3", ls="--", lw=0.6, zorder=1)  # the sheet plane
        # Equal-AREA radial axis, matching the equal-area cells above: the
        # draw is uniform in VOLUME, so the number of points per unit rho grows
        # as rho and a linear axis both bunches them at the rim and gives the
        # rim cells the width of the axis cells.  Stretching x as rho^2 gives
        # equal areas equal widths, so every cell is drawn at the weight it
        # carries.  Checked: on a 2000-point draw, equal-area rho bins hold
        # 232-271 points, and rho^2/R^2 passes a KS test against uniform at
        # D = 0.017.
        ax.set_xscale(
            "function",
            functions=(
                lambda r: np.maximum(r, 0.0) ** 2,
                lambda a: np.sqrt(np.maximum(a, 0.0)),
            ),
        )
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel(rf"$\rho$  [{_UL['len']}]")
        ax.set_ylabel(rf"$z-z_0$  [{_UL['len']}]")
        _grid(ax)

    fig2, axs2 = plt.subplots(1, 3, figsize=(PAGE_W, 1.95), layout="constrained")
    if held is not None:
        rp = np.r_[res["rp"], held["rp"]]
        zp = np.r_[res["zp"], held["zp"]]
        dU_f, dg_f = np.r_[dU, held["dU"]], np.r_[dgvec, held["dg"]]
    else:
        dU_f, dg_f = dU, dgvec
    _field_cyl(axs2[0], dU_f / POT_SCALE, rf"$\Delta U$  [{_POT_LBL}]")
    _field_cyl(
        axs2[1],
        dg_f / ACC_SCALE,
        rf"$|\Delta \mathbf{{g}}|$  [{_UL['acc']}]",
        diverging=False,
    )
    rp, zp = res["rp"], res["zp"]

    # (c) the SPECTRUM of the TAG change per azimuthal order m, in the
    # coefficients WHITENED by their order's own block of Σ_ΔCS (GLOBAL's
    # `whitened_group_rms`, the convention of pt1 fig 4 and pt2 fig 5):
    #     RMS_m = √( ΔC_mᵀ Σ_mm⁻¹ ΔC_m / n_m ),   Σ_ΔCS = L Lᵀ (Section 4b),
    # the per-order signal-to-noise of the differenced coefficients.  Noise
    # alone gives 1 in every order, so the 1σ/2σ/3σ bands are flat.  Not the
    # raw ΔC against √diag Σ_ΔCS: the unit-RMS normalization is over the
    # αR* = 800 m disk while the data sit on its inner 1 %, where
    # J_m(kρ) ≈ (kρ/2)^m/m!, so the raw ΔC climb ~6 decades with m, and the
    # noise of single coefficients is dominated by near-degenerate low-k
    # combinations that carry almost no field.  The whitened statistic is
    # immune to both, and invariant to any rescaling inside an order — α, the
    # column normalization and the sheet plane (c → c e^{−kδ}) leave it as is.
    ax = axs2[2]
    bas = res["basis"]
    ms = np.arange(bas["m_max"])
    cov = res.get("cov")
    if cov is None:  # nothing to whiten with (do_covariance=False)
        ax.set_axis_off()
        ax.text(0.5, 0.5, "no covariance", transform=ax.transAxes,
                ha="center", va="center", fontsize=FIG.FS_NOTE, color="0.45")
    else:
        snr_m = whitened_group_rms(
            res["d_coeffs"], [np.where(bas["m"] == m)[0] for m in ms], T=cov["L_cs"]
        )
        sigma_bands(ax, ms, np.ones(len(ms)), labels=False)
        ax.plot(
            ms,
            snr_m,
            "-o",
            lw=0.9,
            ms=4.0,
            zorder=5,
            label=r"Signal  $\Delta C_m$",
            **FIG.marker(COLOR[2]),
        )
        # a proxy handle for the shading: the bands have no legend entry of their own
        ax.fill_between([], [], [], facecolor="0.86", edgecolor="none", label="Noise")
        FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE, columnspacing=1.0)
        ax.set_yscale("log")
        # the bands reach down to zero, which a log axis cannot show; the top
        # always holds the 3σ band, or its labels land outside the figure
        ax.set_ylim(0.4 * min(1.0, snr_m.min()), 2.5 * max(3.0, snr_m.max()))
        ax.set_xticks(ms[:: max(1, len(ms) // 6)])
        ax.set_xlabel(r"Azimuthal Order $m$  [-]")
        ax.set_ylabel(r"RMS Whitened $\Delta C$ per Order  [$\sigma$]")
        # y only: the shading spans x continuously, and vertical grid lines drawn
        # over it read as structure in the noise; major decades only, as
        # GLOBAL's fig 4
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        sigma_labels(ax, 1.0)
    _save(fig2, outdir, "fig2_gravity_change.pdf")

    # ── FIGURE 3 — recovered vs true mass change ───────────────────────
    # Three panels, one file and one row: the two maps and the error between
    # them, which are read against each other rather than one at a time.  The
    # coefficient spectrum moved to figure 2, beside the differenced fields it
    # is the projection of; the numeric summary became the terminal's LaTeX
    # tables; and the azimuthal profiles were dropped — the radial cut already
    # carries the bandlimit story, and the map itself shows the azimuthal
    # structure better than three slices through it.
    # The row is drawn TWICE, from the two maps the pipeline actually makes:
    # the plain linear flat-sheet inverse (`wahr_invert` alone — the first
    # iteration, terrain not yet accounted for) and the terrain-refined map at
    # the end of the damped-Richardson passes.  Both use the same colour
    # limits, so the pair reads as a before/after instead of two independently
    # scaled pictures, and the error panel of the first is the baseline the
    # second has to beat.
    sm_flat = np.asarray(res.get("sigma_map_flat", sm), float)
    two_stage = bool(res.get("refine_diag")) and not np.array_equal(sm_flat, sm)
    vmax = max(
        np.percentile(np.abs(sm), 99),
        np.percentile(np.abs(sm_flat), 99),
        np.percentile(np.abs(st), 99),
    )
    tc = np.linspace(0, 2 * np.pi, 200)

    _wrap = _polar_closed
    Xw, Yw = _wrap(Xp), _wrap(Yp)
    # One colourbar per panel.  With the titles gone the bar labels are what
    # identify the panels, so each says explicitly which field it shows — and
    # which stage of the inversion it came from; and all three use the same
    # GLOBAL fraction/pad on equal-aspect axes, so the bars come out the same
    # size across the row.

    def _decor3(ax):
        """Footprint circle, equal aspect and axis labels, on every Δσ map."""
        ax.plot(R * np.cos(tc), R * np.sin(tc), "k--", lw=0.6, alpha=0.65)
        ax.set_aspect("equal")
        ax.set_xlabel(rf"$x-x_0$  [{_UL['len']}]")
        ax.set_ylabel(rf"$y-y_0$  [{_UL['len']}]")

    # The third panel is drawn exactly like the first two: the ERROR map, on
    # the same colour convention as the two fields beside it.  A POINTWISE
    # relative error is not drawable here — Δσ_true is signed and passes
    # through zero over most of the disc, so 100(est−true)/true diverges on a
    # ring through the middle of the picture and any mask that hides it is a
    # free parameter deciding what the reader sees.  The error is therefore
    # normalised by the single scale the field has, max|Δσ_true|: every cell
    # is defined, none is greyed out, and the bar means the same thing
    # everywhere.  Its range is set by the WORSE of the two stages, so the
    # refinement shows up as colour draining out of the panel.
    pk = float(np.abs(st).max()) or 1.0
    err_ref = 100.0 * (sm - st) / pk
    err_flat = 100.0 * (sm_flat - st) / pk
    verr = max(
        float(np.percentile(np.abs(err_flat if two_stage else err_ref), 98)), 1.0
    )
    _epct = r"[\%]" if USE_TEX else "[%]"

    def _row3(mp, err, stage, fname):
        """One figure-3 row — estimate, truth, error — for ONE inversion stage."""
        fig, axs = plt.subplots(1, 3, figsize=FS_ROW, layout="constrained")
        for ax, (fld, lab) in zip(
            axs[:2],
            [
                (mp, rf"Estimated $\widehat{{\Delta\varrho}}$, {stage}  [{_UL['sd']}]"),
                (st, rf"True $\Delta\varrho$  [{_UL['sd']}]"),
            ],
        ):
            c = _map(ax, Xw, Yw, _wrap(fld), "RdBu_r", -vmax, vmax)
            _decor3(ax)
            _cbar_top(fig, c, ax, lab)
        ce = _map(axs[2], Xw, Yw, _wrap(err), "RdBu_r", -verr, verr)
        _cbar_top(
            fig, ce, axs[2],
            r"$(\widehat{\Delta\varrho}-\Delta\varrho)/\max|\Delta\varrho|$  " + _epct,
        )
        _decor3(axs[2])
        # (the old Summary text panel was a fourth cell of this figure; every
        #  number in it is now in the terminal's LaTeX tables)
        _save(fig, outdir, fname)
        return fig

    figs3 = []
    if two_stage:
        figs3.append(
            _row3(sm_flat, err_flat, "Flat Sheet", "fig3a_mass_change_flat.pdf")
        )
    figs3.append(
        _row3(
            sm,
            err_ref,
            "Terrain Refined" if two_stage else "Flat Sheet",
            "fig3_mass_change.pdf",
        )
    )

    # NO plt.show() here: it blocks, so anything created after this call would
    # be built and never displayed.  The caller shows every figure at the end.
    return [fig1, fig2, *figs3]


def plot_step1_check(res, outdir=None):
    """fig8: GLOBAL's step-1 check figure for the two epochs' CH fits."""
    if not outdir:
        return []
    st = res["step1"]
    fig = step1_check_plot(
        [st["pre-TAG"], st["post-TAG"]], ["pre-TAG", "post-TAG"],
        os.path.join(outdir, PREFIX + "fig8_step1_check.pdf"),
        colors=[FIG.BLUE, FIG.VERMILLION],
    )
    return [fig]


def plot_refinement(res, outdir=None):
    """What the terrain refinement buys, from the run's own `refine_diag`.

    ONE panel: RMSE of the Δσ map against the truth, pass by pass, in percent
    of max|Δσ_true| (the normalisation of fig3 and the tables).  Pass 0 IS the
    plain flat-sheet `wahr_invert` map — the dotted reference line — so the
    shaded area between it and the curve is the refinement's whole gain, and
    the comparison against the flat sheet lives inside the one curve instead
    of beside it.

    The truth-free residual ‖d−TΔσ‖/‖d‖ and the two error DISTRIBUTIONS stay
    in `refine_diag` and in the run report, but are not plotted: under w = 0.5
    the residual cycles (Section 4a) instead of tracking the map error, and the
    distributions are one line of numbers rather than a panel.  Returns []
    when the refinement was off or kept no pass (its truth-free stop).
    """
    d = res.get("refine_diag") or {}
    if len(d.get("pass", [])) < 2:
        return []
    p = np.asarray(d["pass"], float)
    rmse = np.asarray(d["rmse"], float)
    pct = r"\%" if USE_TEX else "%"

    fig, ax = plt.subplots(figsize=FS)
    # the gain, as an area: everything between the flat sheet and the curve
    ax.fill_between(p, rmse, rmse[0], color=FIG.tint(CH_VIOLET, 0.14), lw=0, zorder=1)
    ax.axhline(
        rmse[0], color="0.35", ls=":", lw=0.8, zorder=2, label="Flat Sheet (Pass 0)"
    )
    ax.plot(
        p,
        rmse,
        color=CH_VIOLET,
        lw=1.0,
        marker="o",
        ms=4.0,
        mfc="w",
        mec=CH_VIOLET,
        mew=0.8,
        zorder=4,
        label="Terrain Refined",
    )
    # the kept map: the one filled marker on the curve
    ax.plot(p[-1], rmse[-1], marker="o", ms=4.6, zorder=5, **FIG.marker(CH_VIOLET))
    FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE)
    ax.set_xlabel("Iteration [-]")
    ax.set_ylabel(rf"Map RMSE  [{pct} of $\max|\Delta\varrho|$]")
    ax.set_xlim(p[0], p[-1])
    ax.set_ylim(0.0, rmse[0] * 1.22)
    ax.set_xticks(p[:: max(1, int(len(p) // 9))])
    _grid(ax)
    _save(fig, outdir, "fig6_terrain_refinement.pdf")
    return [fig]


RUN_ROBUSTNESS = True  # Section 4c re-runs (~18 pipeline runs, a few minutes)

if __name__ == "__main__":

    setup = dict(
        path_pre="meshes/Bennu_preTag.obj",
        path_post="meshes/Bennu_afterTag.obj",
        density=RHO_BULK,  # [kg/m³]
        # grid_res: the raster BOTH epochs are rebuilt on.  0.30 m is the
        # DTMs' own resolution (median vertex spacing 0.250 m pre / 0.292 m
        # post; sqrt(area/N) = 0.47 / 0.54 m), so finer rasters only
        # interpolate.  Measured against a 0.10 m raster, basis held fixed:
        #  grid_res [m]  0.10  0.15  0.20  0.25  0.30  0.40  0.50  0.75  1.00
        #  ΔM_true dev  +0.00 +0.02 -0.07 -0.13 -0.26 -0.85 -0.94 +1.70 +5.50  [%]
        #  recovery err +4.68 +4.50 +4.66 +4.76 +4.82 +5.49 +5.17 +6.92 +2.77  [%]
        #  rebuild time   157    72    44    27    19    12     8     5     4   [s]
        # 0.10–0.30 m is one plateau: the truth moves < 0.3 % and the recovery
        # error < 0.35 points across a 3× refinement.  From 0.40 m the crater
        # is under-resolved; by 0.75–1.00 m the detected site and the sheet
        # plane move as well (the small error at 1.00 m is cancellation
        # between a wrong truth and a wrong estimate, not accuracy).  0.30 m
        # is the coarsest point on the plateau — 8× cheaper than 0.10 m.
        grid_res=0.30 / L_REF,
        site_center=None,  # auto-detect TAG crater from Δh
        R_star=R_STAR_SI / L_REF,
        H=16.0 / L_REF,
        # clearance: the lowest stations sit this far above the local
        # terrain.  The ΔM noise grows fast with it — the short modes that
        # carry the crater decay as e^{−kz} — and step 1 passes at every
        # value tried (robustness study, 2000 stations):
        #     clearance [m]    0.5    1.0    1.5    2.0
        #     ΔM detection     9.3σ   4.8σ   2.6σ   1.4σ
        # 1 m is kept as the operational choice: half a metre above boulders,
        # with the plumes of a hover, is the riskier survey.
        clearance=1.0 / L_REF,
        N_field=GRAV_N_STATIONS,  # the stations ARE the field points
    )

    # Basis: CH_ALPHA, CH_M_MAX, CH_KR_SET (GLOBAL's normalized set, plain LS).
    result = run_bennu_tag(**setup, verbose=True)

    # Draw coefficients with the assumed OD covariance; reuse the same Monte
    # Carlo for the tables and figures.  No field samples are redrawn.
    result["cov"]["mc"] = covariance_mc(result, result["cov"])

    # Section 4c: what the noise covariance leaves out, and the survey.
    plane = plane_sensitivity(result)
    sysb = systematic_budget(result)
    req = station_requirement(result)
    terms, _ = unmodelled_terms(result)
    rob = None
    if RUN_ROBUSTNESS:
        print("\n[5] Robustness: the pipeline re-run, one change at a time …")
        rob = robustness_study(setup, result)
    systematics_report(plane, sysb, req, terms, rob)

    latex_tables(result, result.get("cov"))
    latex_tag_table(result, result["cov"])
    latex_review_tables(plane, sysb, req, rob)

    figs = plot_results(result, outdir=FIG_DIR)
    figs += plot_refinement(result, outdir=FIG_DIR)
    figs += plot_step1_check(result, outdir=FIG_DIR)
    figs += plot_covariance_mc(
        result, result["cov"], outdir=FIG_DIR, mc=result["cov"]["mc"]
    )[0]
    figs += plot_requirement(req, outdir=FIG_DIR)

    plt.show()  # once, with every panel built, so all of them appear

    print("\nDone.")
