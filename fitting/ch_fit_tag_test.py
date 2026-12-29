"""
TAG-like local shape perturbation of Eros and what it does to the CH coefficients.

Perturbs only the surface vertices in the footprint of the cylinder and below a
shallow plane of its frame (rho <= r_tag and z_local <= z_top), along the cylinder
axis (an excavation) or the vertex normals, then fits the raw CH model
(common/ch_raw.py) to the polyhedral field of the base and of the perturbed shape
on the same sample points, and draws three figures (figures/ch_fit_tag_test/):

1. displacement magnitude on the surface, with the cylinder rim;
2. the cylinder and its sample points;
3. RMS coefficient spectra by order m: base, perturbed, and their difference.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import cm, colors
import os as _os, sys as _sys  # shared modules live in <repo>/common
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "common"))
if __name__ == "__main__" and _os.path.isdir(_os.path.join(_ROOT, "common")):
    _os.chdir(_ROOT)  # data paths are relative to the repo root (not in a copy run elsewhere)
import figstyle as FIG  # shared figure style (MCMC journal look)

import mesh_utility
import ch_raw as CH  # shared CH model
import ch_plots as CP  # shared CH figures (house look of the density scripts)

FIG_DIR = "figures/ch_fit_tag_test"  # this script's figures
CP.OUTDIR = FIG_DIR


# ======================================================================================
# 0) Spec
# ======================================================================================


# The cylinder: center (3,), radius, height, rotation (3, 3; local = (p - center) @ rotation.T)
# and alpha (R_alpha = alpha * radius)
CylinderSpec = CH.Cylinder


# ======================================================================================
# 1) Geometry helpers
# ======================================================================================


def _vertex_normals_from_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit vertex normals: sum of the area-weighted normals of the faces at each vertex."""
    v = np.asarray(vertices)
    f = np.asarray(faces, dtype=int)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # area-weighted face normals

    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)

    nrm = np.linalg.norm(vn, axis=1)
    return vn / (nrm[:, None] + 1e-30)


# ======================================================================================
# 2) TAG-like local perturbation (ONLY below cylinder)
# ======================================================================================


def tag_region_mask_vertices(
    vertices: np.ndarray,
    spec: CylinderSpec,
    r_tag: float,
    z_top_local: float,
) -> np.ndarray:
    """
    Define vertices impacted by TAG:

    Transform vertices into cylinder local frame:
      p_local = (p - center) @ rotation.T

    Then select:
      rho <= r_tag  AND  z_local <= z_top_local

    For your typical cylinder sampling where local z goes 0..height:
      - the "base plane" is z_local = 0
      - "below it" means z_local <= z_top_local, where z_top_local is small-ish (e.g. 0.05)
    """
    v = np.asarray(vertices)
    pl = (v - spec.center) @ spec.rotation.T
    rho = np.sqrt(pl[:, 0] ** 2 + pl[:, 1] ** 2)
    z = pl[:, 2]
    return (rho <= r_tag) & (z <= z_top_local)


def perturb_mesh_locally_TAG(
    vertices: np.ndarray,
    faces: np.ndarray,
    spec: CylinderSpec,
    r_tag: Optional[float] = None,
    z_top_local: float = 0.05,
    sigma: float = 1e-4,
    seed: int = 11,
    clip: float = 3.0,
    mode: str = "down_axis",
    smooth_radial: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      v_pert, mask (boolean per-vertex)

    mode:
      - "down_axis": displace along -cylinder axis (local -z), i.e. a "crater/excavation" direction
      - "normal": displace along vertex normals (less TAG-like but ok)
      - "up_axis": along +cylinder axis

    smooth_radial:
      apply a taper w(rho) = 0.5*(1+cos(pi*rho/r_tag)) so displacement goes to 0 at the edge.
      This prevents a sharp step at rho=r_tag.
    """
    v = np.asarray(vertices)
    f = np.asarray(faces, dtype=int)
    rng = np.random.default_rng(seed)

    if r_tag is None:
        r_tag = spec.radius  # default: exactly your cylinder footprint

    mask = tag_region_mask_vertices(v, spec, r_tag=r_tag, z_top_local=z_top_local)
    if not np.any(mask):
        # Nothing selected -> return original
        return v.copy(), mask

    # radial taper in local frame
    pl = (v - spec.center) @ spec.rotation.T
    rho = np.sqrt(pl[:, 0] ** 2 + pl[:, 1] ** 2)

    w = np.ones(v.shape[0])
    if smooth_radial:
        # cosine taper inside r_tag, zero outside
        rr = np.clip(rho / (r_tag + 1e-30), 0.0, 1.0)
        w = 0.5 * (1.0 + np.cos(np.pi * rr))
        w[rho > r_tag] = 0.0

    # random scalar displacement for selected vertices
    d = rng.normal(0.0, sigma, size=v.shape[0])
    d = np.clip(d, -clip * sigma, clip * sigma)
    d = d * w
    d[~mask] = 0.0

    # direction field
    if mode == "normal":
        n = _vertex_normals_from_faces(v, f)
        v_pert = v + n * d[:, None]
        return v_pert, mask

    # cylinder local axis in GLOBAL coordinates is rotation.T @ [0,0,1]
    axis_global = spec.rotation.T @ np.array([0.0, 0.0, 1.0])
    axis_global = axis_global / (np.linalg.norm(axis_global) + 1e-30)

    if mode == "down_axis":
        v_pert = v - axis_global[None, :] * d[:, None]
        return v_pert, mask

    if mode == "up_axis":
        v_pert = v + axis_global[None, :] * d[:, None]
        return v_pert, mask

    raise ValueError(f"Unknown mode={mode}")


# ======================================================================================
# 3) Cylinder sampling + fit (common/ch_raw.py)
# ======================================================================================


@dataclass
class FitResult:
    """CH fit: coefficients (ch_raw layout), the sample points, and the fit settings."""

    params: np.ndarray
    points: np.ndarray
    meta: Dict


def fit_cylinder_coeffs_from_polyhedron(
    vertices: np.ndarray,
    faces: np.ndarray,
    density: float,
    spec: CylinderSpec,
    num_points: int,
    n_n: int,
    n_m: int,
    seed_points: int = 1,
    parallel: bool = False,
    enforce_B0n: bool = True,
) -> FitResult:
    """
    Joint acceleration + potential CH fit to the polyhedral field of one shape.

    Args:
        vertices, faces: shape model.
        density: constant density.
        spec: the cylinder.
        num_points: sample points in the cylinder.
        n_n, n_m: truncation.
        seed_points: seed of the sample points (np.random.default_rng), so two
            shapes are fitted on the same points.
        parallel: polyhedral evaluation in parallel.
        enforce_B0n: zero the unobservable B_0n after the solve.
    """
    pts = CH.sample_points(spec, num_points, seed=seed_points, legacy_rng=False)
    pot, acc = CH.eval_polyhedron(vertices, faces, density, pts, parallel=parallel)
    cyl_acc = CH.cart_to_cyl_acc(spec, pts, acc)  # body-frame Cartesian -> (a_rho, a_phi, a_z)
    params = CH.fit_acc_pot(spec, pts, cyl_acc, pot, n_n, n_m, enforce_b0n=enforce_B0n)

    return FitResult(
        params=params,
        points=pts,
        meta=dict(
            n_n=n_n,
            n_m=n_m,
            num_points=num_points,
            seed_points=seed_points,
            density=density,
        ),
    )


# ======================================================================================
# 4) 3 Plots
# ======================================================================================


def plot1_displacement_map_TAG(
    vertices_base, vertices_pert, faces, mask, spec, outpath=None
):
    """
    The TAG-like surface displacement, close up: the stone surface within 3 R of the
    cylinder axis, the displaced faces coloured by |dv| (per-face mean) over it, and
    the cylinder's base rim (the TAG footprint) in WINE.
    """
    v0 = np.asarray(vertices_base)
    v1 = np.asarray(vertices_pert)
    f = np.asarray(faces, dtype=int)

    mag_f = np.linalg.norm(v1 - v0, axis=1)[f].mean(axis=1)

    # the surface patch around the TAG site, in the cylinder frame
    loc = (v0[f].mean(axis=1) - spec.center) @ spec.rotation.T
    near = (np.hypot(loc[:, 0], loc[:, 1]) < 3.0 * spec.radius) & (loc[:, 2] > -2.0 * spec.radius)
    F_near = f[near]

    # robust colour scale, in a power of ten that goes into the label
    vmax = np.percentile(mag_f[mag_f > 0], 99.5) if np.any(mag_f > 0) else 1.0
    k = int(np.floor(np.log10(vmax)))
    norm = colors.Normalize(vmin=0.0, vmax=vmax / 10.0**k)
    cmap = plt.get_cmap(FIG.CMAP_SEQ)

    fig = plt.figure(figsize=(3.4, 2.6))
    ax = FIG.new_3d(fig, [0.0, 0.0, 0.8, 1.0])
    ax.add_collection3d(FIG.stone_mesh(v0, F_near))
    moved = near & (mag_f > 0)
    tri = v0[f[moved]]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    T = v0[f]  # winding of the whole mesh, as stone_mesh decides it
    Nall = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    if np.einsum("ij,ij->", T[:, 0] - T[:, 0].mean(0), Nall) < 0.0:
        nrm = -nrm
    front = nrm @ FIG.view_dir(*FIG.VIEW) > 0  # only faces turned toward the camera
    coll = Poly3DCollection(tri[front], facecolors=cmap(norm(mag_f[moved][front] / 10.0**k)),
                            edgecolors="none", linewidths=0, antialiased=False, zorder=2)
    coll.set_rasterized(True)
    ax.add_collection3d(coll)

    # cylinder rim at z_local = 0 (TAG plane)
    th = np.linspace(0, 2 * np.pi, 200)
    rim = np.column_stack([spec.radius * np.cos(th), spec.radius * np.sin(th), np.zeros_like(th)])
    rim = rim @ spec.rotation.T + spec.center
    ax.plot(rim[:, 0], rim[:, 1], rim[:, 2], color=CP.CYL_COLOR, lw=0.9, zorder=3)

    P = v0[np.unique(F_near)]
    ax.auto_scale_xyz(P[:, 0], P[:, 1], P[:, 2])
    ax.set_aspect("equal")
    FIG.style_3d(ax, labels=CP.XYZ_LABELS)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.85, 0.2, 0.03, 0.6])
    CP._colorbar(fig, sm, cax, rf"$\|\Delta \mathbf{{v}}\|$  [$10^{{{k}}}$ LU]")

    def attach(bb):
        W, H = fig.get_size_inches()
        h = 0.62 * bb.height
        cax.set_position([(bb.x1 + 0.05) / W, (bb.y0 + 0.5 * (bb.height - h)) / H, 0.07 / W, h / H])

    crop = FIG.fit_3d(fig, ax, CP.SUB_W, attach, decorations=[cax])
    if outpath:
        FIG.save(fig, outpath, bbox_inches=crop)
    return fig, ax


def plot2_cylinder_and_points(vertices, faces, spec, points, outpath=None):
    """The stone shape, the CH cylinder (WINE, with its axis) and the gravity sample points."""
    fig = plt.figure(figsize=(4.0, 3.2))
    ax = FIG.new_3d(fig, [0.0, 0.0, 1.0, 0.85])
    ax.add_collection3d(FIG.stone_mesh(vertices, np.asarray(faces, dtype=int)))
    CP.draw_cylinder(ax, spec, label="CH Cylinder")

    # axis
    p0 = spec.center
    p1 = spec.center + spec.rotation.T @ np.array([0.0, 0.0, spec.height])
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=CP.CYL_COLOR, lw=0.6,
            ls=(0, (3, 1.5)), zorder=3)

    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1.2, color=FIG.BLUE, lw=0,
               depthshade=False, zorder=4, rasterized=True, label="Gravity Sample Points")

    ax.set_aspect("equal")
    FIG.style_3d(ax, labels=CP.XYZ_LABELS)
    leg = fig.legend(loc="lower center", ncol=2, fontsize=FIG.FS_NOTE, frameon=False,
                     borderaxespad=0, markerscale=3.0)

    def attach(bb):
        W, H = fig.get_size_inches()
        leg.set_bbox_to_anchor(((bb.x0 + 0.5 * bb.width) / W, (bb.y1 + 0.02) / H), transform=fig.transFigure)

    crop = FIG.fit_3d(fig, ax, 0.6 * CP.TEXTWIDTH, attach, decorations=[leg])
    if outpath:
        FIG.save(fig, outpath, bbox_inches=crop)
    return fig, ax


def plot3_power_spectrum(base_params, pert_params, n_n, n_m, outpath=None):
    """
    Power spectrum: RMS per order m of the base, perturbed and difference coefficients.
    """

    A0, B0 = CH.unpack(base_params, n_n, n_m)  # (n_m, n_n) matrices
    A1, B1 = CH.unpack(pert_params, n_n, n_m)
    Ad, Bd = CH.unpack(pert_params - base_params, n_n, n_m)

    fig, ax = plt.subplots(figsize=CP.WIDE, layout="constrained")
    CP.spectrum_lines(ax, np.arange(n_m), [
        (CP.rms_by_order(A0, B0), "Baseline Shape"),
        (CP.rms_by_order(A1, B1), "TAG-Perturbed Shape"),
        (CP.rms_by_order(Ad, Bd), "Difference"),
    ])
    CP.order_axis(ax, n_m)
    ax.set_ylabel(r"$\sqrt{\sum_n (\mathscr{A}_{mn}^2 + \mathscr{B}_{mn}^2)}$  [-]")
    FIG.legend_above(ax, ncol=3, fontsize=FIG.FS_NOTE)

    if outpath:
        CP.finish(fig, _os.path.basename(outpath))
    return fig


# ======================================================================================
# 5) Main (minimal)
# ======================================================================================

if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    # --- load mesh ---
    vertices, faces = mesh_utility.read_pk_file("meshes/eros.pk")
    vertices, faces = np.asarray(vertices), np.asarray(faces)

    DENSITY = 1.0

    # --- cylinder spec (your choice) ---
    CYLINDER_CENTER = np.array([0.0, 0.0, 0.28])
    CYLINDER_HEIGHT = 0.5
    CYLINDER_RADIUS = 0.1
    CYLINDER_ROTATION = np.eye(3)
    ALPHA = 100.0

    spec = CylinderSpec(
        center=CYLINDER_CENTER,
        radius=CYLINDER_RADIUS,
        height=CYLINDER_HEIGHT,
        rotation=CYLINDER_ROTATION,
        alpha=ALPHA,
    )

    # --- TAG-like local perturbation parameters ---
    # perturb ONLY within footprint r_tag and shallow depth z_top_local in local cylinder frame.
    r_tag = CYLINDER_RADIUS  # same as cylinder footprint (you can set smaller)
    z_top_local = 0.05  # only vertices with z_local <= 0.05 get perturbed
    sigma_shape = 1e-4  # LU (pick physical scale)
    seed_shape = 11

    v_pert, mask = perturb_mesh_locally_TAG(
        vertices=vertices,
        faces=faces,
        spec=spec,
        r_tag=r_tag,
        z_top_local=z_top_local,
        sigma=sigma_shape,
        seed=seed_shape,
        clip=3.0,
        mode="down_axis",  # TAG excavation direction
        smooth_radial=True,
    )

    # --- Fit base and pert on the SAME sampled points seed ---
    n_n, n_m = 25, 25
    NUM_POINTS = 1000
    seed_points = 1

    base_fit = fit_cylinder_coeffs_from_polyhedron(
        vertices,
        faces,
        DENSITY,
        spec,
        num_points=NUM_POINTS,
        n_n=n_n,
        n_m=n_m,
        seed_points=seed_points,
        parallel=False,
        enforce_B0n=True,
    )
    pert_fit = fit_cylinder_coeffs_from_polyhedron(
        v_pert,
        faces,
        DENSITY,
        spec,
        num_points=NUM_POINTS,
        n_n=n_n,
        n_m=n_m,
        seed_points=seed_points,
        parallel=False,
        enforce_B0n=True,
    )

    # --- 3 plots ONLY ---
    plot1_displacement_map_TAG(
        vertices_base=vertices,
        vertices_pert=v_pert,
        faces=faces,
        mask=mask,
        spec=spec,
        outpath=f"{FIG_DIR}/plot1_TAG_displacements.pdf",
    )

    plot2_cylinder_and_points(
        vertices=vertices,
        faces=faces,
        spec=spec,
        points=base_fit.points,
        outpath=f"{FIG_DIR}/plot2_cylinder_points.pdf",
    )

    plot3_power_spectrum(
        base_params=base_fit.params,
        pert_params=pert_fit.params,
        n_n=n_n,
        n_m=n_m,
        outpath=f"{FIG_DIR}/plot3_power_spectrum.pdf",
    )

    plt.show()
