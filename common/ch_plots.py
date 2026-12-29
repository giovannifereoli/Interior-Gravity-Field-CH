"""
Figures shared by the CH fitting scripts in ``fitting/``.

Coefficient spectra, error histograms, error maps on the cylinder and
trajectory comparisons, drawn once here in the house look of the density
scripts (``density/``, ``figstyle.py``): printed size, frameless keys above the
axes, white-edged markers, light-tint histograms with a darker outline and the
fit in a darker shade of the same colour, faint horizontal grid only, stone
Lambert-shaded asteroid with the CH cylinder in WINE.  Coefficients use the
layout of ``ch_raw.py``: (n_m, n_n) matrices A_mn, B_mn, row m, column n - 1.

Every function draws one figure and saves it in the folder OUTDIR, which each
script sets to its own ``figures/<script>/`` (``CP.OUTDIR = ...``).  Functions
that take ``fname`` write that file name there (None: draw only); the error
histograms and maps are named after their title (histo_plot_<title>.pdf,
cylerror_plot_<title>.pdf: the CMDA chapter's make_figures.py picks them up by
these prefixes).  Sizes are printed sizes: TEXTWIDTH is the \\textwidth of the
sn-jnl class the CMDA chapter uses, SUB_W one of two side-by-side subfigures;
2-D figures are cropped to exactly their printed width (``finish``).
"""

from __future__ import annotations

import math
import os
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.stats import norm

import figstyle as FIG

TEXTWIDTH = FIG.SNJNL_TW  # sn-jnl \textwidth [in]
SUB_W = 0.49 * TEXTWIDTH  # one of two side-by-side subfigures [in]
PANEL = (SUB_W, 2.0)  # half-width panel (histograms)
WIDE = (0.75 * TEXTWIDTH, 2.3)  # spectra, coefficient clouds
FULL = (TEXTWIDTH, 2.3)  # full-width panel
XYZ_LABELS = ("$x$ [LU]", "$y$ [LU]", "$z$ [LU]")
PCT = r"[$\%$]"
CYL_COLOR = FIG.WINE  # the CH cylinder, as in the density figures
OUTDIR = "figures"  # output folder; each script points it at figures/<script>/


def _out(name: str) -> str:
    """Path of figure file `name` in OUTDIR (created if missing)."""
    os.makedirs(OUTDIR, exist_ok=True)
    return os.path.join(OUTDIR, name)


def _slug(title) -> str:
    """File-name form of a figure title: 'Acceleration Error' -> 'acceleration_error'."""
    return re.sub(r"[^a-z0-9]+", "_", str(title).lower()).strip("_") or "figure"


def finish(fig, fname, width=None):
    """
    Save a 2-D figure to OUTDIR/fname, its tight crop rescaled to exactly `width`
    inches (default: the canvas width), the width it is printed at.  None: no file.
    """
    if fname:
        FIG.fit_width(fig, width)
        FIG.save(fig, _out(fname), bbox_inches="tight")
    return fig


def ygrid(ax):
    """The density figures' grid: faint horizontal lines only, under the data."""
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)


def order_axis(ax, n, label="Order $m$  [-]", start=0):
    """Integer x axis over n groups (start, ..., start + n - 1), half a step of margin."""
    ax.set_xlim(start - 0.6, start + n - 0.4)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.set_xlabel(label)


def sci(v, sig=2):
    """TeX mantissa-exponent form of v: 2.51e-2 -> '2.51\\times 10^{-2}'."""
    if v == 0 or not np.isfinite(v):
        return f"{v:g}"
    e = int(math.floor(math.log10(abs(v))))
    if -2 <= e <= 2:
        return f"{v:.{max(sig - e, 0)}f}" if e < sig else f"{v:.0f}"
    return rf"{v / 10.0**e:.{sig}f}\times 10^{{{e}}}"


def lognormal_text(med, fac, unit=""):
    """'mu = 1.05 x 10^-4, sigma = x3.07' for a log-normal's median and factor (density look)."""
    return rf"$\mu={sci(med)}{unit}$, $\sigma=\times{fac:.2f}$"


def rms_by_order(A, B):
    """(n_m,) sqrt(sum_n A_mn^2 + B_mn^2) per order m."""
    return np.sqrt(np.sum(np.asarray(A) ** 2 + np.asarray(B) ** 2, axis=1))


def spectrum_lines(ax, x, series, ms=3.6):
    """
    Spectra in the density look: '-o', '-s', '-D' lines with white-edged markers,
    BLUE, VERMILLION, GREEN, ...; series = [(y, label), ...].  Log y axis.
    """
    marks = ("o", "s", "D", "^", "v", "P")
    for k, (y, lab) in enumerate(series):
        y = np.asarray(y, float)
        ok = y > 0  # an all-zero group (B_0n) has no log
        ax.plot(np.asarray(x)[ok], y[ok], "-" + marks[k % len(marks)], lw=0.9,
                ms=ms if marks[k % len(marks)] != "D" else ms - 0.6, zorder=5 + k,
                label=lab, **FIG.marker(FIG.CYCLE[k % len(FIG.CYCLE)]))
    ax.set_yscale("log")
    ygrid(ax)


def _cylinder_surface(cyl, n_theta=50, n_z=50):
    """Body-frame mesh grid (x, y, z), each (n_z, n_theta), of the cylinder's side surface."""
    theta, z = np.meshgrid(np.linspace(0, 2 * np.pi, n_theta), np.linspace(0, cyl.height, n_z))
    local = np.column_stack([
        (cyl.radius * np.cos(theta)).ravel(),
        (cyl.radius * np.sin(theta)).ravel(),
        z.ravel(),
    ])
    body = local @ cyl.rotation.T + cyl.center  # local -> body frame
    return (body[:, i].reshape(theta.shape) for i in range(3))


def draw_cylinder(ax, cyl, color=CYL_COLOR, alpha=0.16, lw=0.8, surface=True, label=None, zorder=2):
    """
    The CH cylinder as the density figures draw it: a translucent lateral surface
    in `color` and its two end rings (rings only with surface=False).
    """
    xc, yc, zc = _cylinder_surface(cyl, n_theta=72, n_z=2)
    if surface:
        ax.plot_surface(xc, yc, zc, color=color, alpha=alpha, edgecolor="none", shade=False,
                        antialiased=False, zorder=zorder)
    for k in (0, 1):
        ax.plot(xc[k], yc[k], zc[k], color=color, lw=lw, alpha=0.9, zorder=zorder + 0.5,
                label=label if k == 0 else None)


def fit_3d_axes(fig, axes, width, attach=None, decorations=(), n_iter=6, pad=0.02):
    """
    FIG.fit_3d for several 3-D axes: crop (figure inches) of what is drawn in all of
    them plus `decorations`, the canvas rescaled until it is `width` wide.
    `attach(boxes)` gets each axes' drawn box and places decorations before measuring.
    """
    from matplotlib.transforms import Bbox

    inv = fig.dpi_scale_trans.inverted()

    def measure():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        boxes = []
        for ax in axes:
            parts = []
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                parts += [axis.get_tightbbox(r), axis.pane.get_window_extent(r),
                          axis.label.get_window_extent(r)]
            boxes.append(Bbox.union([p for p in parts if p is not None]).transformed(inv))
        if attach is not None:
            attach(boxes)
            fig.canvas.draw()
        ext = [d.get_tightbbox(r).transformed(inv) for d in decorations]
        return Bbox.union(boxes + ext)

    for _ in range(n_iter):
        scale = width / (measure().width + 2 * pad)
        if abs(scale - 1.0) < 0.002:
            break
        fig.set_size_inches(fig.get_size_inches() * scale)
    return measure().padded(pad)


def _colorbar(fig, mappable, cax, label, orientation="vertical"):
    """Thin colour bar, small ticks, hairline outline (density maps)."""
    cbar = fig.colorbar(mappable, cax=cax, orientation=orientation)
    cbar.ax.tick_params(labelsize=FIG.FS_SMALL, length=2, width=0.5)
    cbar.outline.set_linewidth(0.5)
    cbar.set_label(label, fontsize=FIG.FS_TEXT, labelpad=2)
    return cbar


# ═══════════════════════════════════════════════════════════════════════════
# Coefficients
# ═══════════════════════════════════════════════════════════════════════════


def _coefficient_cloud(ax, values_A, values_B, n_m, labels, ms=2.6):
    """
    Every coefficient of each order as a white-edged marker, A_mn left of the order
    and B_mn right of it (so the two families never hide each other).
    """
    m = np.arange(n_m)
    for vals, lab, col, mk, dx in ((values_A, labels[0], FIG.BLUE, "o", -0.17),
                                    (values_B, labels[1], FIG.VERMILLION, "s", 0.17)):
        vals = np.asarray(vals, float)
        x = np.repeat(m + dx, vals.shape[1])
        y = vals.ravel()
        ok = y > 0
        ax.plot(x[ok], y[ok], mk, ms=ms, ls="none", zorder=4, label=lab, alpha=0.85,
                **FIG.marker(col, mew=0.3))
    ax.set_yscale("log")
    order_axis(ax, n_m)
    ygrid(ax)
    FIG.legend_above(ax, ncol=2, fontsize=FIG.FS_NOTE, handlelength=1.0)


def plot_sigma_by_order(cov, n_n, n_m, colors=None, fname="covariances_plot.pdf"):
    """
    1-sigma of every coefficient (sqrt of the covariance diagonal) against its order m.

    Args:
        cov: (2 n_n n_m, 2 n_n n_m) coefficient covariance.
        n_n, n_m: truncation.
        colors: unused (the house colours: A BLUE, B VERMILLION); kept for old calls.
        fname: output file name, or None.
    """
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    fig, ax = plt.subplots(figsize=WIDE, layout="constrained")
    _coefficient_cloud(ax, sd[0::2].reshape(n_m, n_n), sd[1::2].reshape(n_m, n_n), n_m,
                       (r"$\sigma(\mathscr{A}_{mn})$", r"$\sigma(\mathscr{B}_{mn})$"))
    ax.set_ylabel(r"Coefficient 1$\sigma$  [-]")
    return finish(fig, fname)


def plot_coefficients_semilogy(A, B, n_n, n_m, colors=None, fname="coefficients_plot.pdf"):
    """
    |A_mn| and |B_mn| against the order m, log scale (all degrees n of each order).

    Args:
        A, B: (n_m, n_n) coefficient matrices.
        n_n, n_m: truncation (n_n is unused; kept for call symmetry).
        colors: unused (the house colours: A BLUE, B VERMILLION); kept for old calls.
        fname: output file name, or None.
    """
    fig, ax = plt.subplots(figsize=WIDE, layout="constrained")
    _coefficient_cloud(ax, np.abs(A), np.abs(B), n_m,
                       (r"$|\mathscr{A}_{mn}|$", r"$|\mathscr{B}_{mn}|$"))
    ax.set_ylabel("Coefficient Magnitude  [-]")
    return finish(fig, fname)


def plot_spectrum_by_order(A, B, n_n, n_m, power=False, color=None):
    """
    Per-order spectrum of the coefficients, summed over the degrees n >= m.

    Args:
        A, B: (n_m, n_n) coefficient matrices.
        n_n, n_m: truncation.
        power: False plots the RMS sqrt(sum_n A^2 + B^2) to
            rms_spectrum_by_order.pdf; True the power sum_n A^2 + B^2 to
            power_spectrum_by_order.pdf.
        color: unused (BLUE, as every first series); kept for old calls.
    """
    p = np.array([np.sum(A[m, m:n_n] ** 2 + B[m, m:n_n] ** 2) for m in range(n_m)])
    if power:
        y, lab, ylab, name = p, r"$\sum_n (\mathscr{A}_{mn}^2 + \mathscr{B}_{mn}^2)$", "Power per Order  [-]", "power"
    else:
        y, lab, ylab, name = np.sqrt(p), r"$\sqrt{\sum_n (\mathscr{A}_{mn}^2 + \mathscr{B}_{mn}^2)}$", "RMS Amplitude per Order  [-]", "rms"
    fig, ax = plt.subplots(figsize=WIDE, layout="constrained")
    spectrum_lines(ax, np.arange(n_m), [(y, lab)])
    order_axis(ax, n_m)
    ax.set_ylabel(ylab)
    FIG.legend_above(ax, fontsize=FIG.FS_NOTE)
    return finish(fig, f"{name}_spectrum_by_order.pdf")


def plot_coefficient_matrices(A, B, height=2.4, fname="coefficient_matrices.pdf"):
    """
    |A_mn| and |B_mn| as two images on one logarithmic colour scale, order m down
    the rows and degree n across; coefficients that are exactly zero (B_0n) grey.

    Args:
        A, B: (n_m, n_n) coefficient matrices.
        height: figure height [in] (printed).
        fname: output file name, or None.
    """
    n_m, n_n = np.shape(A)
    mags = [np.abs(np.asarray(M, float)) for M in (A, B)]
    pos = np.concatenate([M[M > 0] for M in mags])
    nrm = LogNorm(vmin=max(pos.min(), pos.max() * 1e-14), vmax=pos.max())
    cmap = mpl.colormaps[FIG.CMAP_SEQ].copy()
    cmap.set_bad("0.9")
    cmap.set_under(cmap(0.0))
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, height), layout="constrained", sharey=True)
    ext = (0.5, n_n + 0.5, n_m - 0.5, -0.5)  # columns n = 1..n_n, rows m = 0..n_m-1
    for M, lab, ax in zip(mags, (r"$|\mathscr{A}_{mn}|$", r"$|\mathscr{B}_{mn}|$"), axs):
        im = ax.imshow(np.ma.masked_equal(M, 0.0), norm=nrm, cmap=cmap, extent=ext,
                       aspect="auto", interpolation="nearest")
        ax.set_title(lab, fontsize=FIG.FS_LABEL, pad=3)
        ax.set_xlabel("Degree $n$  [-]")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        for s in ("top", "right"):
            ax.spines[s].set_visible(True)
        ax.tick_params(top=False, right=False)
    axs[0].set_ylabel("Order $m$  [-]")
    cbar = fig.colorbar(im, ax=axs, shrink=0.92, aspect=22, pad=0.02, extend="min")
    cbar.ax.tick_params(labelsize=FIG.FS_SMALL, length=2, width=0.5)
    cbar.outline.set_linewidth(0.5)
    cbar.set_label("Coefficient Magnitude  [-]", fontsize=FIG.FS_TEXT)
    return finish(fig, fname)


# ═══════════════════════════════════════════════════════════════════════════
# Fit errors
# ═══════════════════════════════════════════════════════════════════════════


def error_histogram(err, quantity="Error", fit="lognormal", fname=None, color=FIG.BLUE,
                    n_bins=28, size=PANEL, unit=PCT, prefix="Relative "):
    """
    The density scripts' error histogram (density/global_pt1.case_hist): counts in a
    light fill of `color` outlined in `color`, the fitted distribution over it in a
    darker shade of the same colour, and one key above the axes naming both and
    quoting the fit.

    fit="lognormal": log-spaced bins on a log axis, the log-normal (a Gaussian in
    ln x) drawn in counts; the key quotes its median mu and multiplicative sigma.
    fit="gaussian": linear bins, the maximum-likelihood normal; key quotes mu, sigma.

    Returns (centre, width): (median, factor) or (mu, sigma).
    """
    v = np.asarray(err, float)
    v = v[np.isfinite(v)]
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    if fit == "lognormal":
        v = v[v > 0]
        bins = np.logspace(np.log10(v.min() * 0.8), np.log10(v.max() * 1.25), n_bins + 1)
        lv = np.log(v)
        mu, sd = float(lv.mean()), float(lv.std(ddof=1))
        x = np.logspace(np.log10(bins[0]), np.log10(bins[-1]), 400)
        dlog = math.log(bins[1] / bins[0])  # uniform in ln x
        y = len(v) * dlog / (sd * math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * ((np.log(x) - mu) / sd) ** 2)
        centre, width = math.exp(mu), math.exp(sd)
        text = lognormal_text(centre, width, r"\,\%" if unit == PCT else "")
        title = "Histogram and Log-Normal Fit"
        ax.set_xscale("log")
    else:
        bins = np.linspace(v.min(), v.max(), n_bins + 1)
        centre, width = norm.fit(v)  # maximum-likelihood mean and standard deviation
        x = np.linspace(bins[0], bins[-1], 400)
        y = len(v) * (bins[1] - bins[0]) * norm.pdf(x, centre, width)
        u = r"\,\%" if unit == PCT else ""
        text = rf"$\mu={sci(centre)}{u}$, $\sigma={sci(width)}{u}$"
        title = "Histogram and Gaussian Fit"
        ax.xaxis.set_major_locator(MaxNLocator(5))
    h = FIG.hist_step(ax, v, bins, color)
    (ln,) = ax.plot(x, y, color=FIG.shade(color, 0.35), lw=1.0, zorder=7)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0.0, None)
    ax.set_xlabel(f"{prefix}{quantity}  {unit}")
    ax.set_ylabel(f"Sample Points  (of {len(v)})  [-]")
    ygrid(ax)
    FIG.legend_above(ax, [(h, ln)], [text], fontsize=FIG.FS_NOTE, handlelength=2.4,
                     title=title, title_fontsize=FIG.FS_NOTE)
    finish(fig, fname)
    return centre, width


def plot_histogram_with_lognormal(err, title="Percentage Error", fname=None):
    """
    Histogram of the relative fit error with its log-normal fit (one of two subfigures).

    Args:
        err: (N,) relative errors [%].
        title: the error's name ('Acceleration Error'): x label and file name.
        fname: output file name (default histo_plot_<title>.pdf).
    """
    med, fac = error_histogram(err, title, "lognormal", fname or f"histo_plot_{_slug(title)}.pdf")
    print(f"{title}: log-normal median = {med:.6g} %, factor = x{fac:.4f}")
    return med, fac


def plot_histogram_with_gaussian(err, title=None, colors=None, height=None, fname=None):
    """
    Histogram of the relative fit error with its Gaussian fit (one of two subfigures).

    Args:
        err: (N,) relative errors [%].
        title: the error's name (x label and file name), or None.
        colors, height: unused (house colours, printed panel size); kept for old calls.
        fname: output file name (default histo_gauss_<title>.pdf).

    Saves histo_gauss_<title>.pdf.
    """
    title = title or "Error"
    mu, sd = error_histogram(err, title, "gaussian", fname or f"histo_gauss_{_slug(title)}.pdf")
    print(f"{title}: Gaussian mu = {mu:.6g} %, sigma = {sd:.6g} %")
    return mu, sd


def error_on_cylinder(ax, points, err, vertices, faces, cmap=FIG.CMAP_SEQ, norm_=None, s=2.4):
    """Stone asteroid, then the sample points coloured by err on top; returns the scatter."""
    ax.add_collection3d(FIG.stone_mesh(vertices, faces))
    sc = ax.scatter(
        points[:, 0], points[:, 1], points[:, 2], c=err, cmap=cmap, norm=norm_, s=s,
        linewidths=0, depthshade=False, zorder=2, rasterized=True,
    )
    ax.set_aspect("equal")
    FIG.style_3d(ax, labels=XYZ_LABELS)
    return sc


def _power_of_ten_axis(axis, values):
    """
    Put the power of ten of small values (< 1e-2) in the axis label rather than
    in an offset text; returns the unit string for the label.
    """
    k = int(np.floor(np.log10(np.max(values))))
    if k <= -2:
        axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v / 10.0**k:g}"))
        return rf"[$10^{{{k}}}\,\%$]"
    return PCT


def plot_error_on_cylinder(points, err, vertices, faces, title="Percentage Error"):
    """
    Relative fit error at the sample points, over the shaded asteroid (one of two subfigures).

    Args:
        points: (N, 3) sample positions.
        err: (N,) relative errors [%].
        vertices, faces: shape model drawn underneath.
        title: names the file (the figure itself carries no title).

    Saves cylerror_plot_<title>.pdf, cropped to what is drawn.
    """
    fig = plt.figure(figsize=(3.2, 2.4))
    ax = FIG.new_3d(fig, [0.0, 0.0, 0.8, 1.0])
    sc = error_on_cylinder(ax, points, err, vertices, faces)

    # Colour bar beside the drawn box, clear of the axis labels whatever the cylinder
    cax = fig.add_axes([0.85, 0.2, 0.03, 0.6])
    cbar = _colorbar(fig, sc, cax, "")
    cbar.ax.yaxis.set_major_locator(MaxNLocator(5))
    cbar.set_label("Relative Error  " + _power_of_ten_axis(cbar.ax.yaxis, err), fontsize=FIG.FS_TEXT, labelpad=3)

    def attach(bb):
        """Centre the colour bar on the drawn box bb (figure inches), just right of it."""
        W, H = fig.get_size_inches()
        h = 0.62 * bb.height
        cax.set_position([(bb.x1 + 0.05) / W, (bb.y0 + 0.5 * (bb.height - h)) / H, 0.07 / W, h / H])

    crop = FIG.fit_3d(fig, ax, SUB_W, attach, decorations=[cax])
    FIG.save(fig, _out(f"cylerror_plot_{_slug(title)}.pdf"), bbox_inches=crop)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Trajectories
# ═══════════════════════════════════════════════════════════════════════════


def plot_trajectories(t_poly, y_poly, t_fitted, y_fitted, vertices, faces, cyl,
                      colors=None, fname="trajectory_plot.pdf", label="Interior Cylindrical Harmonics"):
    """
    Polyhedron and CH trajectories with the asteroid and the cylinder, one 3-D view
    (the look of plot_trajectories_multiple, with one CH trajectory).

    Args:
        t_poly, t_fitted: epochs (unused; kept for call symmetry).
        y_poly, y_fitted: (>=3, K) states; rows 0-2 are the position.
        vertices, faces: shape model.
        cyl: the ch_raw.Cylinder.
        colors: unused (house colours); kept for old calls.
        fname: output file name.
        label: the CH trajectory's key.
    """
    return plot_trajectories_multiple(t_poly, y_poly, {label: y_fitted}, vertices, faces, cyl, fname=fname)


def plot_trajectories_multiple(t_poly, y_poly, traj_dict, vertices, faces, cyl,
                               fname="trajectory_comparison.pdf", width=0.6 * TEXTWIDTH):
    """
    Polyhedron trajectory and several CH trajectories over the asteroid (0.6 \\textwidth).

    Args:
        t_poly: epochs (unused; kept for call symmetry).
        y_poly: (>=3, K) polyhedron states.
        traj_dict: {label: (>=3, K) CH states}; "x" in a label prints as a times sign.
        vertices, faces: shape model.
        cyl: the ch_raw.Cylinder.
        fname: output file name.
        width: printed width [in].

    Saves trajectory_comparison.pdf.
    """
    fig = plt.figure(figsize=(4.0, 3.2))
    ax = FIG.new_3d(fig, [0.0, 0.0, 1.0, 0.85])
    ax.add_collection3d(FIG.stone_mesh(vertices, faces))  # asteroid, cylinder, then the trajectories
    draw_cylinder(ax, cyl, label="CH Cylinder")

    # Trajectories nested by width, so all of them stay visible where they overlap
    ax.plot(*y_poly[:3], label="Constant Density Polyhedron", lw=2.4, color="k", solid_capstyle="round", zorder=3)
    styles = [dict(color=FIG.BLUE, lw=1.3), dict(color=FIG.VERMILLION, lw=0.8, ls=(0, (3, 1.5)))]
    for k, (label, traj) in enumerate(traj_dict.items()):
        ax.plot(*traj[:3], label=label.replace("x", r"$\times$"), zorder=4 + k, **styles[k % 2])
    # start of the arc: a white-edged marker, so the direction of flight reads
    ax.plot(*y_poly[:3, :1], "o", ms=3.4, zorder=8, **FIG.marker("k"))

    ax.set_aspect("equal")
    FIG.style_3d(ax, labels=XYZ_LABELS)
    leg = fig.legend(loc="lower center", fontsize=FIG.FS_NOTE, handlelength=2.2, borderaxespad=0,
                     frameon=False)

    def attach(bb):
        """Legend centred just above the drawn box bb (figure inches)."""
        W, H = fig.get_size_inches()
        leg.set_bbox_to_anchor(((bb.x0 + 0.5 * bb.width) / W, (bb.y1 + 0.02) / H), transform=fig.transFigure)

    crop = FIG.fit_3d(fig, ax, width, attach, decorations=[leg])
    FIG.save(fig, _out(fname), bbox_inches=crop)
    return fig


def plot_trajectory_differences(t, y_poly, traj_dict, fname="trajectory_differences_semilogy.pdf"):
    """
    |CH - polyhedron| of each state component against time, log scale (\\textwidth).

    Args:
        t: (K,) epochs [s]; a backward arc (t decreasing) is plotted against the
            time before its epoch.
        y_poly: (6, K) polyhedron states.
        traj_dict: {label: (6, K) CH states}.
        fname: output file name.

    Saves trajectory_differences_semilogy.pdf.
    """
    fig, axs = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.0), sharex=True, layout="constrained")
    axs = axs.ravel()
    labels = [
        r"$|\delta x|$  [LU]", r"$|\delta y|$  [LU]", r"$|\delta z|$  [LU]",
        r"$|\delta v_x|$  [LU/s]", r"$|\delta v_y|$  [LU/s]", r"$|\delta v_z|$  [LU/s]",
    ]
    backward = t[-1] < t[0]
    t_hours = np.abs(t - t[0]) / 3600.0
    styles = [dict(color=FIG.BLUE, lw=1.0), dict(color=FIG.VERMILLION, lw=0.9, ls=(0, (3, 1.5)))]
    for j, (label, y_fit) in enumerate(traj_dict.items()):
        diff = np.abs(y_poly - y_fit)
        for i in range(6):  # skip t = 0, where every difference is exactly zero
            axs[i].semilogy(t_hours[1:], diff[i, 1:], label=label.replace("x", r"$\times$"), **styles[j % 2])
    for i, ax in enumerate(axs):
        ax.set_ylabel(labels[i])
        ygrid(ax)
        ax.set_xlim(0.0, t_hours[-1])
        if i >= 3:
            ax.set_xlabel("Time Before Epoch  [h]" if backward else "Time  [h]")
    handles, names = axs[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncol=len(names), frameon=False,
               fontsize=FIG.FS_NOTE, handlelength=2.2)
    return finish(fig, fname)


# ═══════════════════════════════════════════════════════════════════════════
# Posterior samples
# ═══════════════════════════════════════════════════════════════════════════


def corner_plot(samples, syms, unit="", width=0.62 * TEXTWIDTH, bins=40):
    """
    Corner plot of MCMC samples in the MCMC repository's look (as ch_uq's): marginals
    as a light-tint histogram with a darker outline, joints as the 1-2-3 sigma
    highest-density regions in BLUE tints, the posterior median as a white diamond;
    axes are deviations from the median in one power of ten, named in an
    'Axis units' block.

    Args:
        samples: (N, d) samples.
        syms: d TeX symbols without $ (r"\\Delta\\mu_1").
        unit: unit of the parameters (TeX allowed), '' for dimensionless.
        width: printed width [in] (square figure).

    Returns the figure (unsaved).
    """
    from matplotlib.lines import Line2D

    X0 = np.asarray(samples, float)
    nd = X0.shape[1]
    med = np.median(X0, axis=0)
    k = int(np.floor(np.log10(X0.std(axis=0).max())))
    X = (X0 - med) / 10.0**k
    r = 1.08 * np.maximum(np.abs(np.percentile(X, 0.1, axis=0)), np.abs(np.percentile(X, 99.9, axis=0)))

    fig, axes = plt.subplots(nd, nd, figsize=(width, width), squeeze=False)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.15, top=0.9, wspace=0.08, hspace=0.08)
    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if j > i:
                ax.set_axis_off()
                continue
            ax.set_xlim(-r[j], r[j])
            ax.xaxis.set_major_locator(MaxNLocator(3, symmetric=True))
            ax.tick_params(labelsize=FIG.FS_SMALL, length=2.0, pad=1.5)
            if i == j:  # marginal
                FIG.hist_step(ax, X[:, i], np.linspace(-r[i], r[i], bins + 1), FIG.BLUE, density=True)
                ax.axvline(0.0, color=FIG.BLUE, lw=0.8, ls="--")
                q16, q84 = np.percentile(X0[:, i], [16, 84])
                ax.set_title(rf"${syms[i]} = {sci(med[i], 3)} \pm {sci(0.5 * (q84 - q16))}$",
                             loc="left", fontsize=FIG.FS_SMALL, pad=2)
                ax.set_ylim(bottom=0.0)
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
            else:  # joint (x: j, y: i)
                ax.set_ylim(-r[i], r[i])
                ax.yaxis.set_major_locator(MaxNLocator(3, symmetric=True))
                FIG.hpd_regions(ax, X[:, [j, i]], FIG.BLUE, lw=0.4)
                ax.plot(0.0, 0.0, ls="none", marker="D", ms=2.8, mfc="w", mec=FIG.BLUE, mew=0.7, zorder=5)
            if i < nd - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(rf"$\delta {syms[j]}$", fontsize=FIG.FS_TEXT, labelpad=1)
            if j > 0 and i != j:
                ax.set_yticklabels([])
            elif j == 0 and i > 0:
                ax.set_ylabel(rf"$\delta {syms[i]}$", fontsize=FIG.FS_TEXT, labelpad=1)
    fig.align_ylabels(axes[:, 0])
    fig.align_xlabels(axes[-1, :])

    handles = [
        FIG.hpd_handle(FIG.BLUE),
        Line2D([], [], ls="--", color=FIG.BLUE, lw=0.8, marker="D", ms=3, mfc="w", mec=FIG.BLUE, mew=0.7),
    ]
    labels = [r"MCMC Posterior (1$\sigma$, 2$\sigma$, 3$\sigma$)", "Posterior Median"]
    top_right = axes[0, -1].get_position()
    from matplotlib.legend_handler import HandlerTuple

    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(top_right.x1, top_right.y1),
               fontsize=FIG.FS_NOTE, frameon=False, handlelength=2.2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
    u = f" {unit}" if unit else ""
    fig.text(top_right.x1, top_right.y1 - 0.2 * (top_right.y1 - axes[-1, -1].get_position().y0),
             "Axis units (from the median):\n"
             + ", ".join(rf"$\delta {s}$" for s in syms) + rf" [$10^{{{k}}}${u}]",
             ha="right", va="top", fontsize=FIG.FS_NOTE, linespacing=1.5)
    return fig
