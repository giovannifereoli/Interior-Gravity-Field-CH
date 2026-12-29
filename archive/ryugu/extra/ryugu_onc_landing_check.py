#!/usr/bin/env python3
"""
ryugu_onc_landing_check.py — do the SCI boulders show up where the CH forward propagation
(ryugu_sci_ejecta_srif.py forward) lands them?

ONC-T v-band I/F frames from the two matched descents over the SCI site, before (CRA1,
2019-03-21) and after (CRA2, 2019-04-25) the impact: the same raster, frame for frame, at
0.18 m/px.  For each pair the pre-impact frame is resampled into the post-impact frame through
the per-pixel latitude / longitude backplanes (shape model SPC 3M), the residual pointing offset
is removed by phase correlation, and the two are differenced after a local photometric
normalization.  New boulders appear as a bright blob + shadow in the difference.

Commands
  download   12 frames (6 pairs): I/F image + latitude / longitude backplanes (range requests)
  check      registration, difference maps, candidates in the predicted landing zones, figure
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
import os as _os, sys as _sys  # shared modules live in <repo>/common
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "..", "common")))
import figstyle as FIG  # noqa: E402  shared figure style (MCMC journal look)

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
DATA_DIR = PROJECT_DIR / "data" / "onc_landing"  # downloads only
FIT_DIR = PROJECT_DIR / "data" / "ryugu_sci" / "fit"
IMG_OUT = PROJECT_DIR / "figures"

ONC = "https://data.darts.isas.jaxa.jp/pub/pds4/data/hyb2/hyb2_onc"
# matched CRA1 / CRA2 frames (k-th frame of each raster); 1-5 hold the predicted landing zones
PAIRS = [("20190321_185850", "20190425_024410"), ("20190321_190222", "20190425_024742"),
         ("20190321_190554", "20190425_025114"), ("20190321_191258", "20190425_025818"),
         ("20190321_191630", "20190425_030150"), ("20190321_190926", "20190425_025446")]
NPX = 1024
IMG_OFFSET = 25920  # l2d: secondary-HDU data, 1024 x 1024 IEEE754 MSB single (PDS4 label)
BP_LON, BP_LAT = 8640, 8640 + 4 * NPX * NPX  # l2dbpc backplane layers 1 (lon) and 2 (lat) [deg]
HP_SIGMA = 20.0  # [px] local photometric normalization (I / smoothed I)
K_MAD = 5.0  # change threshold in robust sigma of the difference
MIN_AREA = 6  # [px] smallest change blob (a 0.5-m boulder covers ~6 px at 0.18 m/px)


def _urls(stamp):
    day = stamp[:8]
    img = f"{ONC}/data_iof/proximity/{day}/hyb2_onc_{stamp}_tvf_l2d.fit"
    bp = f"{ONC}/geometry/proximity/{day}/hyb2_onc_{stamp}_tvf_l2dbpc.fit"
    return img, bp


def _get(url, dst, rng=None):
    if dst.exists() and dst.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    if rng:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        f.write(r.read())


def download():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        for st in pair:
            img, bp = _urls(st)
            _get(img, DATA_DIR / f"{st}_iof.fit")
            _get(bp, DATA_DIR / f"{st}_lonlat.bin", (BP_LON, BP_LAT + 4 * NPX * NPX - 1))
            print("  ", st)


def load(stamp):
    """I/F image and per-pixel unit vectors (body frame, NaN off the body)."""
    raw = (DATA_DIR / f"{stamp}_iof.fit").read_bytes()
    img = np.frombuffer(raw, ">f4", NPX * NPX, IMG_OFFSET).reshape(NPX, NPX).astype(float)
    bp = np.frombuffer((DATA_DIR / f"{stamp}_lonlat.bin").read_bytes(), ">f4").reshape(2, NPX, NPX).astype(float)
    lon, lat = np.radians(bp[0]), np.radians(bp[1])
    ok = np.isfinite(lon) & np.isfinite(lat) & (np.abs(bp[1]) <= 90) & (bp[0] >= 0) & (bp[0] <= 360) & (img > 0)
    u = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    u[~ok] = np.nan
    return img, u, ok


def to_pixels(u_img, ok, U, tol_px=2.0, res_rad=None):
    """Pixel (x, y) of body directions U (n, 3) in an image with direction backplane u_img; NaN if off-frame."""
    from scipy.spatial import cKDTree

    yy, xx = np.nonzero(ok)
    tree = cKDTree(u_img[ok])
    step = np.nanmedian(np.linalg.norm(u_img[1:, :] - u_img[:-1, :], axis=-1)) if res_rad is None else res_rad
    U = np.atleast_2d(U)
    out = np.full((len(U), 2), np.nan)
    fin = np.flatnonzero(np.isfinite(U).all(1))  # off-body queries would make the search exhaustive
    d, i = tree.query(U[fin], distance_upper_bound=tol_px * step)
    hit = np.isfinite(d)
    out[fin[hit]] = np.column_stack([xx[i[hit]], yy[i[hit]]])
    return out


def register(pre, u_pre, ok_pre, u_post, ok_post):
    """Pre-impact frame resampled into the post-impact frame through the backplanes (pixel by pixel)."""
    from scipy.ndimage import map_coordinates

    P = to_pixels(u_pre, ok_pre, np.where(ok_post[..., None], u_post, np.nan).reshape(-1, 3), tol_px=3.0)
    P = P.reshape(NPX, NPX, 2)
    good = ok_post & np.isfinite(P[..., 0])
    warped = np.full((NPX, NPX), np.nan)
    warped[good] = map_coordinates(pre, [P[..., 1][good], P[..., 0][good]], order=1)
    return warped, good


def normalize(img, good):
    from scipy.ndimage import gaussian_filter

    a = np.where(good, img, 0.0)
    w = gaussian_filter(good.astype(float), HP_SIGMA)
    m = gaussian_filter(a, HP_SIGMA) / np.maximum(w, 1e-6)
    return np.where(good & (w > 0.5), a / np.maximum(m, 1e-9), np.nan)


def site_frames():
    import ryugu_sci_ejecta_CH as R

    body = R.Body()
    p, _ = body.surface_point(R.SCI_LAT, R.SCI_LON)
    up, _ = body.mean_normal(p, 20.0)
    return R, R.ENU(p, up)


def predictions(R, enu):
    """Landing points of ryugu_sci_ejecta_srif forward: mean, 1-sigma ellipse and Monte Carlo draws, as body directions."""
    fwd = json.loads((FIT_DIR / "forward.json").read_text())
    out = {}
    for n, r in fwd.items():
        if r.get("kind") != "land":
            continue
        qe, C = np.array(r["qe"]), np.array(r["Cq"])
        lam, V = np.linalg.eigh(C[:2, :2])
        th = np.linspace(0, 2 * np.pi, 121)
        ell = qe[:2] + (V @ (np.sqrt(np.clip(lam, 0, None))[:, None] * [np.cos(th), np.sin(th)])).T
        ell = np.column_stack([ell, np.full(len(ell), qe[2])])
        mc = np.array(r["mc"])
        mc = mc[mc[:, 4] > 0.5][:, 1:4]
        unit = lambda Q: (lambda B: B / np.linalg.norm(B, axis=1, keepdims=True))(enu.to_body(Q))  # noqa: E731
        out[n] = dict(mean=unit(qe[None]), ell=unit(ell), mc=unit(mc), te=r["te"])
    return out


def check():
    from scipy.ndimage import label, shift
    from skimage.registration import phase_cross_correlation

    R, enu = site_frames()
    pred = predictions(R, enu)
    results, panels = [], []
    for pre_s, post_s in PAIRS:
        pre, u_pre, ok_pre = load(pre_s)
        post, u_post, ok_post = load(post_s)
        warped, good = register(pre, u_pre, ok_pre, u_post, ok_post)
        a, b = normalize(warped, good), normalize(post, good)
        both = np.isfinite(a) & np.isfinite(b)
        sh, err, _ = phase_cross_correlation(np.where(both, b, 1.0), np.where(both, a, 1.0), upsample_factor=10)
        a = shift(np.where(np.isfinite(a), a, 1.0), sh, order=1)  # residual pointing offset
        D = np.where(both, b - a, np.nan)
        mad = 1.4826 * np.nanmedian(np.abs(D - np.nanmedian(D)))
        new = label(np.nan_to_num(D) > K_MAD * mad)[0]  # brighter after: candidate new boulder (lit face)
        areas = np.bincount(new.ravel())
        blobs = [(np.argwhere(new == k).mean(0)[::-1], areas[k]) for k in range(1, len(areas)) if areas[k] >= MIN_AREA]
        res_m = np.nanmedian(np.linalg.norm(u_post[1:] - u_post[:-1], axis=-1)) * 450.0
        row = dict(pre=pre_s, post=post_s, shift_px=[float(v) for v in sh], mad=float(mad), n_blobs=len(blobs),
                   frac_valid=float(both.mean()), res_m=float(res_m))
        for n, pr in pred.items():
            pm = to_pixels(u_post, ok_post, pr["mc"])
            inside = np.isfinite(pm[:, 0])
            row[f"{n}_mc_in_frame"] = int(inside.sum())
            if inside.sum() >= 10:
                # blobs within the 95 % Monte Carlo cloud (distance to the nearest draw < 10 m)
                if blobs:
                    bx = np.array([b_[0] for b_ in blobs])
                    dmin = np.min(np.linalg.norm(bx[:, None, :] - pm[inside][None], axis=2), axis=1) * res_m
                    row[f"{n}_blobs_near"] = int(np.sum(dmin < 10.0))
                panels.append((n, pre_s, post_s, a, b, D, mad, pm, to_pixels(u_post, ok_post, pr["ell"]),
                               to_pixels(u_post, ok_post, pr["mean"]), blobs, res_m))
        results.append(row)
        print(json.dumps(row))
    (FIT_DIR / "onc_landing_check.json").write_text(json.dumps(results, indent=1))
    fig_check(panels, IMG_OUT / "ryugu_onc_landing_check.pdf")


def fig_check(panels, path):
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(PROJECT_DIR.parents[2] / "density"))
    import global_pt1 as G
    import matplotlib.pyplot as plt

    from ryugu_sci_ejecta_srif import BOULDER_STYLE, _box, _handle, _legend_below

    fs = G.FONT_SCALE
    # one row per boulder: the pair that holds most of its Monte Carlo cloud
    best = {}
    for p in panels:
        if p[0] not in best or np.isfinite(p[7][:, 0]).sum() > np.isfinite(best[p[0]][7][:, 0]).sum():
            best[p[0]] = p
    rows = [best[n] for n in sorted(best)]
    fig, axs = plt.subplots(len(rows), 3, figsize=FIG.size(12.6, 4.3 * len(rows) + 0.8), squeeze=False)
    for r, (n, pre_s, post_s, a, b, D, mad, pm, pe, p0, blobs, res_m) in enumerate(rows):
        col, _ = BOULDER_STYLE[n]
        ok = np.isfinite(pm[:, 0])
        pts = np.vstack([pm[ok], pe[np.isfinite(pe[:, 0])], p0[np.isfinite(p0[:, 0])]])
        c = np.median(pts, 0)
        half = int(min(NPX // 2, max(150, 1.1 * np.max(np.abs(pts - c)))))  # the whole 1-sigma ellipse and cloud
        x0, y0 = int(np.clip(c[0] - half, 0, NPX - 2 * half)), int(np.clip(c[1] - half, 0, NPX - 2 * half))
        win = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
        ext = (x0 - 0.5, x0 + 2 * half - 0.5, y0 + 2 * half - 0.5, y0 - 0.5)
        for j, (img, title, cmap, lim) in enumerate(((a, f"Before (CRA1, {pre_s[:8]})", "gray", (0.6, 1.4)),
                                                     (b, f"After (CRA2, {post_s[:8]})", "gray", (0.6, 1.4)),
                                                     (D, "After $-$ Before (Normalized)", "RdBu_r", (-6 * mad, 6 * mad)))):
            ax = axs[r, j]
            ax.imshow(img[win], cmap=cmap, vmin=lim[0], vmax=lim[1], extent=ext, interpolation="nearest")
            ax.plot(pm[ok, 0], pm[ok, 1], "o", color=col, ms=2.4, mec="w", mew=0.3, alpha=0.9)
            ax.plot(pe[:, 0], pe[:, 1], "-", color=col, lw=1.1)
            ax.plot(p0[:, 0], p0[:, 1], "X", color=col, ms=7.7, mec="k", mew=0.55)
            if j == 2:
                for (bx, by), ar in blobs:
                    if ext[0] <= bx <= ext[1] and ext[3] <= by <= ext[2]:
                        ax.add_patch(plt.Circle((bx, by), 6, fill=False, ec="k", lw=0.65))
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title)
        axs[r, 0].set_ylabel(f"{n}  ({post_s[9:]} UTC)", color=col)
        sb = 20.0 / res_m  # 20-m scale bar
        axs[r, 0].plot([ext[0] + 15, ext[0] + 15 + sb], [ext[2] - 15] * 2, color="w", lw=2.1)
        axs[r, 0].text(ext[0] + 15 + sb / 2, ext[2] - 22, "20 m", color="w", ha="center", va="bottom", fontsize=FIG.FS_NOTE)
        _box(axs[r, 2], f"{K_MAD:.0f}$\\sigma$ brightening blobs: circles", fs, "ll")
    hs = [_handle(plt, ls="", marker=".", color="0.3", ms=5.6), _handle(plt, color="0.3", lw=1.1),
          _handle(plt, ls="", marker="X", color="0.6", mec="k", ms=7), _handle(plt, ls="", marker="o", mfc="none", mec="k", ms=7)]
    _legend_below(fig, hs, ["Monte Carlo Landing", r"Linear $1\sigma$", "Predicted Landing (Mean)", "Change Blob"], fs,
                  bottom=0.06)
    G._savefig(fig, str(path), bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("download", "check", "all"))
    a = ap.parse_args()
    if a.command in ("download", "all"):
        download()
    if a.command in ("check", "all"):
        check()


if __name__ == "__main__":
    main()
