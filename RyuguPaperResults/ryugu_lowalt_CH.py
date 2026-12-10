#!/usr/bin/env python3
"""
ryugu_lowalt_CH.py — local gravity of Ryugu from low-altitude ballistic arcs, with cylindrical
harmonics: objects released by Hayabusa2 a few tens of metres above the surface and imaged by
ONC-W1 / W2 while they fell (and bounced).

Events (catalog EVENTS)
  mascot      2018-10-03  MASCOT lander, released at ~41 m; free fall + bounces (Scholten et al. 2019)
  minerva1    2018-09-21  MINERVA-II-1 rovers 1A/1B, released at ~55 m
  tm_b        2018-10-25  target marker B (TD1-R1-A), flash-lit, 2-s cadence
  tm_a        2019-05-30  target marker A (PPTD-TM), flash-lit, 2-s cadence
  (touchdowns TD1 2019-02-22 / TD2 2019-07-11: the spacecraft itself, thrusting; not yet)

Data: RyuguPaperResults/data/ryugu_lowalt (downloads only).  Run with python3.12 -P (spiceypy, cv2).

Commands
  download     SPICE kernels (NAIF PDS4 hyb2_spice) + ONC W1/W2 L2c frames + lon/lat and range backplanes
  inventory    kernel coverage at the event, spacecraft altitude, frames, reference object track
  geometry     camera poses on one datum: the reference frame's SPC solution, every other W1 frame
               resected against it (SIFT landmarks on the reference RANGE backplane, RANSAC EPnP);
               figure: cut-outs on the reconstructed track (Images/ryugu_lowalt_<event>_pose.pdf)
  measure      the object in every frame (two-pass point-source detection, Gaussian centroid);
               measurements.csv + Images/ryugu_lowalt_<event>_detections.pdf
  information  linearized sigma(g_up)/|g| of the fall: detections / + release point / + shadows
  arcs         free fall of the SPACECRAFT (ARCS): image-registered positions (SfM SPK, camera lever arm
               removed); batch SRIF with JPL-style iterations (data weight = prefit RMS of each iteration),
               CH-only dynamics, batch stochastic accelerations (high in turning / unobserved batches), impulse
               at known events; CH prior N(0, I) and, in the SCI cylinder, the ejecta posterior -> fit/*.npz
  report       OD report of the estimated arc fits: state-vector tables (a priori, estimate, sigma),
               residual / convergence summary, LaTeX (tables/ryugu_lowalt_od.tex), residual,
               correlation, CH-coefficient, trajectory and shape-model (3D) figures
  chsh         CH vs SH on the fitted arcs: field error vs SH degree, propagated position error vs the data
               weights, and the real positions fitted in each fixed field (Images/ryugu_lowalt_ch_vs_sh.pdf)
  scan         every same-camera window of SfM positions below 1.4 km: quadratic residual and
               |a - g|/|g| against the constant-density field (free-fall candidates)

Findings (MASCOT, 2026-12-08)
  - Geometry: LIDAR SPK sits ~50 m (lateral) off the SPC solutions after 02:00; the per-image SPC
    kernels disagree with each other's landmarks by 0.3-7 m / 2-7 px and with their own backplanes
    by 3-6 m (backplane RANGE is in km, 0 off-body).  One datum + resection: rms 0.4-0.8 px.
  - MASCOT is a 1-3 px point that glints / goes dark as it tumbles: 12 of 17 W1 frames detected
    (5 in the free fall 01:59:40-02:02:52, 6 in the hop 02:05:32-02:08:12); lost in boulder shadow
    02:03:24-02:05:00.
  - Information: a near-nadir camera does not see the fall (depth).  sigma(g_up)/|g| = 5.4 from
    the detections, 4.3 with the release point, 0.42 with shadows, 0.25 with both: the arcs cannot
    constrain the field (the GM prior alone is 1.3 %).  No CH fit is run on them for that reason.

Findings (spacecraft arcs, 2026-12-09)
  - LIDAR (DARTS hyb2_lidar, 1 Hz, 0.5 m quantization, terrain-dominated): it locates the
    low-altitude windows, but descents/ascents are guided at constant speed (no g signature) and the
    instrument stops at 44 m (TD1) / 30 m (TD2) and is off after both touchdowns.  The image positions
    (1-5 mm) carry the information; LIDAR adds nothing at that level.
  - The SfM SPK holds CAMERA positions (W1 - W2 records differ by their 1.26-m separation).
  - mascot_coast (35 m, W2, 80 s): needs the MASCOT separation recoil, dv = (0.13, -0.62, 0.92)
    +- 0.2 mm/s ENU (|dv| 1.1 mm/s: 9.6 kg x ~6 cm/s / 600 kg); then the constant-density field fits
    at 0.8-3.9 mm (chi2/N 0.65); model-free g_U = -12.75 +- 0.30 vs -12.41 e-5 m/s^2.  CH arc alone:
    DFS 1.2, g_U -12.30 +- 0.46 (prior +-0.86).
  - td2_fall (8 m -> contact at 01:06:19, W1, 83 s): NOT free fall as is (|a - g| = 5e-5, 15 sigma);
    a 4.6 mm/s pulse in the 44-s image gap (01:04:57-01:05:41) restores chi2/N 0.95 with the
    constant-density field.  CH: arc alone g_U -15.25 +- 0.85 (1.6 sigma high), ejecta + arc
    -14.36 +- 0.52 (ejecta alone -13.74 +- 0.60), DFS 0.52.  Conditional on that pulse.
  - TD1: no image positions below 44 m in the SfM SPK; own resection fails across the 10x scale gap.
  - scan -> the ascents after the 2018 touchdown rehearsals (W1, 2 s cadence).  Over 9 min neither is
    ballistic (attitude slews 6-19 deg; chi2/N 70-80 even with the best single impulse).  Dense first 72 s:
    tdr1_ascent (47-90 m) REJECTED by the ballistic gate (chi2/N 14; model-free g_U -17.9 vs -10.1);
    tdr1a_ascent (73-109 m) passes (chi2/N 1.5): CH arc alone g_U -10.00 +- 0.25 vs prior -9.12 +- 0.53
    e-5 m/s^2, DFS 1.3, chi2/N 1.23.
  - Fitter (2026-12-09, user: "an easy SRIF as JPL people do"): batch SRIF, Householder triangularization of
    [a priori information array; whitened data] per iteration; data weight per ENU component = prefit RMS of the
    iteration, Helmert DOF-corrected (plain RMS let TD2's weight slide to any floor while the CH field absorbed
    the data).  Non-gravitational model: MONTE-style batch stochastic accelerations (10 s, 1e-6 m/s^2, white),
    STOCH_HIGH = 3e-4 in batches where the spacecraft slews (CK rate > 0.1 deg/s) or that lie in an image gap
    > 40 s; the MASCOT separation is an impulsive maneuver.  No gate, no model-free side fits.
  - Results (CH prior alone; g_U in 1e-5 m/s^2): mascot_coast -12.54 +- 0.60 (prior -12.41 +- 0.86);
    tdr1a_ascent (72 s) -10.29 +- 0.29 (prior -9.12 +- 0.53); td2_fall -14.31 +- 0.92 (prior -13.87 +- 1.17),
    ejecta + TD2 -13.94 +- 0.48.  Extending tdr1a to 538 s adds nothing (see ARCS).

TODO (low-altitude)
  1. Arcs at other sites cannot be combined except through GM: one cylinder per site.
  2. Thruster log (ISAS/JAXA) for TD2 and the ascents: turns td2_fall from conditional to firm.
  3. TD1: own photogrammetric chain 22:04 -> 22:28 (frame-to-frame SfM + scale from the SPC frame).
  4. MASCOT shadows + release point (25-40 % on g at best); TM-B / TM-A objects: nadir-depth limit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))
DATA_DIR = PROJECT_DIR / "data" / "ryugu_lowalt"
IMG_OUT = PROJECT_DIR / "Images"

ONC = "https://data.darts.isas.jaxa.jp/pub/pds4/data/hyb2/hyb2_onc"
NAIF = "https://naif.jpl.nasa.gov/pub/naif/pds/pds4/hyb2/hyb2_spice/spice_kernels"
SPC_SPK = "hyb2_spc_pos_20180619_20191119_v20200323_v02.bsp"
LIDAR = "https://data.darts.isas.jaxa.jp/pub/pds4/data/hyb2/hyb2_lidar/data_range/proximity"  # daily CSV
KERNELS = [  # (folder, file); loaded in this order: a later kernel wins where both cover an epoch
    ("lsk", "naif0012.tls"), ("pck", "ryugu_v10.tpc"), ("sclk", "hyb2_20230214_v01.tsc"),
    ("fk", "hyb2_v17.tf"), ("fk", "hyb2_ryugu_v01.tf"), ("fk", "hyb2_mascot_v03.tf"), ("ik", "hyb2_onc_v05.ti"),
    ("spk", "hyb2_de430.bsp"), ("spk", "2162173_ryugu_v02.bsp"),
    ("spk", "lidar_derived_trj_20191114_no6dofc_v03.bsp"),  # low-altitude trajectory (LIDAR); ~50 m off SPC here
    ("spk", SPC_SPK),  # SPC: one image-registered point solution per ONC exposure (wins inside the exposure)
    ("spk", "hyb2_mascot_lander_v02.bsp"), ("spk", "hyb2_mascot_ls_v01.bsp"),
    ("spk", "hyb2_struct_v01.bsp"),  # instrument positions on the spacecraft (camera lever arms)
    ("ck", "AOCS"),  # placeholder: the year's AOCS attitude (CK_YEAR), before the SPC attitude so that SPC wins
    ("ck", "hyb2_spc_20180619_20191119_v20200323_v03.bc"), ("ck", "hyb2_mascot_lander_v01.bc"),
]
CK_YEAR = {"2018": "hyb2_aocsc_2018_v04.bc", "2019": "hyb2_aocsc_2019_v04.bc"}  # AOCS attitude
PCK_URL = {"naif0012.tls": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/naif0012.tls"}

# frame windows from the DARTS listings (UTC hhmmss); release epochs from the mission timeline (checked in inventory)
EVENTS = {
    "mascot": dict(date="20181003", release="2018-10-03T01:57:20", contact="2018-10-03T02:03:05", obj="MASCOT",
                   ref="20181003_020148", lidar=("20181003",),
                   w1=("015900", "021000"), w2=("015600", "015900")),
    "td1": dict(date="20190221", obj="TD1", lidar=("20190221",), w1=("220200", "223000"), w2=None,
                ref="20190221_220426"),
    "td2": dict(date="20190711", obj="TD2", lidar=("20190710", "20190711"), w1=("003300", "010712"), w2=None,
                ref="20190711_003732"),
    "tdr1": dict(date="20181015", obj="TD1-R1 rehearsal", w1=None, w2=None),
    "minerva1": dict(date="20180921", release="2018-09-21T04:06:00", obj="MINERVA-II-1",
                     w1=("040900", "041800"), w2=("040600", "040800")),
    "tm_b": dict(date="20181025", release="2018-10-25T02:48:00", obj="TM-B", w1=("024900", "025830"), w2=None),
    "tm_a": dict(date="20190530", release="2019-05-30T02:25:00", obj="TM-A", w1=("022600", "024600"), w2=None),
}
NPX = 1024
BP0 = 8640  # first data byte of the l2dbpc backplane cube
CAM_FRAME = {"w1": "HAYABUSA2_ONC-W1", "w2": "HAYABUSA2_ONC-W2", "t": "HAYABUSA2_ONC-T"}


# ═══════════════════════════════════════════════════════════════════════════
# download
# ═══════════════════════════════════════════════════════════════════════════
def _get(url, dst, rng=None, tries=6):
    """Download to a local temp file (outside the synced tree), resuming after a stalled read; then move."""
    import shutil
    import tempfile

    if dst.exists() and dst.stat().st_size > 0:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    a, b = rng if rng else (0, None)
    tmp = Path(tempfile.gettempdir()) / f"ryugu_lowalt_{abs(hash(url))}.part"
    tmp.unlink(missing_ok=True)
    for k in range(tries):
        got = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
        if a + got or b is not None:
            req.add_header("Range", f"bytes={a + got}-{'' if b is None else b}")
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            break
        except (TimeoutError, OSError) as e:  # noqa: PERF203
            if k == tries - 1:
                raise
            print(f"  retry {k + 1} ({e.__class__.__name__}) at {tmp.stat().st_size if tmp.exists() else 0} bytes")
    shutil.move(str(tmp), str(dst))
    return True


def _listing(url):
    import re

    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return sorted(set(re.findall(r'href="([^"?/][^"]*)"', r.read().decode("utf-8", "replace"))))


def kernel_list(event):
    y = EVENTS[event]["date"][:4]
    return [(d, CK_YEAR[y] if f == "AOCS" else f) for d, f in KERNELS]


def frames(event):
    """W1 / W2 L2c frames of the event window: [(stamp, camera)]."""
    ev = EVENTS[event]
    names = _listing(f"{ONC}/data_calibrated/proximity/{ev['date']}/")
    out = []
    for cam in ("w1", "w2"):
        win = ev[cam]
        if not win:
            continue
        for n in names:
            if n.endswith(f"_{cam}f_l2c.fit"):
                hhmmss = n.split("_")[3]
                if win[0] <= hhmmss <= win[1]:
                    out.append((f"{ev['date']}_{hhmmss}", cam))
    return out


def download_lidar(event):
    """LIDAR daily range (L1b) and footprint (L2 topo) time series of the event days, with their labels."""
    names = _listing(f"{LIDAR}/")
    for day in EVENTS[event].get("lidar", ()):
        for n in names:
            if f"_{day}_" in n and n.startswith(("hyb2_ldr_l1b_aocsm_range_ts", "hyb2_ldr_l2_aocsm_topo_ts")):
                if _get(f"{LIDAR}/{n}", DATA_DIR / "lidar" / n):
                    print(f"  lidar {n}")


def download(event):
    download_lidar(event)
    kd = DATA_DIR / "kernels"
    for folder, f in kernel_list(event):
        url = PCK_URL.get(f, f"{NAIF}/{folder}/{f}")
        if _get(url, kd / f):
            print(f"  kernel {f}")
    ev = EVENTS[event]
    if not (ev.get("w1") or ev.get("w2")):
        return
    fr = frames(event)
    geo = set(_listing(f"{ONC}/geometry/proximity/{ev['date']}/"))
    for st, cam in fr:
        name = f"hyb2_onc_{st}_{cam}f"
        _get(f"{ONC}/data_calibrated/proximity/{ev['date']}/{name}_l2c.fit", DATA_DIR / event / f"{name}_l2c.fit")
        if f"{name}_l2dbpc.fit" in geo:  # backplane cube (float32 planes after an 8640-byte header)
            url = f"{ONC}/geometry/proximity/{ev['date']}/{name}_l2dbpc.fit"
            _get(url, DATA_DIR / event / f"{name}_lonlat.bin", (BP0, BP0 + 8 * NPX * NPX - 1))  # planes 1-2
            _get(url, DATA_DIR / event / f"{name}_range.bin", (BP0 + 24 * NPX * NPX, BP0 + 28 * NPX * NPX - 1))  # 7
    (DATA_DIR / event / "frames.json").write_text(json.dumps(fr))
    print(f"  {event}: {len(fr)} frames")


# ═══════════════════════════════════════════════════════════════════════════
# SPICE geometry
# ═══════════════════════════════════════════════════════════════════════════
def furnish(event):
    import spiceypy as sp

    sp.kclear()
    for _, f in kernel_list(event):
        sp.furnsh(str(DATA_DIR / "kernels" / f))
    return sp


def _ids(sp):
    """NAIF ids of the spacecraft, Ryugu and MASCOT (from the loaded kernels)."""
    ids = {}
    for name in ("HAYABUSA2", "RYUGU"):
        ids[name] = sp.bodn2c(name)
    ids["MASCOT"] = -37700  # hyb2_mascot_lander SPK (reconstructed descent and bounces); no name in the FK
    return ids


def coverage(sp, path, idcode):
    cov = sp.spkcov(str(path), idcode)
    n = sp.wncard(cov)
    return [tuple(sp.wnfetd(cov, i)) for i in range(n)]


def state(sp, target, et, frame="RYUGU_FIXED"):
    s, _ = sp.spkezr(target, et, frame, "NONE", "RYUGU")
    return np.array(s) * 1e3  # [m, m/s]


def intrinsics(sp, cam):
    """Pinhole focal length [px] = 1 / IFOV and the CCD centre (0-based) from the ONC IK (no distortion yet)."""
    code = sp.bodn2c(CAM_FRAME[cam])
    ifov = sp.gdpool(f"INS{code}_IFOV", 0, 1)[0]  # [rad / px]
    c = np.array(sp.gdpool(f"INS{code}_CCD_CENTER", 0, 2), float) - 1.0  # 1-based in the IK
    return 1.0 / ifov, c


def project(P, pos, rot, fpx, c):
    """Ryugu-fixed points -> pixel (x right, y down); NaN behind the camera."""
    v = (np.atleast_2d(P) - pos) @ rot  # camera frame (+z boresight)
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = np.column_stack([c[0] + fpx * v[:, 0] / v[:, 2], c[1] + fpx * v[:, 1] / v[:, 2]])
    uv[v[:, 2] <= 0] = np.nan
    return uv


def utc_of(stamp):
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"


def inventory(event):
    sp = furnish(event)
    ev = EVENTS[event]
    ids = _ids(sp)
    print(f"{event}: {ev['obj']}, release {ev['release']} UTC; NAIF ids {ids}")
    kd = DATA_DIR / "kernels"
    for f in ("lidar_derived_trj_20191114_no6dofc_v03.bsp", "hyb2_spc_pos_20180619_20191119_v20200323_v02.bsp",
              "hyb2_mascot_lander_v02.bsp"):
        for name, idc in ids.items():
            try:
                cov = coverage(sp, kd / f, idc)
            except Exception:  # noqa: BLE001
                continue
            et0 = sp.str2et(ev["release"])
            near = [w for w in cov if w[0] - 3600 <= et0 <= w[1] + 3600]
            if cov:
                print(f"  {f}: {name} {len(cov)} windows; around the event: "
                      f"{[(sp.et2utc(a, 'ISOC', 0), sp.et2utc(b, 'ISOC', 0)) for a, b in near][:3]}")
    et0 = sp.str2et(ev["release"])
    import ryugu_sci_ejecta_CH as R

    for dt in (-120, 0, 120, 300, 600):
        try:
            s = state(sp, "HAYABUSA2", et0 + dt)
            lat, lon = R.unit_to_latlon(s[:3])
            print(f"  s/c t{dt:+5d} s: |r| {np.linalg.norm(s[:3]):7.1f} m, lat {lat[0]:6.2f} lon {lon[0]:7.2f}, "
                  f"|v| {100 * np.linalg.norm(s[3:]):5.2f} cm/s")
        except Exception as e:  # noqa: BLE001
            print(f"  s/c t{dt:+5d} s: {str(e).splitlines()[0][:90]}")
    if "MASCOT" in ids and event == "mascot":
        for dt in (0, 60, 180, 360, 600, 900):
            try:
                s = state(sp, "-37700", et0 + dt)
                lat, lon = R.unit_to_latlon(s[:3])
                print(f"  MASCOT t{dt:+5d} s: |r| {np.linalg.norm(s[:3]):7.1f} m, lat {lat[0]:6.2f} lon {lon[0]:7.2f}, "
                      f"|v| {100 * np.linalg.norm(s[3:]):5.2f} cm/s")
            except Exception as e:  # noqa: BLE001
                print(f"  MASCOT t{dt:+5d} s: {str(e).splitlines()[0][:90]}")
    fr = json.loads((DATA_DIR / event / "frames.json").read_text())
    print(f"  frames: {len(fr)} ({', '.join(sorted({c for _, c in fr}))})")


def load_frame(event, stamp, cam):
    """L2c image and its mid-exposure UTC (header length differs between W1 and W2: read the FITS properly)."""
    from astropy.io import fits

    with fits.open(DATA_DIR / event / f"hyb2_onc_{stamp}_{cam}f_l2c.fit", memmap=False) as h:
        return np.asarray(h[1].data, float), h[1].header["DATE-OBS"]


def load_plane(event, stamp, cam, what):
    """Backplanes from the l2dbpc cube: 'lonlat' (2, N, N) [deg] or 'range' (N, N) [m; stored in km despite
    BUNIT7 = 'm', 0 off the body]; NaN where undefined."""
    f = DATA_DIR / event / f"hyb2_onc_{stamp}_{cam}f_{what}.bin"
    if not f.exists():
        return None
    a = np.frombuffer(f.read_bytes(), ">f4").astype(float).reshape(-1, NPX, NPX)
    a[~np.isfinite(a) | (np.abs(a) > 1e6)] = np.nan
    if what == "range":
        return np.where(a[0] > 0, 1e3 * a[0], np.nan)
    return a


def spc_windows(sp):
    """Exposure windows [et0, et1] of the SPC point solutions of the spacecraft (one SPK segment per exposure)."""
    h = sp.dafopr(str(DATA_DIR / "kernels" / SPC_SPK))
    sp.dafbfs(h)
    out = []
    while sp.daffna():
        d, ic = sp.dafus(sp.dafgs(), 2, 6)
        if ic[0] == -37 and d[1] - d[0] < 1.0:
            out.append((d[0], d[1]))
    sp.dafcls(h)
    return np.array(out)


def rays(uv, rot, fpx, c):
    """Unit pixel rays (Ryugu-fixed) for pixels uv (x right, y down)."""
    d = np.column_stack([(uv[:, 0] - c[0]) / fpx, (uv[:, 1] - c[1]) / fpx, np.ones(len(uv))])
    return (d / np.linalg.norm(d, axis=1)[:, None]) @ rot.T


def _u8(img):
    lo, hi = np.nanpercentile(img, [0.5, 99.5])
    return (255 * np.clip((np.nan_to_num(img, nan=lo) - lo) / (hi - lo), 0, 1)).astype(np.uint8)


def resect(img, ref_img, ref, ref_range, fpx, c, mask_uv=(), seed=0):
    """
    Camera pose of a frame from SIFT matches against a reference frame with an SPC pose: the
    reference pixels become surface points through the reference RANGE backplane (SPC shape,
    SPC pose), then RANSAC EPnP + Levenberg-Marquardt.  mask_uv: pixels to keep out (the object).
    Returns pos, rot, reprojection residuals of the inliers [px], number of inliers.
    """
    import cv2

    cv2.setRNGSeed(seed)
    sift = cv2.SIFT_create(nfeatures=6000)
    k1, d1 = sift.detectAndCompute(_u8(ref_img), None)
    k2, d2 = sift.detectAndCompute(_u8(img), None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    u1 = np.array([k1[m.queryIdx].pt for m in good])
    u2 = np.array([k2[m.trainIdx].pt for m in good])
    from scipy.ndimage import map_coordinates

    rr = map_coordinates(ref_range, [u1[:, 1], u1[:, 0]], order=1, mode="nearest", cval=np.nan)
    ok = np.isfinite(rr)
    for m in mask_uv:  # keep the falling object out of the landmark set
        ok &= np.hypot(*(u2 - m).T) > 30
    X = ref["pos"] + rr[ok, None] * rays(u1[ok], ref["rot"], fpx, c)
    K = np.array([[fpx, 0, c[0]], [0, fpx, c[1]], [0, 0, 1.0]])
    if ok.sum() < 12:
        return None
    ok2, rv, tv, inl = cv2.solvePnPRansac(X, u2[ok], K, None, reprojectionError=2.0, iterationsCount=5000,
                                          confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
    if not ok2 or inl is None or len(inl) < 12:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[inl], u2[ok][inl], K, None, rv, tv)
    Rcb = cv2.Rodrigues(rv)[0]  # body -> camera
    rot, pos = Rcb.T, -Rcb.T @ tv.ravel()
    res = project(X[inl], pos, rot, fpx, c) - u2[ok][inl]
    return pos, rot, res, len(inl)


def poses(event, verbose=True):
    """
    One datum for all frames: the reference frame (EVENTS[event]["ref"]) keeps its SPC solution
    (SPK point segment + SPC CK of that exposure, image-registered); every other W1 frame is
    resected against it (resect: SIFT landmarks placed on the surface by the reference RANGE
    backplane).  Cameras and terrain are then consistent to the resection residual; an error of
    the reference pose moves the whole scene rigidly (harmless for a local field).  Neither the
    LIDAR trajectory (~50 m off SPC here) nor the per-frame SPC kernels (0.3-1.9 m and up to 5 px
    from each other's landmarks, and 3-6 m from their own backplanes) are used for the others.
    """
    sp = furnish(event)
    fr = json.loads((DATA_DIR / event / "frames.json").read_text())
    win = spc_windows(sp)
    out = {}
    for st, cam in fr:
        img, utc = load_frame(event, st, cam)
        et = sp.str2et(utc)
        fpx, c = intrinsics(sp, cam)
        row = dict(stamp=st, cam=cam, utc=utc, et=et, fpx=fpx, c=c.tolist())
        if np.any((win[:, 0] <= et) & (et <= win[:, 1])):  # the SPC solution, for the record / the check
            row.update(spc_pos=state(sp, "HAYABUSA2", et)[:3].tolist(),
                       spc_rot=np.array(sp.pxform(CAM_FRAME[cam], "RYUGU_FIXED", et)).tolist())
        out[st] = row
    ref = out[EVENTS[event]["ref"]]
    ref.update(src="spc", pos=ref["spc_pos"], rot=ref["spc_rot"])
    R = dict(pos=np.array(ref["pos"]), rot=np.array(ref["rot"]))
    ref_img, ref_rng = load_frame(event, ref["stamp"], "w1")[0], load_plane(event, ref["stamp"], "w1", "range")
    for st, row in out.items():
        if "src" in row or row["cam"] != "w1":  # W2: the lander is in one frame only (near field)
            continue
        out_r = resect(load_frame(event, st, "w1")[0], ref_img, R, ref_rng, row["fpx"], np.array(row["c"]))
        if out_r is None:
            print(f"  {st}: resection failed (too few landmarks)")
            continue
        pos, rot, res, n = out_r
        row.update(src=f"resected:{ref['stamp'][9:]}", pos=pos.tolist(), rot=rot.tolist(), n_inl=n,
                   rms=float(np.sqrt(np.mean(res ** 2))))
        if "spc_pos" in row:
            row["d_spc_m"] = float(np.linalg.norm(pos - row["spc_pos"]))
            dr = np.clip((np.trace(rot.T @ np.array(row["spc_rot"])) - 1) / 2, -1, 1)
            row["d_spc_px"] = float(np.arccos(dr) * row["fpx"])
    if verbose:
        for st, r in out.items():
            if "src" not in r:
                continue
            print(f"  {st} {r['cam']} {r['src']:16s} |r| {np.linalg.norm(r['pos']):6.1f} m" +
                  (f"  {r['n_inl']:4d} landmarks, rms {r['rms']:.2f} px" if "rms" in r else "") +
                  (f"; vs own SPC solution {r['d_spc_m']:.2f} m, {r['d_spc_px']:.1f} px" if "d_spc_m" in r else ""))
    return sp, out


def geometry(event):
    """Poses (poses) and the reconstructed lander track projected on every frame (pose-check figure)."""
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(PROJECT_DIR.parent))
    import cylinder_mass_estimation_GLOBAL as G
    import matplotlib.pyplot as plt

    sp, P = poses(event)
    for r in P.values():  # the reconstructed lander track (reference only: it is not used by the fit)
        if "pos" in r and event == "mascot":
            try:
                m = state(sp, "-37700", r["et"])[:3]
                r["ref_uv"] = project(m, np.array(r["pos"]), np.array(r["rot"]), r["fpx"], np.array(r["c"]))[0].tolist()
            except Exception:  # noqa: BLE001 -- before the release
                pass
    (DATA_DIR / event / "camera_geometry.json").write_text(json.dumps(P, indent=1))
    tiles = [r for r in P.values() if r["cam"] == "w1" and "ref_uv" in r]
    if not tiles:  # no released object: the spacecraft itself is the test mass
        return
    ncol = 6
    nrow = math.ceil(len(tiles) / ncol)
    fs = G.FONT_SCALE
    fig, axs = plt.subplots(nrow, ncol, figsize=(12.6, 2.25 * nrow + 0.7), squeeze=False)
    for ax, r in zip(axs.flat, tiles):
        img = load_frame(event, r["stamp"], "w1")[0]
        u = np.array(r["ref_uv"])
        h = 40
        x0, y0 = int(np.clip(u[0] - h, 0, NPX - 2 * h)), int(np.clip(u[1] - h, 0, NPX - 2 * h))
        sub = img[y0:y0 + 2 * h, x0:x0 + 2 * h]
        lo, hi = np.percentile(sub, [0.5, 99.9])
        ax.imshow(sub, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest",
                  extent=(x0 - .5, x0 + 2 * h - .5, y0 + 2 * h - .5, y0 - .5))
        ax.add_patch(plt.Circle(u, 6, fill=False, ec="#56B4E9", lw=1.2))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{r['stamp'][9:11]}:{r['stamp'][11:13]}:{r['stamp'][13:]} ({r['src'].split(':')[0]})",
                     fontsize=8 * fs, pad=2)
    for ax in axs.flat[len(tiles):]:
        ax.axis("off")
    fig.suptitle(f"{EVENTS[event]['obj']}: ONC-W1 cut-outs (80 px) on the reconstructed track (circle)", fontsize=10 * fs)
    fig.tight_layout()
    G._savefig(fig, str(IMG_OUT / f"ryugu_lowalt_{event}_pose.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  figure Images/ryugu_lowalt_{event}_pose.pdf")


# ═══════════════════════════════════════════════════════════════════════════
# measure: the object in every frame
# ═══════════════════════════════════════════════════════════════════════════
SEARCH_PX = 40  # half-width of the search box around the reconstructed track (search only; not used by the fit)
DET_SIGMA, DET_SIGMA2 = 6.0, 4.0  # point-source significance [robust sigma]: confident / inside the gate
GATE_PX = 6.0  # pass 2: radius around the position interpolated from the confident detections


def _psf_fit(img, x, y, h=4):
    """Gaussian + plane fit to the (2h+1)^2 box at the integer peak: centroid, its 1-sigma [px], amplitude, width."""
    from scipy.optimize import least_squares

    yy, xx = np.mgrid[y - h:y + h + 1, x - h:x + h + 1]
    d = img[y - h:y + h + 1, x - h:x + h + 1]

    def f(p):
        return (p[0] + p[1] * (xx - x) + p[2] * (yy - y) + p[3] * np.exp(
            -((xx - p[4]) ** 2 + (yy - p[5]) ** 2) / (2 * p[6] ** 2)) - d).ravel()

    p0 = [np.median(d), 0, 0, d[h, h] - np.median(d), x, y, 0.9]  # signed amplitude: bright or dark
    r = least_squares(f, p0, bounds=([-np.inf] * 4 + [x - 2, y - 2, 0.4], [np.inf] * 4 + [x + 2, y + 2, 3.0]))
    J = r.jac
    s2 = 2 * r.cost / max(d.size - 7, 1)
    cov = np.linalg.pinv(J.T @ J) * s2
    return np.array(r.x[4:6]), np.sqrt(np.diag(cov)[4:6]), r.x[3], r.x[6]


def _peaks(img, center, half, sign=1):
    """Point-source candidates (difference of Gaussians 0.8 / 3 px) in a box: pixel (x, y) and significance
    (sign = -1: dark sources; the lander shows its dark side in some frames)."""
    from scipy import ndimage as ndi

    dog = ndi.gaussian_filter(img, 0.8) - ndi.gaussian_filter(img, 3.0)
    u = np.round(center).astype(int)
    x0, x1 = max(u[0] - half, 6), min(u[0] + half + 1, NPX - 6)
    y0, y1 = max(u[1] - half, 6), min(u[1] + half + 1, NPX - 6)
    box = dog[y0:y1, x0:x1]
    z = sign * (box - np.median(box)) / (1.4826 * np.median(np.abs(box - np.median(box))))
    iy, ix = np.nonzero((z == ndi.maximum_filter(z, 5)) & (z > 3.0))
    return np.column_stack([x0 + ix, y0 + iy]), z[iy, ix]


def measure(event):
    """
    The object (1-3 px, bright, glinting as it tumbles) in every posed W1 frame, in two passes.
    1) Confident detections: the most significant point source (difference of Gaussians) inside
       a SEARCH_PX box around the reconstructed track, at least DET_SIGMA and PSF-like (width < 1.2 px).
    2) Their offsets from the track vary slowly (the two geometries differ by a smooth parallax):
       interpolated in time, they place a GATE_PX box where a weaker (DET_SIGMA2) PSF-like source is accepted.
    Centroids from a Gaussian + plane fit.  The reconstructed track only places the boxes.
    Writes measurements.csv and the detection figure.
    """
    import csv

    P = json.loads((DATA_DIR / event / "camera_geometry.json").read_text())
    fr = [r for _, r in sorted(P.items(), key=lambda kv: kv[1]["et"]) if r["cam"] == "w1" and "ref_uv" in r]
    rows = {}
    for r in fr:  # pass 1
        img = load_frame(event, r["stamp"], "w1")[0]
        pix, z = _peaks(img, r["ref_uv"], SEARCH_PX)
        if len(z) and z.max() >= DET_SIGMA:
            k = int(np.argmax(z))
            c, sc, amp, w = _psf_fit(img, *pix[k])
            if w < 1.2:
                rows[r["stamp"]] = dict(u=c[0], v=c[1], su=sc[0], sv=sc[1], snr=z[k], width=w, pass_=1)
    t1 = np.array([P[k]["et"] for k in rows])
    o1 = np.array([[m["u"] - P[k]["ref_uv"][0], m["v"] - P[k]["ref_uv"][1]] for k, m in rows.items()])
    for r in fr:  # pass 2: bright or dark, inside the gate
        if r["stamp"] in rows:
            continue
        pred = np.array(r["ref_uv"]) + [np.interp(r["et"], t1, o1[:, 0]), np.interp(r["et"], t1, o1[:, 1])]
        img = load_frame(event, r["stamp"], "w1")[0]
        best = None
        for sgn in (1, -1):
            pix, z = _peaks(img, pred, SEARCH_PX, sgn)  # noise statistics over the full box
            ok = (np.hypot(*(pix - pred).T) <= GATE_PX) & (z >= DET_SIGMA2) if len(z) else np.zeros(0, bool)
            if ok.any():
                k = int(np.flatnonzero(ok)[np.argmax(z[ok])])
                if best is None or z[k] > best[1]:
                    best = (pix[k], z[k], sgn)
        if best is not None:
            c, sc, amp, w = _psf_fit(img, *best[0])
            if w < 1.5:  # wider: a shadow edge, not the lander
                rows[r["stamp"]] = dict(u=c[0], v=c[1], su=sc[0], sv=sc[1], snr=best[1] * best[2], width=w, pass_=2)
    out = []
    for r in fr:
        m = rows.get(r["stamp"])
        row = dict(stamp=r["stamp"], utc=r["utc"], et=r["et"], found=int(m is not None))
        if m:
            row.update(m, du_ref=m["u"] - r["ref_uv"][0], dv_ref=m["v"] - r["ref_uv"][1])
            print(f"  {r['stamp']}: ({m['u']:7.2f}, {m['v']:7.2f}) +- ({m['su']:.2f}, {m['sv']:.2f}) px, {m['snr']:5.1f} sigma, "
                  f"width {m['width']:.2f} px, pass {m['pass_']}, from track ({row['du_ref']:+6.1f}, {row['dv_ref']:+6.1f})")
        else:
            print(f"  {r['stamp']}: not found")
        out.append(row)
    keys = ["stamp", "utc", "et", "found", "u", "v", "su", "sv", "snr", "width", "pass_", "du_ref", "dv_ref"]
    with open(DATA_DIR / event / "measurements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)
    fig_detections(event, P, out)


def fig_detections(event, P, rows, h=24):
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(PROJECT_DIR.parent))
    import cylinder_mass_estimation_GLOBAL as G
    import matplotlib.pyplot as plt

    ncol = 6
    nrow = math.ceil(len(rows) / ncol)
    fs = G.FONT_SCALE
    fig, axs = plt.subplots(nrow, ncol, figsize=(12.6, 2.25 * nrow + 0.7), squeeze=False)
    for ax, m in zip(axs.flat, rows):
        r = P[m["stamp"]]
        img = load_frame(event, m["stamp"], "w1")[0]
        u = np.array([m["u"], m["v"]]) if m["found"] else np.array(r["ref_uv"])
        x0, y0 = int(np.clip(round(u[0]) - h, 0, NPX - 2 * h)), int(np.clip(round(u[1]) - h, 0, NPX - 2 * h))
        sub = img[y0:y0 + 2 * h, x0:x0 + 2 * h]
        lo, hi = np.percentile(sub, [0.5, 99.9])
        ax.imshow(sub, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest",
                  extent=(x0 - .5, x0 + 2 * h - .5, y0 + 2 * h - .5, y0 - .5))
        if m["found"]:
            ax.plot([u[0] + 3, u[0] + 7], [u[1], u[1]], color="#F0E442", lw=1.2)
            ax.plot([u[0], u[0]], [u[1] + 3, u[1] + 7], color="#F0E442", lw=1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        lab = (f"{m['snr']:+.0f}" + r"$\sigma$" + ("" if m["pass_"] == 1 else " (gate)")) if m["found"] else "none"
        ax.set_title(f"{m['stamp'][9:11]}:{m['stamp'][11:13]}:{m['stamp'][13:]}  {lab}", fontsize=8 * fs, pad=2)
    for ax in axs.flat[len(rows):]:
        ax.axis("off")
    fig.suptitle(f"{EVENTS[event]['obj']}: detections in ONC-W1 (48-px cut-outs; ticks: fitted centroid)", fontsize=10 * fs)
    fig.tight_layout()
    G._savefig(fig, str(IMG_OUT / f"ryugu_lowalt_{event}_detections.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  figure Images/ryugu_lowalt_{event}_detections.pdf")


# ═══════════════════════════════════════════════════════════════════════════
# information: what the arcs can say about the local field
# ═══════════════════════════════════════════════════════════════════════════
INFO_SIGMA_PX = 0.6  # per-axis image error: centroid (0.05-0.3 px) + resection residual (0.4-0.8 px)


def information(event):
    """
    Linearized information of the free-fall arc on a uniform local gravity vector, before any
    CH machinery: state = [release position (3), release velocity (3), g (3)], g_dot = 0, about
    the reconstructed track (linearization point only).  Scenarios: the measured detections;
    + the release point known; + the shadow of the object on the local terrain plane in every
    frame of the fall (not measured yet: same pixel error assumed).  Prints sigma(g_up) / |g|.
    The image rows of a near-nadir camera do not see the fall direction (depth), which the
    release point does not fix (the vertical release velocity is free); the shadow does.
    """
    import csv

    import ryugu_sci_ejecta_CH as R

    sp = furnish(event)
    ev = EVENTS[event]
    P = json.loads((DATA_DIR / event / "camera_geometry.json").read_text())
    M = [m for m in csv.DictReader(open(DATA_DIR / event / "measurements.csv")) if m["found"] == "1"]
    body = R.Body()
    t0, t1 = sp.str2et(ev["release"]), sp.str2et(ev["contact"])
    det = [P[m["stamp"]] for m in M if t0 <= float(m["et"]) <= t1]
    every = [r for r in P.values() if r["cam"] == "w1" and t0 <= r["et"] <= t1]
    pc = state(sp, "-37700", t1)[:3]  # first contact (reference track)
    up = pc / np.linalg.norm(pc)
    n, _ = body.mean_normal(body.surface_hit(pc + 50 * up, -up)[0], 20.0)
    g0 = np.linalg.norm(body.acc(pc[None])[0])

    def jac(r, X):
        pos, rot, f = np.array(r["pos"]), np.array(r["rot"]), r["fpx"]
        v = (X - pos) @ rot
        return f * np.array([[1 / v[2], 0, -v[0] / v[2] ** 2], [0, 1 / v[2], -v[1] / v[2] ** 2]]) @ rot.T

    def sigma_g(frames, rel=50.0, shadow=False):
        A = []
        for r in frames:
            t = r["et"] - t0
            X = state(sp, "-37700", r["et"])[:3]
            dX = np.hstack([np.eye(3), t * np.eye(3), 0.5 * t * t * np.eye(3)])
            A.append(jac(r, X) @ dX)
            if shadow:
                sun = np.array(sp.spkpos("SUN", r["et"], "RYUGU_FIXED", "NONE", "RYUGU")[0])
                sh = -sun / np.linalg.norm(sun)
                S = X - (n @ (X - pc)) / (n @ sh) * sh
                A.append(jac(r, S) @ (np.eye(3) - np.outer(sh, n) / (n @ sh)) @ dX)
        A = np.vstack(A) / INFO_SIGMA_PX
        C = np.linalg.inv(A.T @ A + np.diag([rel ** -2] * 3 + [0.3 ** -2] * 3 + [1e-3 ** -2] * 3))
        return math.sqrt(up @ C[6:, 6:] @ up) / g0

    print(f"  {event}: fall {ev['release'][11:]} - {ev['contact'][11:]}, {len(det)} detections in {len(every)} frames, "
          f"|g| {g0:.2e} m/s^2, image error {INFO_SIGMA_PX} px; sigma(g_up) / |g|:")
    for lab, fr, kw in (("detections", det, {}), ("detections + release point (1 m)", det, dict(rel=1.0)),
                        ("detections + shadows", every, dict(shadow=True)),
                        ("detections + shadows + release point (1 m)", every, dict(shadow=True, rel=1.0))):
        print(f"    {lab:44s} {100 * sigma_g(fr, **kw):7.0f} %")


# ═══════════════════════════════════════════════════════════════════════════
# arcs: free fall of the SPACECRAFT, image-registered positions, CH-only dynamics
# ═══════════════════════════════════════════════════════════════════════════
SFM_SPK = "hyb2_sfm_pos_20180627_20191109_v20200815.bsp"  # one SfM position per ONC exposure; read, never furnished
ARCS = {  # one camera per arc.  The SfM positions are CAMERA positions (W1 and W2 records differ by their
    # 1.26-m separation on the bus): arc_data moves them to the spacecraft origin with the CK attitude.
    # TD2 ends at the last image before the horn contact: the CK shows the spacecraft starting to turn at
    # 01:06:17.8-18.8 (1-s rate 0.003 -> 0.16-0.24 deg/s), 0.5 s before the next image (01:06:18.37), and the
    # descent halts between 01:06:18.35 and 01:06:20.35 (2 cm instead of 16 cm).  It starts at the first image
    # after the 45-s image gap (01:05:41.8): the two earlier images (01:04:55.8, 01:04:56.8) were taken during an
    # attitude slew and are separated from the rest by a controlled, unobserved interval (a ~4.6 mm/s velocity
    # change); with high process noise there they carry no gravity information, but their +-8 mm vertical
    # residuals inflated the vertical weight from 0.7 to 3.7 mm and biased g_U toward the prior by 2.5 sigma.
    "td2_fall": dict(event="td2", cam="w1", t0="2019-07-11T01:05:40", t1="2019-07-11T01:06:17.5", site=None,
                     what="TD2 final descent after the image gap, 3.6 m to 0.2 m above the contact point, 21 m from the SCI crater"),
    "mascot_coast": dict(event="mascot", cam="w2", t0="2018-10-03T01:56:50", t1="2018-10-03T01:58:20",
                         site=(-25.2, 319.8), what="coast at ~35 m across the MASCOT release",
                         impulse="2018-10-03T01:57:20"),  # MASCOT separation: a known event, impulsive maneuver
    "tdr1a_ascent": dict(event="tm_b", cam="w1", t0="2018-10-25T02:49:10", t1="2018-10-25T02:50:24", site="below",
                         what="ascent after the TD1-R1-A rehearsal (2018-10-25), 73 m to 109 m"),
    # 10-25 ascent: only its dense 72 s.  Extended to 538 s (images at 138, 338, 538 s): with process noise
    # only in the turning batches the 138-s image misses the ballistic continuation by 11 cm (an unseen
    # velocity change at 72-138 s); with process noise over the image gaps too, the three images are
    # decoupled and add nothing (the apparent sigma gain, 0.28 -> 0.25, came from their ~0 residuals
    # diluting the RMS weights).  The 2018-10-15 ascent is not used: thrust inside its dense 72 s
    # (constant-density field missed by chi2/N 14; model-free g_U -17.9 vs -10.1).
}
SRIF_ITERS, SRIF_TOL = 60, 1e-2  # iterations; stop when every data weight changes by < SRIF_TOL (relative)
SRIF_FLOOR = 5e-4  # [m] data-weight floor.  Plain prefit-RMS weighting let TD2's U weight slide to any floor
#   (2.9 -> 1 mm in 48 iterations, the CH field absorbing the data): hence the Helmert DOF correction in srif
SLEW_RATE = 0.1  # [deg/s] turning = inertial rotation rate above this over a 5-s window (a slew; small rate
#   changes are left alone: reaction-wheel torques move no mass center, and flagging them let the process
#   noise absorb the whole MASCOT / TD2 arcs)
STOCH_HIGH = 3e-4  # [m/s^2] process noise in the turning / unobserved batches
ARC_GAP_MAX = 40.0  # [s] batches inside an image gap longer than this are unobserved: STOCH_HIGH
ARC_SIG_R0, ARC_SIG_V0 = 1.0, 0.3  # local-state prior around the first position / the mean velocity [m, m/s]
ARC_SIG_DV = 5e-3  # prior on an impulsive maneuver [m/s] (MASCOT release recoil ~0.8 mm/s)
ARC_SIG_TIMP = 2.0  # prior on the maneuver epoch [s] around the published time; estimated if ARC_EST_TIMP
ARC_EST_TIMP = True
# MONTE-style batch stochastic accelerations (replace the constant empirical acceleration): batch length [s],
# a priori sigma per component [m/s^2] (~1 % of g: SRP / thermal / outgassing / RCS leakage), Gauss-Markov
# time constant [s] (0: white).  Sweep (2026-12-09): up to 3e-6 they change nothing on tdr1a (chi2/N 1.20-1.23,
# sigma(g_U)/prior 0.47-0.50); large enough to absorb a discrete kick (3e-5 to 1e-4) they absorb gravity too
# (sigma ratio 0.81-0.99).  Known discrete events stay impulsive maneuvers (as in MONTE).
ARC_STOCH = (10.0, 1e-6, 0.0)  # (batch length [s], nominal sigma [m/s^2], Gauss-Markov tau [s], 0 = white)
SCI_POSTERIOR = PROJECT_DIR / "data" / "ryugu_sci" / "fit" / "srif_caseB.npz"
FIT_DIR = DATA_DIR / "fit"  # one npz per estimated arc fit (arcs) -> OD report (report)
TAB_DIR = PROJECT_DIR / "tables"  # z ~ N(xi, cov) from the ejecta


def sfm_records():
    """Epochs [ET] and positions [m, RYUGU_FIXED] of the SfM SPK (one type-9 segment, one record per exposure)."""
    import spiceypy as sp

    h = sp.dafopr(str(DATA_DIR / "kernels" / SFM_SPK))
    sp.dafbfs(h)
    sp.daffna()
    d, ic = sp.dafus(sp.dafgs(), 2, 6)
    assert ic[3] == 9 and ic[2] == 2162173, "expected one type-9 segment in RYUGU_FIXED"
    a0, a1 = int(ic[4]), int(ic[5])
    n = int(sp.dafgda(h, a1 - 1, a1)[1])
    ep = np.array(sp.dafgda(h, a0 + 6 * n, a0 + 7 * n - 1))
    X = np.array(sp.dafgda(h, a0, a0 + 6 * n - 1)).reshape(n, 6)[:, :3] * 1e3
    sp.dafcls(h)
    return ep, X


def _camera_labels(sp, ep):
    """ONC camera of every SfM record: the frame whose (truncated) time stamp precedes it by < 1.5 s,
    the latest one if several, from the DARTS listings of the days involved."""
    import re

    lab = np.full(len(ep), "", dtype=object)
    for day in sorted({sp.et2utc(e, "ISOC", 0)[:10].replace("-", "") for e in ep}):
        st = [(sp.str2et(utc_of(f"{day}_{m.group(1)}")), m.group(2))
              for n in _listing(f"{ONC}/data_calibrated/proximity/{day}/")
              if (m := re.match(rf"hyb2_onc_{day}_(\d{{6}})_(w1|w2|t)\w*_l2c\.fit", n))]
        if not st:
            continue
        te = np.array([a for a, _ in st])
        for i, e in enumerate(ep):
            d = e - te
            k = np.flatnonzero((d >= 0) & (d < 1.5))
            if len(k):
                lab[i] = st[k[np.argmin(d[k])]][1]
    return lab


def site_latlon(x):
    import ryugu_sci_ejecta_CH as R

    return R.unit_to_latlon(np.asarray(x, float))


def arc_data(name):
    """SfM positions of the arc's camera only, moved from the camera to the spacecraft origin (name: ARCS key or dict)."""
    a = ARCS[name] if isinstance(name, str) else name
    sp = furnish(a["event"])
    for f in (SFM_SPK, "hyb2_struct_v01.bsp"):
        if not (DATA_DIR / "kernels" / f).exists():
            _get(f"{NAIF}/spk/{f}", DATA_DIR / "kernels" / f)
    ep, X = sfm_records()
    m = np.flatnonzero((ep >= sp.str2et(a["t0"])) & (ep <= sp.str2et(a["t1"])))
    m = m[_camera_labels(sp, ep[m]) == a["cam"]]
    lever = np.array([np.array(sp.spkpos(CAM_FRAME[a["cam"]], e, "RYUGU_FIXED", "NONE", "HAYABUSA2")[0]) * 1e3
                      for e in ep[m]])  # camera - spacecraft origin, body frame (CK attitude)
    return sp, ep[m], X[m] - lever


def _stoch_bounds(T, dt):
    """Batch boundaries [s from the epoch]: fixed length dt from the epoch, the last one cut at T."""
    return np.r_[np.arange(0.0, T - 1e-9, dt), T]


def _slew_batches(sp, et0, b, step=5.0):
    """
    Batches during which the spacecraft slews: CK inertial rotation rate over `step`-s windows above SLEW_RATE.
    The windows are clipped to the arc [b[0], b[-1]]: attitude motion before the first or after the last image
    (e.g. the turn at the TD2 horn contact) does not flag a batch.
    """
    ts = np.unique(np.r_[np.arange(b[0], b[-1], step), b[-1]])
    R = [np.array(sp.pxform("HAYABUSA2_SC_BUS_PRIME", "J2000", et0 + u)) for u in ts]
    w = np.degrees([np.arccos(np.clip((np.trace(R[i].T @ R[i + 1]) - 1) / 2, -1, 1)) for i in range(len(R) - 1)]) / np.diff(ts)
    fast = [(ts[i], ts[i + 1]) for i in np.flatnonzero(w > SLEW_RATE)]
    return np.array([any(u0 < b[k + 1] and u1 > b[k] for u0, u1 in fast) for k in range(len(b) - 1)], bool)


COMP = ("R", "T", "N")  # analysis frame of every arc: RTN of its trajectory (see _rtn_axes)
COMP_NAMES = ("Radial", "Transverse", "Normal")


def _rtn_axes(t, X):
    """
    Analysis frame of an arc: radial / transverse / normal (RTN) of its body-fixed trajectory at the middle of the
    arc, held fixed over the arc.  r, v from a quadratic fit of the positions X(t) (body frame, about Ryugu's
    center) at the mid time: R = r/|r|, N = r x v/|r x v|, T = N x R.  Velocity relative to the rotating body
    (the motion over the surface); columns R, T, N in the body frame.
    """
    tm = 0.5 * (t[0] + t[-1])
    c = np.polyfit(t - tm, X, 2)
    r, v = c[2], c[1]
    R_ = r / np.linalg.norm(r)
    N_ = np.cross(r, v)
    N_ /= np.linalg.norm(N_)
    return np.column_stack([R_, np.cross(N_, R_), N_])


def _axes(site):
    """Analysis axes of the current arc (RTN, set by the caller as site.axes); the site ENU axes otherwise."""
    return getattr(site, "axes", site.enu.E)


def _propagate_od(site, x, z, times, b, n_imp=0, t_imp=None, vel=False):
    """
    Trajectory of one arc and its variational partials, as in JPL's ODP / MONTE.  Rotating body frame:
        r'' = g_CH(r; c) + E a_k - 2 w x v - w x (w x r),   t in batch k,
    with piecewise-constant stochastic accelerations a_k (ENU) IN the dynamics and an impulsive maneuver dv
    (ENU) at t_imp.  The integration stops at every batch boundary (the forcing jumps) and at t_imp, where
        v+ = v- + E dv,   d y+/d dv = [0; E],   d y+/d t_imp = f(y-) - f(y+) = [-E dv; 2 W E dv]
    (position is continuous, so gravity and centrifugal terms cancel; Coriolis does not), and restarts.  The
    other partials pass the maneuver unchanged (dv is fixed in the body-fixed ENU frame), then all follow the
    variational equations, so that exactly
        d y(t)/d dv = Phi(t, t_imp) [0; E],   d y(t)/d a_k = int_{b_k}^{min(t, b_k+1)} Phi(t, s) [0; E] ds.
    x = [r0 offset (ENU 3), v0 (ENU 3), dv (ENU 3) if n_imp >= 3, t_imp [s] if n_imp == 4, a_1..a_K (ENU 3K)],
    z: CH prior directions.  Returns body-frame positions at `times` and d pos / d [x, z] (N, 3, n); with
    vel=True also the velocities and their partials.
    """
    from scipy.integrate import solve_ivp

    z = np.asarray(z, float)
    E, W, nz = _axes(site), site.W, len(z)
    c, Qz = site.coef(z), site.Q[:, :nz]
    K = max(len(b) - 1, 0)
    ia = 6 + n_imp
    nl = ia + 3 * K
    n = nl + nz
    a = x[ia:nl].reshape(K, 3) @ E.T if K else np.zeros((1, 3))  # body frame
    dv = E @ x[6:9] if n_imp else np.zeros(3)
    if n_imp == 4:
        t_imp = float(x[9])

    def rhs(t, y, k):
        r, v = y[:3], y[3:6]
        _, G, H = site.ch.eval(r, hess=True)
        S = y[6:].reshape(6, n)
        dadp = np.zeros((3, n))
        if K:
            dadp[:, ia + 3 * k:ia + 3 * k + 3] = E
        dadp[:, nl:] = G[0] @ Qz
        dS = np.vstack([S[3:], (H[0] @ c - W @ W) @ S[:3] - 2 * W @ S[3:] + dadp])
        return np.r_[v, G[0] @ c + a[k] - 2 * W @ v - W @ (W @ r), dS.ravel()]

    tt = np.asarray(times, float)
    tu = np.unique(tt)
    T = tu[-1]
    imp = bool(n_imp) and t_imp is not None and 0.0 < t_imp < T
    cut = [s for s in (list(b[1:-1]) if K else []) + ([t_imp] if imp else []) if 0.0 < s < T]
    edges = np.unique(np.r_[0.0, cut, T])
    S0 = np.zeros((6, n))
    S0[:3, :3], S0[3:, 3:6] = E, E
    y = np.r_[site.r0 + E @ x[:3], E @ x[3:6], S0.ravel()]
    atol = np.r_[np.full(3, 1e-5), np.full(3, 1e-9), np.full(6 * n, 1e-6)]
    Y = np.empty((len(y), len(tu)))
    for ta, tb in zip(edges[:-1], edges[1:]):
        if imp and abs(ta - t_imp) < 1e-9:  # impulsive maneuver: stop, jump, restart
            S = y[6:].reshape(6, n).copy()
            S[3:, 6:9] += E
            if n_imp == 4:
                S[:3, 9] -= dv
                S[3:, 9] += 2 * W @ dv
            y = np.r_[y[:3], y[3:6] + dv, S.ravel()]
        k = int(np.clip(np.searchsorted(b, ta + 1e-9, side="right") - 1, 0, K - 1)) if K else 0
        m = (tu > ta) & (tu <= tb) if ta > 0.0 else (tu <= tb)
        tev = np.unique(np.r_[tu[m], tb])
        sol = solve_ivp(rhs, (ta, tb), y, method="DOP853", rtol=1e-10, atol=atol, t_eval=tev, args=(k,))
        Y[:, m] = sol.y[:, np.searchsorted(tev, tu[m])]
        y = sol.y[:, -1]
    Y = Y[:, np.searchsorted(tu, tt)]
    S = Y[6:].T.reshape(len(tt), 6, n)
    return (Y[:3].T, S[:, :3]) if not vel else (Y[:3].T, S[:, :3], Y[3:6].T, S[:, 3:])


def _t_imp(F):
    """Maneuver epoch of a saved fit [s from the epoch]: the estimate if estimated, else the fixed value, or None."""
    if int(F["ni"]) == 4:
        return float(F["p"][9])
    return float(F["ti"]) if np.isfinite(float(F["ti"])) else None


def srif(site, t, X, z_mean, z_cov, t_imp=None, stoch=None, high=None, weights=None):
    """
    Batch-sequential square-root information filter of one arc with process noise (Bierman 1977), the
    formulation of JPL's ODP and MONTE, iterated about the reference trajectory.
    State: [epoch position (ENU 3), epoch velocity (ENU 3), impulsive maneuver dv (ENU 3) and its epoch t_imp [s]
    (if t_imp; epoch estimated when ARC_EST_TIMP), batch stochastic accelerations a_k (ENU 3 per batch of
    stoch = (dt, sigma, tau)), z (CH prior directions)].
    Reference trajectory and partials: _propagate_od (stochastic accelerations and maneuver in the dynamics,
    variational equations, integration stopped at the batch boundaries and at the maneuver).
    Process noise, first-order Gauss-Markov per component:
        a_1 ~ N(0, s_1^2),   a_{k+1} = m a_k + w_k,   m = exp(-dt / tau) (0: white),   w_k ~ N(0, (1 - m^2) s_{k+1}^2),
    s_k = sigma, or STOCH_HIGH in the `high` batches.
    Each iteration, a forward pass over the batches: measurement update of the batch's data by Householder
    triangularization of [R z; H y]; filtered estimate a_k|k; time update by appending the process-noise rows of
    a_{k+1} (augmented-state form: past a_k stay in the array, so the final array is the smoothed solution,
    identical to Bierman's square-root information smoother for this linear system).  Data weights: per ENU
    component, the prefit RMS of the iteration with the Helmert degrees-of-freedom correction (leverages of the
    previous iteration), floor SRIF_FLOOR; stop when the weights settle (SRIF_TOL).
    high: boolean per batch -> STOCH_HIGH.  weights: None (the rule above), "plain" (prefit RMS without the
    correction; sensitivity test only), or a fixed ENU triple [m] (iterate until the step is < 1e-4 sigma_ap).
    """
    from scipy.linalg import block_diag, solve_triangular

    E = _axes(site)
    site.r0 = X[0].copy()
    tt = t - t[0]
    ni = (4 if ARC_EST_TIMP else 3) if t_imp is not None else 0
    b = _stoch_bounds(tt[-1], stoch[0]) if stoch else np.zeros(1)
    K = len(b) - 1 if stoch else 0
    names = [(f"r_{c}", "m", 1.0) for c in COMP] + [(f"v_{c}", "mm/s", 1e3) for c in COMP]
    names += ([(f"dv_{c}", "mm/s", 1e3) for c in COMP] + [("t_imp", "s", 1.0)])[:ni]
    names += [(f"a_{c},{k + 1}", "nm/s^2", 1e9) for k in range(K) for c in COMP]
    sk = np.full(K, stoch[1] if stoch else 0.0)
    if K and high is not None:
        sk[high] = STOCH_HIGH
    D = np.repeat(sk, 3)
    mgm = math.exp(-stoch[0] / stoch[2]) if stoch and stoch[2] > 0 else 0.0
    ximp = np.r_[np.zeros(3), [t_imp]][:ni] if ni else np.zeros(0)
    simp = np.r_[np.full(3, ARC_SIG_DV), ARC_SIG_TIMP][:ni] if ni else np.zeros(0)
    xl = np.r_[np.zeros(3), E.T @ np.polyfit(tt, X, 1)[0], ximp, np.zeros(3 * K)]  # a priori: first position, mean velocity
    sx = np.r_[np.full(3, ARC_SIG_R0), np.full(3, ARC_SIG_V0), simp, D]
    nl, nz = len(xl), len(z_mean)
    n, ng = nl + nz, 6 + ni
    xap = np.r_[xl, z_mean]
    s_ap = np.r_[sx, np.sqrt(np.diag(z_cov))]
    perm = np.r_[np.arange(ng), np.arange(nl, n), np.arange(ng, nl)]  # array order: epoch/maneuver, z, a_1..a_K
    n0 = ng + nz
    Rg = block_diag(np.diag(1.0 / sx[:ng]), np.linalg.cholesky(np.linalg.inv(z_cov)).T)
    kin = np.clip(np.searchsorted(b, tt, side="right") - 1, 0, max(K - 1, 0))  # batch of each datum
    N = len(t)

    def model(x):
        pos, Sr = _propagate_od(site, x[:nl], x[nl:], tt, b, ni, t_imp)
        return (X - pos) @ E, np.einsum("ji,njk->nik", E, Sr)  # RTN residual, RTN partials

    def pn_rows(k, xq):
        """Process-noise (a priori) rows of a_k, array order, correction form."""
        A = np.zeros((3, n + 1))
        j = n0 + 3 * k
        if k == 0:
            A[:, j:j + 3] = np.eye(3) / sk[0]
            A[:, n] = -xq[j:j + 3] / sk[0]
        else:
            sq = math.sqrt(1.0 - mgm ** 2) * sk[k]
            A[:, j - 3:j] = -mgm * np.eye(3) / sq
            A[:, j:j + 3] = np.eye(3) / sq
            A[:, n] = -(xq[j:j + 3] - mgm * xq[j - 3:j]) / sq
        return A

    def forward(x, r, H, w):
        xq, Hq, rq = x[perm], (H / w[None, :, None])[:, :, perm], r / w
        A = np.hstack([Rg, np.zeros((n0, n - n0)), (Rg @ (xap[perm][:n0] - xq[:n0]))[:, None]])
        af, saf = np.zeros((K, 3)), np.zeros((K, 3))
        if K:
            A = np.vstack([A, pn_rows(0, xq)])
        for k in range(max(K, 1)):
            sel = kin == k  # measurement update: this batch's data
            A = np.linalg.qr(np.vstack([A, np.hstack([Hq[sel].reshape(-1, n), rq[sel].reshape(-1, 1)])]), mode="r")
            if K:
                na = n0 + 3 * (k + 1)  # parameters introduced so far: the leading block is their information
                Rk = A[:na, :na]
                dk = solve_triangular(Rk, A[:na, n])
                Rik = solve_triangular(Rk, np.eye(na))[na - 3:]
                af[k], saf[k] = xq[na - 3:na] + dk[na - 3:], np.sqrt((Rik ** 2).sum(1))
                if k < K - 1:  # time update: process noise of the next batch
                    A = np.vstack([A, pn_rows(k + 1, xq)])
        return A, af, saf

    x, pre, hist, w_old, lev = xap.copy(), None, [], None, np.zeros(3)
    for it in range(SRIF_ITERS):
        r, H = model(x)
        pre = r if pre is None else pre
        # data weight = prefit RMS of this iteration, corrected for the degrees of freedom the fit used
        # (Helmert: sum r^2 / (N - sum of leverages)); otherwise a flexible model tightens its own weights
        if weights is None or isinstance(weights, str):
            w = np.maximum(np.sqrt((r ** 2).sum(0) / np.maximum(N - (lev if weights is None else 0.0), 1.0)), SRIF_FLOOR)
        else:
            w = np.asarray(weights, float)
        A, af, saf = forward(x, r, H, w)
        R = A[:n, :n]
        Ri = solve_triangular(R, np.eye(n))
        dq = Ri @ A[:n, n]
        Lv = (H / w[None, :, None])[:, :, perm].reshape(-1, n) @ Ri
        lev = (Lv ** 2).sum(1).reshape(N, 3).sum(0)  # leverage (hat-matrix trace) per component
        dx = np.empty(n)
        dx[perm] = dq
        x = x + dx
        hist.append([it, *(1e3 * w), float(np.abs(dx / s_ap).max())])
        if weights is not None and not isinstance(weights, str):
            if hist[-1][-1] < 1e-4:
                break
        elif w_old is not None and np.all(np.abs(w - w_old) < SRIF_TOL * w_old):
            break
        w_old = w
    C = np.empty((n, n))
    C[np.ix_(perm, perm)] = Ri @ Ri.T
    post = model(x)[0]
    return dict(p=x, C=C, pre=pre, post=post, sig=w, nl=nl, ni=ni, b=b, names=names,
                xp=xl, sx=sx, hist=np.array(hist), sx_stoch=D, af=af, saf=saf)


def arcs(event=None):
    """SRIF of every arc in ARCS (event selects one): CH prior N(0, I); in the SCI cylinder also the ejecta posterior."""
    import ryugu_sci_ejecta_srif as S

    FIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, a in ARCS.items():
        if event and a["event"] != event:
            continue
        sp, t, X = arc_data(name)
        if a["site"] == "below":  # cylinder axis under the first position
            site = S.Site(*[float(v[0]) for v in site_latlon(X[0])])
        else:
            site = S.Site() if a["site"] is None else S.Site(*a["site"])
        site.axes = _rtn_axes(t, X)
        nz, E = site.Q.shape[1], site.axes
        ti = sp.str2et(a["impulse"]) - t[0] if a.get("impulse") else None
        b = _stoch_bounds(t[-1] - t[0], ARC_STOCH[0])
        tt = t - t[0]
        high = _slew_batches(sp, t[0], b)  # the spacecraft turns
        for i in np.flatnonzero(np.diff(tt) > ARC_GAP_MAX):  # long image gaps: unobserved
            high |= (b[:-1] >= tt[i] - 1e-9) & (b[1:] <= tt[i + 1] + 1e-9)
        u = X / np.linalg.norm(X, axis=1)[:, None]
        h = np.array([np.linalg.norm(x) - np.linalg.norm(site.body.surface_hit(3 * site.body.RB * ui, -ui)[0])
                      for x, ui in zip(X, u)])
        mid = X[np.argmin(np.abs(t - t.mean()))]
        G0 = site.ch.eval(mid[None])[1][0]
        print(f"\n{name}: {a['what']}\n  {len(t)} {a['cam'].upper()} positions over {t[-1] - t[0]:.1f} s, altitude "
              f"{h.min():.1f}-{h.max():.1f} m; {len(b) - 1} stochastic batches ({high.sum()} high)")
        cases = [("arc alone", np.zeros(nz), np.eye(nz))]
        if a["site"] is None and SCI_POSTERIOR.exists():
            d = np.load(SCI_POSTERIOR)
            k = int(d["nz"])
            cases.append(("ejecta + arc", d["xi"][:k], d["cov_xi"][:k, :k]))
        for lab, zm, Pm in cases:
            F = srif(site, t, X, zm, Pm, t_imp=ti, stoch=ARC_STOCH, high=high)
            nl = F["nl"]
            g = E.T @ G0 @ (site.c_nom + site.Q[:, :nz] @ F["p"][nl:])
            Jg = E.T @ G0 @ site.Q[:, :nz]
            sg = np.sqrt(np.diag(Jg @ F["C"][nl:, nl:] @ Jg.T))
            print(f"  {lab:12s} {len(F['hist'])} iterations, weights (R/T/N) {np.round(1e3 * F['sig'], 2)} mm, "
                  f"postfit RMS {np.round(1e3 * np.sqrt((F['post'] ** 2).mean(0)), 2)} mm; "
                  f"g (RTN) {np.round(1e5 * g, 2)} +- {np.round(1e5 * sg, 2)} e-5 m/s^2")
            np.savez(FIT_DIR / f"{name}__{lab.replace(' ', '_').replace('+', 'and')}.npz",
                     name=name, case=lab, what=a["what"], cam=a["cam"], t=t, X=X, h=h, zm=zm, Pm=Pm, nz=nz, E=E, Eg=site.enu.E,
                     O=site.enu.O, lat=site.lat, lon=site.lon, ti=np.nan if ti is None else ti, mid=mid, Jg=Jg,
                     g_nom=E.T @ G0 @ site.c_nom, h_gm=site.h_gm[:nz], Q=site.Q[:, :nz], c_nom=site.c_nom,
                     ch_m=site.ch.m, ch_keep=site.ch.keep, utc0=sp.et2utc(t[0], "ISOC", 3), stoch=np.array(ARC_STOCH),
                     high=high, **{k: (np.array(["|".join(map(str, n)) for n in v]) if k == "names" else v)
                                   for k, v in F.items()})


def scan(event=None, r_max=1400.0, span=150.0, n_min=6):
    """
    Every free-fall candidate in the SfM archive: records below r_max [m], labelled with their camera
    (the ONC frame whose truncated time stamp precedes the record by < 1.5 s, from the DARTS
    listings), windows of >= n_min records of ONE camera within `span` s, a quadratic per axis;
    a window is ballistic when its residual is mm-level and its acceleration matches the
    constant-density field + rotating-frame terms.  Prints every window.
    """
    import re

    import ryugu_sci_ejecta_CH as R

    sp = furnish("mascot")
    ep, X = sfm_records()
    body = R.Body()
    W = np.array([0.0, 0.0, R.OMEGA[2]])
    low = np.flatnonzero(np.linalg.norm(X, axis=1) < r_max)
    cam = np.full(len(ep), "", dtype=object)
    for day in sorted({sp.et2utc(e, "ISOC", 0)[:10].replace("-", "") for e in ep[low]}):
        names = _listing(f"{ONC}/data_calibrated/proximity/{day}/")
        st = [(sp.str2et(utc_of(f"{day}_{m.group(1)}")), m.group(2)) for n in names
              if (m := re.match(rf"hyb2_onc_{day}_(\d{{6}})_(w1|w2|t)\w*_l2c\.fit", n))]
        if not st:
            continue
        te = np.array([a for a, _ in st])
        for i in low:
            k = np.flatnonzero((ep[i] - te >= 0) & (ep[i] - te < 1.5))
            if len(k):
                cam[i] = st[k[0]][1]
    print(f"  {len(low)} SfM records below |r| {r_max:.0f} m; windows of >= {n_min} same-camera records in {span:.0f} s:")
    for c in ("w1", "w2", "t"):
        idx = low[cam[low] == c]
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and ep[idx[j + 1]] - ep[idx[i]] < span:
                j += 1
            w = idx[i:j + 1]
            if len(w) >= n_min:
                tt = ep[w] - ep[w].mean()
                A = np.column_stack([np.ones_like(tt), tt, tt * tt])
                cf, *_ = np.linalg.lstsq(A, X[w], rcond=None)
                rms = np.sqrt(((X[w] - A @ cf) ** 2).mean())
                g = body.acc(cf[0][None])[0] - 2 * np.cross(W, cf[1]) - np.cross(W, np.cross(W, cf[0]))
                dev = np.linalg.norm(2 * cf[2] - g) / np.linalg.norm(g)
                flag = "BALLISTIC" if rms < 0.01 and dev < 0.3 else ""
                print(f"    {sp.et2utc(ep[w[0]], 'ISOC', 0)} {c.upper():2s} n {len(w):2d} over {tt[-1] - tt[0]:4.0f} s, "
                      f"|r| {np.linalg.norm(cf[0]):6.1f} m: rms {1e3 * rms:7.1f} mm, |a - g|/|g| {dev:6.2f} {flag}")
            i = j + 1


# ═══════════════════════════════════════════════════════════════════════════
# report: OD-style tables and figures of the estimated arc fits (FIT_DIR)
# ═══════════════════════════════════════════════════════════════════════════
CH_INFORMED_LOWALT = 0.99  # a CH prior direction is listed individually when sigma_post / sigma_prior < this


def _od_parameters(F):
    """
    Parameter list of one fit: (symbol, unit, a priori, sigma_ap, estimate, sigma_post, kind) with
    kind in {local, ch (prior directions z_k), coef (physical A_mn / B_mn), derived}, the joint covariance
    of all listed rows (coef / derived are linear in z, so exactly propagated) and
    the index of each listed parameter.  Epoch = first image; position relative to the site, in the arc RTN frame.
    """
    import ryugu_sci_ejecta_srif as S

    p, C, xp, sx, nl = F["p"], F["C"], F["xp"], F["sx"], int(F["nl"])
    E, O = F["E"], F["O"]
    q0 = E.T @ (F["X"][0] - O)
    rows, idx = [], []
    sd = np.sqrt(np.diag(C))
    for i, nm in enumerate(F["names"]):
        sym, unit, k = nm.split("|")
        k, off = float(k), (q0[i] if i < 3 else 0.0)
        rows.append((sym, unit, off + k * xp[i], k * sx[i], off + k * p[i], k * sd[i], "stoch" if sym.startswith("a_") else "local"))
        idx.append(i)
    zm, Pm = F["zm"], F["Pm"]
    s_ap = np.sqrt(np.diag(Pm))
    ratio = sd[nl:] / s_ap
    for k in np.flatnonzero(ratio < CH_INFORMED_LOWALT):
        rows.append((f"z_{k + 1}", "-", zm[k], s_ap[k], p[nl + k], sd[nl + k], "ch"))
        idx.append(nl + k)
    # physical CH coefficients c = c_nom + Q z: the most informed one (sigma_post / sigma_prior) of each
    # degree m.  Within a degree the orders n are nearly collinear (alpha = 5): correlations of +-1 there
    Q, c_nom = F["Q"], F["c_nom"]
    nm, nn = S.CH_MODES
    keep = F["ch_keep"]
    m_all = np.repeat(F["ch_m"], 2)[keep]
    n_all = np.repeat(np.tile(np.arange(1, nn + 1), nm), 2)[keep]
    trig = np.tile([0, 1], len(F["ch_m"]))[keep]
    s_cp = np.sqrt(np.einsum("ik,kl,il->i", Q, C[nl:, nl:], Q))
    s_ca = np.sqrt(np.einsum("ik,kl,il->i", Q, Pm, Q))
    rc = s_cp / s_ca
    top = np.array([np.flatnonzero(m_all == m)[np.argmin(rc[m_all == m])] for m in np.unique(m_all)])
    for j in top:
        sym = f"{'AB'[trig[j]]}_{m_all[j]},{n_all[j]}"
        rows.append((sym, "m^2/s^2", c_nom[j] + Q[j] @ zm, s_ca[j], c_nom[j] + Q[j] @ p[nl:], s_cp[j], "coef"))
    # derived: gravity at the reference point (RTN) and GM, linear in z
    D = np.zeros((len(top) + 4, len(p)))
    D[:len(top), nl:] = Q[top]
    D[len(top):len(top) + 3, nl:] = F["Jg"]
    D[-1, nl:] = S.GM_SIGMA * F["h_gm"]
    floor = max(1.0 - F["h_gm"] @ F["h_gm"], 0.0)
    val = np.r_[F["g_nom"] + F["Jg"] @ p[nl:], S.GM0 + S.GM_SIGMA * F["h_gm"] @ p[nl:]]
    val0 = np.r_[F["g_nom"] + F["Jg"] @ zm, S.GM0 + S.GM_SIGMA * F["h_gm"] @ zm]
    Dz = D[len(top):, nl:]
    c_post, c_ap = Dz @ C[nl:, nl:] @ Dz.T, Dz @ Pm @ Dz.T
    c_post[3, 3] += S.GM_SIGMA ** 2 * floor
    c_ap[3, 3] += S.GM_SIGMA ** 2 * floor
    for j, (sym, unit, k) in enumerate(tuple((f"g_{c}", "1e-5 m/s^2", 1e5) for c in COMP) + (("GM", "m^3/s^2", 1.0),)):
        rows.append((sym, unit, k * val0[j], k * math.sqrt(c_ap[j, j]), k * val[j], k * math.sqrt(c_post[j, j]), "derived"))
    sel = np.array(idx)
    J = np.vstack([np.eye(len(p))[sel], D])
    cov = J @ C @ J.T
    cov[-1, -1] += S.GM_SIGMA ** 2 * floor
    return rows, cov, ratio


def _sci(v, tex=False, d=3):
    """Scientific notation, plain or LaTeX."""
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    return f"${v / 10 ** e:.{d}f}\\times10^{{{e}}}$" if tex else f"{v:.{d}e}"


def _fmt(v, s):
    """Value and sigma with the sigma's two significant digits."""
    if s <= 0 or not np.isfinite(s):
        return f"{v:.4g}", "0"
    d = max(0, 1 - int(math.floor(math.log10(abs(s)))))
    a = f"{v:.{d}f}"
    return (a[1:] if a.startswith("-") and float(a) == 0 else a), f"{s:.{d}f}"


def _measurement_summary(F):
    pe, qe = 1e3 * F["pre"], 1e3 * F["post"]  # RTN [mm]
    return dict(n=len(F["t"]), nobs=3 * len(F["t"]), span=F["t"][-1] - F["t"][0], h=(F["h"].min(), F["h"].max()),
                sig=1e3 * F["sig"], pre_rms=np.sqrt((pe ** 2).mean(0)), pre_mu=pe.mean(0),
                post_rms=np.sqrt((qe ** 2).mean(0)), post_mu=qe.mean(0),
                chi2=float(((F["post"] / F["sig"]) ** 2).sum() / F["post"].size), iters=len(F["hist"]))


def report(event=None):
    """
    OD report of every estimated arc fit in FIT_DIR: state-vector table (a priori, estimate, formal
    sigma, posterior / prior, normalized shift), measurement and residual summary, convergence
    history; LaTeX tables (tables/ryugu_lowalt_od.tex) and figures (residuals, correlations, CH
    coefficients).
    """
    fits = [{k: (v.item() if v.ndim == 0 else v) for k, v in np.load(f, allow_pickle=True).items()}
            for f in sorted(FIT_DIR.glob("*.npz"))]
    order = {n: i for i, n in enumerate(ARCS)}
    fits.sort(key=lambda F: (order.get(str(F["name"]), 99), str(F["case"])))
    tex = [r"% generated by ryugu_lowalt_CH.py report", r"% requires \usepackage{booktabs}"]
    st = tuple(fits[0]["stoch"]) if fits else ARC_STOCH
    setup = [("Filter", "Batch-sequential SRIF with process noise (Bierman; ODP / MONTE formulation): Householder measurement "
                        "updates per stochastic batch, process-noise time updates, smoothed solution, iterated about the "
                        "reference trajectory; data = image-registered spacecraft positions (SfM, "
                        "camera lever arm removed), residuals in the radial / transverse / normal (RTN) frame of each arc; weight of each component "
                        f"= its prefit RMS, d.o.f. corrected (Helmert), floor {1e3 * SRIF_FLOOR:.1f} mm"),
             ("Gravity", "Cylindrical harmonics only, $(12,12)$, $\\alpha = 5$, $R = 430$ m, $H = 540$ m, base 1 m below "
                         "the site, coefficients $c = c_{\\rm nom} + Q z$ (a priori: constant-density shape model); rotating "
                         "frame (Coriolis, centrifugal), spin from the PCK"),
             ("Non-gravitational", f"Batch stochastic accelerations, {st[0]:.0f}-s batches, white, $\\sigma = "
                                   f"{1e6 * st[1]:.0f}\\times10^{{-6}}$ m/s$^2$ (${1e4 * STOCH_HIGH:.0f}\\times10^{{-4}}$ "
                                   f"while slewing $>${SLEW_RATE} deg/s or unobserved $>${ARC_GAP_MAX:.0f} s), in the dynamics, "
                                   f"integration restarted at each batch boundary; MASCOT separation as an impulsive "
                                   f"maneuver (integration stopped and restarted at its epoch)"),
             ("Estimated state", f"Epoch position ($\\sigma_{{\\rm ap}}$ = {ARC_SIG_R0:.0f} m, first image), epoch velocity "
                                 f"({ARC_SIG_V0:.1f} m/s, mean velocity), maneuver $\\Delta v$ ({1e3 * ARC_SIG_DV:.0f} mm/s) and epoch "
                                 f"({ARC_SIG_TIMP:.0f} s), stochastic "
                                 "accelerations, CH directions $z \\sim N(0, I)$ (density Monte Carlo + bulk GM, "
                                 "field-ranked; ejecta posterior for TD2 + ejecta)"),
             ("Convergence", f"Data weights change $<${100 * SRIF_TOL:.0f}\\% between iterations (5--7 iterations)")]
    tex += [r"\begin{table}[t]", r"\centering\small", r"\caption{OD filter setup of the arc fits.}",
            r"\label{tab:od-filter-setup}", r"\begin{tabular}{lp{0.74\linewidth}}", r"\toprule",
            r"Item & Setting \\", r"\midrule"] + [rf"{a} & {b} \\" for a, b in setup] + \
           [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    print("  filter setup:\n" + "\n".join(f"    {a:20s} {b}" for a, b in setup).replace("\\", "\\"))
    for F in fits:
        rows, cov, ratio = _od_parameters(F)
        M = _measurement_summary(F)
        nz = int(F["nz"])
        title = f"{F['name']} / {F['case']}: {F['what']}"
        print(f"\n{'=' * 104}\n{title}\n  epoch {F['utc0']} UTC (first image); RTN frame at mid-arc, site "
              f"({float(F['lat']):.2f} deg, {float(F['lon']):.2f} deg); {M['n']} {str(F['cam']).upper()} positions, "
              f"{M['nobs']} observations over {M['span']:.1f} s, altitude {M['h'][0]:.1f}-{M['h'][1]:.1f} m")
        if _t_imp(F) is not None:
            print(f"  impulsive maneuver epoch: t0 + {_t_imp(F):.2f} s (published t0 + {float(F['ti']):.2f} s)")
        print(f"  {'parameter':10s} {'unit':11s} {'a priori':>12s} {'sigma_ap':>10s} {'estimate':>12s} {'sigma':>10s}"
              f" {'s/s_ap':>7s} {'shift/s_ap':>10s}")
        st = [r for r in rows if r[6] == "stoch"]
        if st:
            a_ = np.array([r[4] for r in st]).reshape(-1, 3)
            s_ = np.array([r[5] for r in st]).reshape(-1, 3)
            print(f"  stochastic accelerations: {len(a_)} batches of {float(F['stoch'][0]):.0f} s, a priori "
                  f"{1e9 * float(F['stoch'][1]):.0f} nm/s^2 (white): |a| max {np.abs(a_).max():.0f} nm/s^2, "
                  f"max |a|/sigma_ap {np.abs(a_).max() / (1e9 * float(F['stoch'][1])):.2f}, sigma/sigma_ap "
                  f"{s_.min() / (1e9 * float(F['stoch'][1])):.2f}-{s_.max() / (1e9 * float(F['stoch'][1])):.2f}")
        prev = None
        for sym, unit, a0, s0, v, sv, kind in rows:
            if kind == "stoch":
                continue
            if kind == "coef":
                va, sa, ve, se = _sci(a0), _sci(s0, d=2), _sci(v), _sci(sv, d=2)
            else:
                va, sa = _fmt(a0, s0)
                ve, se = _fmt(v, sv)
            if kind != prev and kind in ("coef", "derived"):
                print({"coef": "  --- CH coefficients, the most informed of each degree m (c = c_nom + Q z)",
                       "derived": "  --- derived"}[kind])
            prev = kind
            print(f"  {sym:10s} {unit:11s} {va:>12s} {sa:>10s} {ve:>12s} {se:>10s} {sv / s0 if s0 else np.nan:7.3f}"
                  f" {(v - a0) / s0 if s0 else np.nan:10.2f}")
        rest = np.flatnonzero(ratio >= CH_INFORMED_LOWALT)
        print(f"  z_k, {len(rest)} other CH directions: sigma_post / sigma_prior >= {CH_INFORMED_LOWALT} "
              f"(min {ratio[rest].min():.3f}); DFS (all {nz}) = {np.sum(1 - ratio ** 2):.2f}")
        print(f"  residuals RTN [mm]: sigma {np.round(M['sig'], 2)}; prefit RMS {np.round(M['pre_rms'], 1)}, mean "
              f"{np.round(M['pre_mu'], 1)}; postfit RMS {np.round(M['post_rms'], 2)}, mean {np.round(M['post_mu'], 2)}; "
              f"chi2/N {M['chi2']:.2f}")
        print("  SRIF iterations, data weight R/T/N [mm] (prefit RMS, DOF corrected), max |step| / sigma_ap:")
        for h in F["hist"]:
            print(f"    {int(h[0]):2d}  {h[1]:9.3f} {h[2]:9.3f} {h[3]:9.3f}   {h[4]:.2e}")
        # LaTeX
        lab = str(F["name"]).replace("_", "-") + "-" + str(F["case"]).replace(" ", "-").replace("+", "and")
        nm_tex = str(F["name"]).replace("_", r"\_")
        dfs = np.sum(1 - ratio ** 2)
        tex += [r"\begin{table}[t]", r"\centering\small",
                rf"\caption{{Estimated state, {nm_tex} ({F['case']}; {F['what']}): epoch {F['utc0'][:19]} UTC, "
                rf"RTN frame at mid-arc, site ({float(F['lat']):.2f}$^\circ$, {float(F['lon']):.2f}$^\circ$). "
                rf"{M['n']} positions, $\chi^2/N = {M['chi2']:.2f}$, DFS $= {dfs:.2f}$ of {nz}. "
                rf"Stochastic accelerations ({len(F['b']) - 1} batches of {float(F['stoch'][0]):.0f} s, "
                rf"$\sigma_{{\rm ap}} = {1e9 * float(F['stoch'][1]):.0f}$ nm/s$^2$) in Fig.~stochastic.}}",
                rf"\label{{tab:od-{lab}}}", r"\begin{tabular}{llrrrrr}", r"\toprule",
                r"Parameter & Unit & A priori & $\sigma_{\rm ap}$ & Estimate & $\sigma$ & $\sigma/\sigma_{\rm ap}$ \\",
                r"\midrule"]
        prev = None
        for sym, unit, a0, s0, v, sv, kind in rows:
            if kind == "stoch":
                continue
            if kind != prev and kind in ("coef", "derived"):
                tex.append(r"\midrule")
            prev = kind
            if kind == "coef":
                va, sa, ve, se = _sci(a0, True), _sci(s0, True, 2), _sci(v, True), _sci(sv, True, 2)
            else:
                va, sa = _fmt(a0, s0)
                ve, se = _fmt(v, sv)
            sy = "$" + sym.replace("_", "_{").replace("z_{", "z_{") + "}$" if "_" in sym else f"${sym}$"
            un = unit.replace("^2", "$^2$").replace("^3", "$^3$").replace("1e-5", r"$10^{-5}$")
            tex.append(rf"{sy} & {un} & {va} & {sa} & {ve} & {se} & {sv / s0 if s0 else float('nan'):.3f} \\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        F["_rows"], F["_cov"], F["_ratio"], F["_M"] = rows, cov, ratio, M
    # measurement summary table
    tex += [r"\begin{table}[t]", r"\centering\small",
            r"\caption{Arc fits: data, final data weights (= prefit RMS of the last SRIF iteration) and residuals "
            r"(RTN, mm).}",
            r"\label{tab:od-arcs-residuals}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
            r"Arc & Case & $N$ & Span [s] & $h$ [m] & Weight (R/T/N) & Postfit RMS (R/T/N) & $\chi^2/N$ \\", r"\midrule"]
    for F in fits:
        M = F["_M"]
        nm_tex = str(F["name"]).replace("_", r"\_")
        tex.append(rf"{nm_tex} & {F['case']} & {M['n']} & {M['span']:.0f} & "
                   rf"{M['h'][0]:.0f}--{M['h'][1]:.0f} & {'/'.join(f'{x:.1f}' for x in M['sig'])} & "
                   rf"{'/'.join(f'{x:.1f}' for x in M['post_rms'])} & {M['chi2']:.2f} \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    tex += [r"\begin{table}[t]", r"\centering\small",
            r"\caption{SRIF iterations: data weight of each component in that iteration (prefit RMS corrected for the "
            r"degrees of freedom used by the fit, mm), "
            r"and the largest step relative to its a priori $\sigma$.}", r"\label{tab:od-arcs-iterations}",
            r"\begin{tabular}{llrrrr}", r"\toprule", r"Arc & It. & E & N & U & max $|\delta x|/\sigma_{\rm ap}$ \\", r"\midrule"]
    for F in fits:
        nm_tex = str(F["name"]).replace("_", r"\_")
        for h in F["hist"]:
            tex.append(rf"{nm_tex if h[0] == 0 else ''} {'(' + F['case'] + ')' if h[0] == 0 else ''} & {int(h[0])} & "
                       rf"{h[1]:.2f} & {h[2]:.2f} & {h[3]:.2f} & {_sci(h[4], True, 1)} \\")
        tex.append(r"\midrule" if F is not fits[-1] else "")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    TAB_DIR.mkdir(exist_ok=True)
    (TAB_DIR / "ryugu_lowalt_od.tex").write_text("\n".join(tex) + "\n")
    print(f"\n  tables {(TAB_DIR / 'ryugu_lowalt_od.tex').relative_to(PROJECT_DIR)}")
    fig_od_residuals_jpl(fits, IMG_OUT / "ryugu_lowalt_od_residuals.pdf")
    fig_od_correlation(fits, IMG_OUT / "ryugu_lowalt_od_correlation.pdf")
    fig_od_ch_spectrum(fits, IMG_OUT / "ryugu_lowalt_od_ch_spectrum.pdf")
    fig_od_uncertainty([F for F in fits if F["case"] == "arc alone"], IMG_OUT / "ryugu_lowalt_od_uncertainty.pdf")
    fig_od_trajectories(fits, IMG_OUT / "ryugu_lowalt_od_trajectories.pdf")
    fig_od_stochastic_jpl(fits, IMG_OUT / "ryugu_lowalt_od_stochastic.pdf")
    fig_od_shape(fits, IMG_OUT / "ryugu_lowalt_od_shape.pdf")
    fig_od_vs_bsp(fits, IMG_OUT / "ryugu_lowalt_od_vs_lidar_spk.pdf")


def _fit_label(F):
    return f"{str(F['name']).replace('_', ' ')} ({F['case']})"


def fig_od_correlation(fits, path):
    """Posterior correlation matrix of the state: spacecraft state and CH coefficients (no derived quantities)."""
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    n = len(fits)
    nc = 2
    nr = math.ceil(n / nc)
    fig, axs = plt.subplots(nr, nc, figsize=(13.4, 6.3 * nr + 0.8), squeeze=False)
    for ax, F in zip(axs.flat, fits):
        kinds = [r[6] for r in F["_rows"]]
        sel = [i for i, k in enumerate(kinds) if k in ("local", "stoch", "coef")]  # the state only: no derived quantities
        cov = F["_cov"][np.ix_(sel, sel)]
        sd = np.sqrt(np.diag(cov))
        R = cov / np.outer(sd, sd)
        labs = [F["_rows"][i][0] for i in sel]
        kinds = [kinds[i] for i in sel]
        tex = ["$" + (lb.replace("_", "_{") + "}" if "_" in lb else lb) + "$" for lb in labs]
        im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(len(R)):
            for j in range(len(R)):
                if i != j and abs(R[i, j]) >= 0.5 and len(R) <= 32:
                    ax.text(j, i, f"{R[i, j]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=4.8 * fs,
                            color="w" if abs(R[i, j]) > 0.8 else "k")
        ax.set_xticks(range(len(R)))
        ax.set_yticks(range(len(R)))
        lab_fs = 6.5 if len(R) <= 32 else 4.6
        ax.set_xticklabels(tex, rotation=90, fontsize=lab_fs * fs)
        ax.set_yticklabels(tex, fontsize=lab_fs * fs)
        for k in sorted({kinds.index(c) for c in ("stoch", "coef") if c in kinds}):  # state | stochastic | CH
            ax.axhline(k - 0.5, color="k", lw=0.8)
            ax.axvline(k - 0.5, color="k", lw=0.8)
        ax.set_title(_fit_label(F), fontsize=10 * fs)
    for ax in axs.flat[n:]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.03, pad=0.08, aspect=50)
    cb.set_label("Posterior Correlation: Epoch State (+ Impulse) | Stochastic Accelerations $a_{c,k}$ | "
                 "CH Coefficients (Most Informed per Degree $m$)", fontsize=9.5 * fs)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


def _dense_partials(F, site, td):
    """Estimated trajectory at times td (s from the epoch): positions relative to the site in the arc RTN frame and their partials w.r.t. the state (arc RTN frame)."""
    E, nl, p = F["E"], int(F["nl"]), F["p"]
    site.r0, site.axes = F["X"][0].copy(), F["E"]
    pos, Sr = _propagate_od(site, p[:nl], p[nl:], td, F["b"], int(F["ni"]), _t_imp(F))
    return (pos - F["O"]) @ E, np.einsum("ji,njk->nik", E, Sr)


def fig_od_residuals_jpl(fits, path):
    """
    One row per fit: prefit residuals (a-priori state and field; open markers) and postfit residuals (filled),
    all three components (radial / transverse / normal) together, each time series with its histogram (stacked by
    component, normal fit of all components); dashed lines: +-1 sigma data weight of each component.
    """
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    comp = [("R", "o", "#0072B2"), ("T", "s", "#009E73"), ("N", "^", "#D55E00")]
    fig = plt.figure(figsize=(13.4, 3.0 * len(fits) + 1.2))
    gs = fig.add_gridspec(len(fits), 5, width_ratios=[2.6, 0.9, 0.38, 2.6, 0.9], wspace=0.06, hspace=0.42)
    for r, F in enumerate(fits):
        t = F["t"] - F["t"][0]
        for c0, kind, res, w in ((0, "Prefit", 1e3 * F["pre"], F["hist"][0][1:4]), (3, "Postfit", 1e3 * F["post"], 1e3 * F["sig"])):
            ax = fig.add_subplot(gs[r, c0])
            hx = fig.add_subplot(gs[r, c0 + 1], sharey=ax)
            for k, (c, mk, col) in enumerate(comp):
                if kind == "Prefit":
                    ax.plot(t, res[:, k], mk, ms=5, mfc="w", mec=col, mew=1.1, zorder=3)
                else:
                    ax.plot(t, res[:, k], mk, ms=5, color=col, mec="k", mew=0.4, zorder=3)
                ax.axhline(w[k], color=col, ls="--", lw=0.9, zorder=1)
                ax.axhline(-w[k], color=col, ls="--", lw=0.9, zorder=1)
            if _t_imp(F) is not None:
                ax.axvline(_t_imp(F), color="0.3", ls="-.", lw=0.9)
            ax.axhline(0, color="0.3", lw=0.7)
            lim = 1.15 * max(np.abs(res).max(), w.max())
            ax.set_ylim(-lim, lim)
            S._grid(ax)
            bins = np.linspace(-lim, lim, 17)
            hx.hist([res[:, k] for k in range(3)], bins=bins, orientation="horizontal", stacked=True,
                    color=[c[2] for c in comp], alpha=0.8, edgecolor="k", lw=0.3)
            v = res.ravel()
            mu, sd = v.mean(), v.std(ddof=1)
            yy = np.linspace(-lim, lim, 300)
            hx.plot(len(v) * (bins[1] - bins[0]) * np.exp(-0.5 * ((yy - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)),
                    yy, color="k", lw=1.2)
            hx.tick_params(labelleft=False)
            hx.xaxis.set_major_locator(plt.MaxNLocator(nbins=3, integer=True))
            S._grid(hx)
            ax.text(0.985, 0.965, "\n".join(f"{c}: $\\mu$ = {res[:, k].mean():+.2e}, $\\sigma$ = {res[:, k].std(ddof=1):.2e} mm"
                                           for k, (c, _, _) in enumerate(comp)),
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.6 * fs, linespacing=1.3, zorder=10,
                    bbox=dict(fc="#F5DEB3", ec="0.6", lw=0.5, alpha=0.95, pad=2.5))
            ax.set_ylabel(f"{kind} [mm]", fontsize=9.5 * fs)
            if c0 == 0:
                ax.set_title(f"SfM Position Residuals: {_fit_label(F)}", fontsize=10 * fs, loc="left")
            if r == 0:
                hx.set_title(kind, fontsize=9.5 * fs)
            if r == len(fits) - 1:
                ax.set_xlabel("Time from Epoch [s]", fontsize=10 * fs)
                hx.set_xlabel("Count", fontsize=10 * fs)
    hs = [S._handle(plt, ls="", marker=mk, color=col, mec="k", mew=0.4, ms=6) for _, mk, col in comp]
    hs += [S._handle(plt, ls="", marker="o", mfc="w", mec="0.3", mew=1.1, ms=6), S._handle(plt, color="0.4", ls="--"),
           S._handle(plt, color="k", lw=1.2), S._handle(plt, color="0.3", ls="-.")]
    S._legend_below(fig, hs, [*COMP_NAMES, "Open: Prefit (a-priori state)", r"$\pm1\sigma$ Data Weight",
                              "Normal Fit", "Impulse Epoch"], fs, ncol=7, bottom=0.085, tight=False)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")

def fig_od_stochastic_jpl(fits, path):
    """Estimated batch stochastic accelerations (step), +-1 sigma formal envelope (shaded), a priori sigma (dashed)."""
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    fits = [F for F in fits if F["case"] == "arc alone"]
    comp = list(zip(COMP_NAMES, ("#0072B2", "#009E73", "#D55E00")))
    fig, axs = plt.subplots(3, len(fits), figsize=(13.4, 7.8), squeeze=False, sharex="col")
    for c, F in enumerate(fits):
        b, ni, nl = F["b"], int(F["ni"]), int(F["nl"])
        a = 1e9 * F["p"][6 + ni:nl].reshape(-1, 3)
        sa = 1e9 * np.sqrt(np.diag(F["C"])[6 + ni:nl]).reshape(-1, 3)
        sap = 1e9 * F["sx_stoch"].reshape(-1, 3)
        for k, (name, col) in enumerate(comp):
            ax = axs[k, c]
            st = lambda v: np.r_[v, v[-1]]  # noqa: E731 -- step values on the batch bounds
            from matplotlib.patches import Rectangle

            for j in range(len(a)):  # one candle per batch: body +-1 sigma, wick +-3 sigma, line = estimate
                w_, x0 = 0.7 * (b[j + 1] - b[j]), b[j] + 0.15 * (b[j + 1] - b[j])
                xc = 0.5 * (b[j] + b[j + 1])
                ax.plot([xc, xc], [a[j, k] - 3 * sa[j, k], a[j, k] + 3 * sa[j, k]], color="0.25", lw=0.8, zorder=2)
                ax.add_patch(Rectangle((x0, a[j, k] - sa[j, k]), w_, 2 * sa[j, k], facecolor=col, alpha=0.55,
                                       edgecolor="k", lw=0.5, zorder=3))
                ax.plot([x0, x0 + w_], [a[j, k], a[j, k]], color="k", lw=1.4, zorder=4)
            if "af" in F:  # filtered estimates a_k|k of the forward pass
                ax.errorbar(b[:-1] + 0.93 * np.diff(b), 1e9 * F["af"][:, k], yerr=1e9 * F["saf"][:, k], fmt="D", ms=3.5,
                            mfc="w", mec="0.15", ecolor="0.35", elinewidth=0.8, capsize=0, zorder=5)
            ax.step(b, st(sap[:, k]), where="post", color="#C00000", ls=":", lw=1.6)
            ax.step(b, -st(sap[:, k]), where="post", color="#C00000", ls=":", lw=1.6)
            if _t_imp(F) is not None:
                ax.axvline(_t_imp(F), color="k", ls="-.", lw=0.9)
            ax.axhline(0, color="0.3", lw=0.7)
            m = 1.15 * max(np.abs(a[:, k]).max() + 3 * sa[:, k].max(), 1e9 * float(F["stoch"][1]),
                           (1e9 * (np.abs(F["af"][:, k]) + F["saf"][:, k])).max() if "af" in F else 0.0)
            ax.set_ylim(-m, m)
            if sap.max() > 10 * 1e9 * float(F["stoch"][1]):  # high-noise batches: keep the nominal ones readable
                ax.set_yscale("symlog", linthresh=1e9 * float(F["stoch"][1]))
            S._grid(ax)
            if c == 0:
                ax.set_ylabel(f"{name} [nm/s$^2$]", fontsize=9.5 * fs)
            if k == 0:
                ax.set_title(str(F["name"]).replace("_", " "), fontsize=10 * fs)
            if k == 2:
                ax.set_xlabel("Time from Epoch [s]", fontsize=9.5 * fs)
    from matplotlib.lines import Line2D

    hs = [S._handle(plt, color="k", lw=1.4), S._handle(plt, color="0.6", lw=8, alpha=0.6),
          S._handle(plt, color="0.25", lw=0.8), Line2D([], [], marker="D", ls="none", ms=4, mfc="w", mec="0.15"),
          S._handle(plt, color="#C00000", ls=":", lw=1.6), S._handle(plt, color="k", ls="-.")]
    fig.suptitle("Estimated Stochastic Accelerations in the Arc RTN Frames", fontsize=10.5 * fs)
    S._legend_below(fig, hs, ["Smoothed Estimate (10-s Batch)", r"Candle Body: Smoothed $\pm1\sigma$", r"Wick: $\pm3\sigma$",
                              r"Filtered Estimate $\pm1\sigma$", r"A Priori $\pm1\sigma$", "Impulsive Maneuver"], fs,
                    bottom=0.08)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


def fig_od_uncertainty(fits, path):
    """Formal 1-sigma position uncertainty (arc RTN frame) of the reconstructed arcs, with the data epochs."""
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    comp = list(zip(COMP_NAMES, ("#0072B2", "#009E73", "#D55E00"), ("-", "--", "-.")))
    fig, axs = plt.subplots(1, len(fits), figsize=(13.4, 3.9), squeeze=False)
    for ax, F in zip(axs[0], fits):
        site = S.Site(float(F["lat"]), float(F["lon"]))
        t = F["t"] - F["t"][0]
        td = np.linspace(0, t[-1], 240)
        _, H = _dense_partials(F, site, td)
        sd = 1e3 * np.sqrt(np.einsum("nik,kl,nil->ni", H, F["C"], H))
        for k, (name, col, ls) in enumerate(comp):
            ax.plot(td, sd[:, k], color=col, ls=ls, lw=1.6, label=name)
        ax.plot(t, np.full_like(t, 0.85 * sd.min()), "|", color="k", ms=9)
        ax.set_yscale("log")
        S._grid(ax)
        ax.set_title(_fit_label(F), fontsize=9.5 * fs)
        ax.set_xlabel("Time from Epoch [s]", fontsize=9.5 * fs)
    axs[0, 0].set_ylabel(r"Formal $1\sigma$ Position [mm]", fontsize=9.5 * fs)
    hs = [S._handle(plt, color=c, ls=ls, lw=1.6) for _, c, ls in comp] + [S._handle(plt, ls="", marker="|", color="k", ms=9)]
    S._legend_below(fig, hs, [*COMP_NAMES, "Data Epochs"], fs, bottom=0.16)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


def fig_od_ch_spectrum(fits, path):
    """
    CH gravity RMS power by degree m (cf. French 2022, Figs. 4.25-4.26), all fits in one panel: RMS over orders n
    and A/B of the a-priori coefficients (solid, markers), of the prior sigma (dotted) and of the posterior sigma
    (dashed); below, the posterior-to-prior ratio.
    """
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    cols = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    mk = ["o", "s", "^", "D"]
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(10.4, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1.0], hspace=0.07))
    for j, F in enumerate(fits):
        Q, nl, keep = F["Q"], int(F["nl"]), F["ch_keep"]
        m_all = np.repeat(F["ch_m"], 2)[keep]
        s_ap = np.sqrt(np.einsum("ik,kl,il->i", Q, F["Pm"], Q))
        s_po = np.sqrt(np.einsum("ik,kl,il->i", Q, F["C"][nl:, nl:], Q))
        ms = np.unique(m_all)
        rms = lambda v: np.array([np.sqrt(np.mean(v[m_all == m] ** 2)) for m in ms])  # noqa: E731
        lab = _fit_label(F)
        ax.semilogy(ms, rms(F["c_nom"]), "-", marker=mk[j], color=cols[j], ms=5, lw=1.6, label=lab)
        ax.semilogy(ms, rms(s_ap), ":", color=cols[j], lw=1.4)
        ax.semilogy(ms, rms(s_po), "--", color=cols[j], lw=1.6)
        rx.plot(ms, rms(s_po) / rms(s_ap), "-", marker=mk[j], color=cols[j], ms=4, lw=1.4)
    rx.axhline(1.0, color="0.4", lw=0.9)
    S._grid(ax)
    S._grid(rx)
    ax.set_ylabel(r"RMS over $n$, $A/B$ [m$^2$/s$^2$]", fontsize=10 * fs)
    ax.set_title("CH Gravity RMS Power", fontsize=10.5 * fs)
    rx.set_ylabel(r"$\sigma_{\rm post}/\sigma_{\rm prior}$", fontsize=10 * fs)
    rx.set_xlabel("CH Degree $m$", fontsize=10 * fs)
    hs, ls = ax.get_legend_handles_labels()
    hs += [S._handle(plt, color="0.3", lw=1.6), S._handle(plt, color="0.3", ls=":", lw=1.4), S._handle(plt, color="0.3", ls="--", lw=1.6)]
    ls += ["A-priori coefficients", r"Prior $\sigma$", r"Posterior $\sigma$"]
    S._legend_below(fig, hs, ls, fs, ncol=4, bottom=0.17, tight=False)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")

def fig_od_vs_bsp(fits, path):
    """
    Estimated trajectory vs the independent LIDAR-derived trajectory SPK (JAXA LIDAR team), where it covers
    the arc: differences (estimate - LIDAR SPK) in the arc RTN frame vs time, and the SfM data - LIDAR SPK.
    """
    import ryugu_sci_ejecta_srif as S
    import spiceypy as sp

    kd = DATA_DIR / "kernels"
    lid = "lidar_derived_trj_20191114_no6dofc_v03.bsp"
    rows = []
    for F in fits:
        if F["case"] != "arc alone":
            continue
        sp.kclear()
        for f in ("naif0012.tls", "ryugu_v10.tpc", "hyb2_v17.tf", "hyb2_ryugu_v01.tf", "hyb2_de430.bsp",
                  "2162173_ryugu_v02.bsp", lid):
            sp.furnsh(str(kd / f))
        B = []
        for e in F["t"]:
            try:
                B.append(np.array(sp.spkpos("HAYABUSA2", e, "RYUGU_FIXED", "NONE", "RYUGU")[0]) * 1e3)
            except Exception:  # noqa: BLE001 -- outside the LIDAR trajectory's coverage
                B.append(np.full(3, np.nan))
        B = np.array(B)
        ok = np.isfinite(B).all(1)
        if ok.sum() < 3:
            continue
        site = S.Site(float(F["lat"]), float(F["lon"]))
        tt = F["t"] - F["t"][0]
        q_est, _ = _dense_partials(F, site, tt)
        q_bsp = (B - F["O"]) @ F["E"]
        q_dat = (F["X"] - F["O"]) @ F["E"]
        rows.append((F, tt[ok], (q_est - q_bsp)[ok], (q_dat - q_bsp)[ok]))
    if not rows:
        return
    plt, G, fs = S._style()
    comp = list(zip(COMP_NAMES, ("o", "s", "^"), ("#0072B2", "#009E73", "#D55E00")))
    fig, axs = plt.subplots(len(rows), 3, figsize=(13.4, 3.0 * len(rows) + 1.1), squeeze=False)
    for r, (F, tt, d_est, d_dat) in enumerate(rows):
        for k, (c, mk, col) in enumerate(comp):
            ax = axs[r, k]
            off = d_est[:, k].mean()
            lin = np.polyval(np.polyfit(tt, d_est[:, k], 1), tt)
            ax.plot(tt, d_est[:, k], color=S.CH_VIOLET, lw=2.0, label="Estimate - LIDAR SPK")
            ax.plot(tt, d_dat[:, k], mk, ms=5, mfc="w", mec=col, mew=1.1, label="SfM data - LIDAR SPK")
            S._grid(ax)
            ax.set_title(f"{c}: offset {off:+.2f} m, RMS about a line {1e3 * np.sqrt(np.mean((d_est[:, k] - lin) ** 2)):.0f} mm",
                         fontsize=8.5 * fs)
            if k == 0:
                ax.set_ylabel(f"{_fit_label(F)}\n[m]", fontsize=8.5 * fs)
            if r == len(rows) - 1:
                ax.set_xlabel("Time from Epoch [s]", fontsize=9.5 * fs)
    hs, ls = axs[0, 0].get_legend_handles_labels()
    S._legend_below(fig, hs, ls, fs, bottom=0.18 if len(rows) == 1 else 0.08)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")
    for F, tt, d_est, _ in rows:
        A = np.column_stack([np.ones_like(tt), tt, tt ** 2])
        cq = np.linalg.lstsq(A, d_est, rcond=None)[0]
        print(f"  {F['name']} vs LIDAR SPK: offset RTN {np.round(d_est.mean(0), 2)} m, drift {np.round(1e3 * cq[1], 2)} mm/s, "
              f"acceleration difference {np.round(2e5 * cq[2], 2)} e-5 m/s^2")


def _dense_track(F, site, n=400):
    """Estimated trajectory of a fit, sampled densely (body frame): CH dynamics, stochastic accelerations, maneuver."""
    nl, p = int(F["nl"]), F["p"]
    site.r0, site.axes = F["X"][0].copy(), F["E"]
    td = np.linspace(0.0, F["t"][-1] - F["t"][0], n)
    return td, _propagate_od(site, p[:nl], p[nl:], td, F["b"], int(F["ni"]), _t_imp(F))[0]


def fig_od_trajectories(fits, path):
    """
    One row per arc (CH fit of the arc alone).  Left: top view (site E, N).  Middle: height
    U vs time, with the shape-model surface under the track.  Right: departure from uniform motion
    (positions minus their best straight line), data +-1 sigma and the estimated trajectory: the
    gravity (+ rotating-frame) curvature and the impulse kink the fit resolves.
    """
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    fits = [F for F in fits if F["case"] == "arc alone"]
    comp = [("R", "o", "#0072B2"), ("T", "s", "#009E73"), ("N", "^", "#D55E00")]
    fig = plt.figure(figsize=(13.4, 3.6 * len(fits) + 1.2))
    gs = fig.add_gridspec(len(fits), 3, width_ratios=[1.0, 1.35, 1.6], wspace=0.3, hspace=0.45)
    for r, F in enumerate(fits):
        site = S.Site(float(F["lat"]), float(F["lon"]))
        E, O, p = F["Eg"], F["O"], F["p"]  # geometry panels: site ENU
        t, X = F["t"] - F["t"][0], F["X"]
        td, Pd = _dense_track(F, site)
        ti = _t_imp(F)
        q, qd = (X - O) @ E, (Pd - O) @ E
        qa, qda = (X - O) @ F["E"], (Pd - O) @ F["E"]  # departure panel: arc RTN
        u = Pd / np.linalg.norm(Pd, axis=1)[:, None]  # surface under the track (radial)
        surf = np.array([site.body.surface_hit(3 * site.body.RB * ui, -ui)[0] for ui in u[::10]])
        qs = (surf - O) @ E
        sg = np.tile(1e3 * F["sig"], (len(t), 1))
        # top view
        ax = fig.add_subplot(gs[r, 0])
        ax.plot(qd[:, 0], qd[:, 1], color=S.CH_VIOLET, lw=1.6, zorder=2)
        ax.plot(q[:, 0], q[:, 1], "o", ms=4.5, mfc="w", mec="k", mew=0.8, zorder=3)
        ax.plot(*q[0, :2], "*", ms=11, color="#E69F00", mec="k", mew=0.5, zorder=4)
        ax.set_aspect("equal", adjustable="datalim")
        S._grid(ax)
        ax.set_xlabel("East [m]", fontsize=9.5 * fs)
        ax.set_ylabel("North [m]", fontsize=9.5 * fs)
        ax.set_title(str(F["name"]).replace("_", " "), fontsize=10 * fs, loc="left")
        # height vs time with the terrain under the track
        bx = fig.add_subplot(gs[r, 1])
        bx.fill_between(td[::10], qs[:, 2] - 5, qs[:, 2], color="0.8", zorder=1)
        bx.plot(td[::10], qs[:, 2], color="0.45", lw=1.0, zorder=1)
        bx.plot(td, qd[:, 2], color=S.CH_VIOLET, lw=1.6, zorder=2)
        bx.plot(t, q[:, 2], "o", ms=4.5, mfc="w", mec="k", mew=0.8, zorder=3)
        if int(F["ni"]):
            bx.axvline(ti, color="0.3", ls="--", lw=1.0)
        bx.set_ylim(min(qs[:, 2].min(), q[:, 2].min()) - 2, q[:, 2].max() + 0.08 * np.ptp(q[:, 2]) + 1)
        S._grid(bx)
        bx.set_xlabel("Time from Epoch [s]", fontsize=9.5 * fs)
        bx.set_ylabel("Up [m]", fontsize=9.5 * fs)
        bx.set_title(f"epoch {str(F['utc0'])[:19]} UTC, " + rf"$|v_0|$ = {np.linalg.norm(p[3:6]) * 1e2:.1f} cm/s",
                     fontsize=8.5 * fs)
        # departure from uniform motion
        cx = fig.add_subplot(gs[r, 2])
        A = np.column_stack([np.ones_like(t), t])
        lin = np.linalg.lstsq(A, qa, rcond=None)[0]
        dq, dqd = 1e3 * (qa - A @ lin), 1e3 * (qda - np.column_stack([np.ones_like(td), td]) @ lin)
        for k, (c, mk, col) in enumerate(comp):
            cx.plot(td, dqd[:, k], color=col, lw=1.4, zorder=2)
            cx.errorbar(t, dq[:, k], yerr=sg[:, k], fmt=mk, color=col, ms=5, mec="k", mew=0.4, elinewidth=0.8,
                        capsize=1.5, zorder=3)
        if int(F["ni"]):
            cx.axvline(ti, color="0.3", ls="--", lw=1.0)
        cx.axhline(0, color="0.4", lw=0.8)
        S._grid(cx)
        cx.set_xlabel("Time from Epoch [s]", fontsize=9.5 * fs)
        cx.set_ylabel("Position $-$ Straight Line [mm]", fontsize=9.5 * fs)
    hs = [S._handle(plt, ls="", marker="o", mfc="w", mec="k", mew=0.8, ms=5),
          S._handle(plt, ls="", marker="*", color="#E69F00", mec="k", ms=10),
          S._handle(plt, color=S.CH_VIOLET, lw=1.6), S._handle(plt, color="0.45", lw=1.0),
          S._handle(plt, color="0.3", ls="--")]
    hs += [S._handle(plt, color=col, marker=mk, mec="k", mew=0.4, ms=5) for _, mk, col in comp]
    S._legend_below(fig, hs, ["SfM Positions (Spacecraft Origin)", "Epoch", "Estimated Trajectory (CH)",
                              "Shape-Model Surface Under the Track", "Impulse Epoch", *COMP_NAMES],
                    fs, ncol=4, bottom=0.1, tight=False)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


ARC_COLORS = {"td2_fall": "#D55E00", "mascot_coast": "#0072B2", "tdr1a_ascent": "#009E73"}


def _shade(V, F_, light):
    """Grey levels of mesh faces for a directional light (Lambert + ambient)."""
    n = np.cross(V[F_[:, 1]] - V[F_[:, 0]], V[F_[:, 2]] - V[F_[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    g = 0.25 + 0.7 * np.clip(n @ light, 0, None)
    return np.column_stack([g, g, g * 1.02, np.ones_like(g)]).clip(0, 1)


def fig_od_shape(fits, path):
    """
    The estimated arcs over the shape model (SFM 49k).  Left: Ryugu, the arc sites and tracks
    (body frame, km).  Right: one local 3D view per arc in its site ENU frame (m, true scale):
    shaded terrain patch, SfM positions, estimated trajectory, drop lines to the surface.
    """
    import ryugu_sci_ejecta_srif as S
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt, G, fs = S._style()
    fits = [F for F in fits if F["case"] == "arc alone"]
    sites = [S.Site(float(F["lat"]), float(F["lon"])) for F in fits]
    body = sites[0].body
    V, Fc = body.V, body.F
    tracks = [_dense_track(F, st)[1] for F, st in zip(fits, sites)]
    fig = plt.figure(figsize=(13.4, 10.5))
    gs = fig.add_gridspec(len(fits), 2, width_ratios=[1.75, 1.0], wspace=0.0, hspace=0.18)
    # global view, looking at the mean direction of the sites
    us = [F["X"][0] / np.linalg.norm(F["X"][0]) for F in fits]  # view: between the two most separated sites
    i, j = min(((i, j) for i in range(len(us)) for j in range(i + 1, len(us))), key=lambda ij: us[ij[0]] @ us[ij[1]])
    c = (us[i] + us[j]) / np.linalg.norm(us[i] + us[j])
    lon, lat = math.degrees(math.atan2(c[1], c[0])), math.degrees(math.asin(c[2]))
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    ax.set_proj_type("ortho")
    ax.computed_zorder = False  # the sites face the viewer: draw them over the mesh
    light = c + np.array([0.0, 0.0, 0.25])
    light /= np.linalg.norm(light)
    mesh = Poly3DCollection(V[Fc] / 1e3, facecolors=_shade(V, Fc, light), edgecolors="none", zorder=1)
    mesh.set_rasterized(True)  # 49k facets: raster inside the vector PDF
    ax.add_collection3d(mesh)
    for F, Pd in zip(fits, tracks):
        col = ARC_COLORS.get(str(F["name"]), "k")
        u = Pd[0] / np.linalg.norm(Pd[0])
        sfc = body.surface_hit(3 * body.RB * u, -u)[0]
        ax.scatter(*(sfc / 1e3), s=90, marker="o", facecolor=col, edgecolor="k", linewidth=0.8, depthshade=False,
                   zorder=10)
        ax.plot(*(Pd.T / 1e3), color=col, lw=2.5, zorder=11)
        tip = sfc / np.linalg.norm(sfc) * (np.linalg.norm(sfc) + 95.0)
        ax.text(*(tip / 1e3), str(F["name"]).replace("_", " "), color=col, fontsize=9.5 * fs, zorder=12,
                ha="center", va="center", fontweight="bold",
                bbox=dict(fc="white", ec=col, lw=0.6, alpha=0.85, pad=1.5))
    lim = 0.42
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=lat, azim=lon)
    ax.set_axis_off()
    ax.set_title(f"Ryugu (SFM 49k, Body-Fixed), Viewed from Lat {lat:.0f}$^\\circ$, Lon {lon % 360:.0f}$^\\circ$\n"
                 "Sites of the Fitted Arcs (Dots) and Their Tracks", fontsize=10 * fs)
    # local views
    for r, (F, st, Pd) in enumerate(zip(fits, sites, tracks)):
        col = ARC_COLORS.get(str(F["name"]), "k")
        E, O = F["Eg"], F["O"]
        q, qd = (F["X"] - O) @ E, (Pd - O) @ E
        u = Pd / np.linalg.norm(Pd, axis=1)[:, None]
        zg = min(((body.surface_hit(3 * body.RB * ui, -ui)[0] - O) @ E)[2] for ui in u[[0, -1]])
        half = max(0.5 * max(np.ptp(qd[:, 0]), np.ptp(qd[:, 1])) + 6.0, 0.5 * (qd[:, 2].max() - zg) + 2.0)  # ~cube
        cen = qd[:, :2].mean(0)
        zlo, zhi = zg - 2.0, zg - 2.0 + 2 * half
        ge, gn = np.meshgrid(np.linspace(cen[0] - half, cen[0] + half, 31), np.linspace(cen[1] - half, cen[1] + half, 31))
        org = O + np.column_stack([ge.ravel(), gn.ravel(), np.full(ge.size, zhi + 60.0)]) @ E.T
        hit, iray, _ = body.tm.ray.intersects_location(org, np.tile(-E[:, 2], (len(org), 1)), multiple_hits=False)
        gu = np.full(ge.size, np.nan)
        gu[iray] = ((hit - O) @ E)[:, 2]
        gu = np.clip(gu.reshape(ge.shape), zlo, zhi)
        bx = fig.add_subplot(gs[r, 1], projection="3d")
        bx.computed_zorder = False
        from matplotlib.colors import LightSource

        rgb = LightSource(azdeg=315, altdeg=35).shade(gu, cmap=plt.cm.gray, vert_exag=1.0, dx=ge[0, 1] - ge[0, 0],
                                                       dy=gn[1, 0] - gn[0, 0], blend_mode="overlay",
                                                       vmin=gu.min() - 0.6 * half, vmax=gu.max() + 0.6 * half)
        bx.plot_surface(ge, gn, gu, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
                        zorder=1)
        for k in (0, -1):  # drop lines to the surface
            u = Pd[k] / np.linalg.norm(Pd[k])
            sq = (body.surface_hit(3 * body.RB * u, -u)[0] - O) @ E
            bx.plot([qd[k, 0], sq[0]], [qd[k, 1], sq[1]], [qd[k, 2], sq[2]], color="0.3", lw=0.9, ls=":")
        bx.plot(*qd.T, color=col, lw=2.2, zorder=10)
        bx.scatter(*q.T, s=14, facecolor="w", edgecolor="k", linewidth=0.7, depthshade=False, zorder=11)
        bx.scatter(*q[0], s=70, marker="*", color="#E69F00", edgecolor="k", linewidth=0.5, depthshade=False, zorder=12)
        bx.set_xlim(cen[0] - half, cen[0] + half)
        bx.set_ylim(cen[1] - half, cen[1] + half)
        bx.set_zlim(zlo, zhi)
        bx.set_box_aspect((1, 1, 1))  # cube: true scale on all three axes
        bx.set_proj_type("ortho")
        bx.view_init(elev=18, azim=-60)
        bx.set_xlabel("E [m]", fontsize=8 * fs, labelpad=1)
        bx.set_ylabel("N [m]", fontsize=8 * fs, labelpad=1)
        bx.set_zlabel("U [m]", fontsize=8 * fs, labelpad=1)
        bx.tick_params(labelsize=6.5 * fs, pad=0)
        for axis in (bx.xaxis, bx.yaxis, bx.zaxis):
            axis.set_major_locator(plt.MaxNLocator(4))
        u1 = Pd[-1] / np.linalg.norm(Pd[-1])
        below = np.linalg.norm(body.surface_hit(3 * body.RB * u1, -u1)[0]) - np.linalg.norm(Pd[-1])
        note = f"\n(track ends {below:.1f} m below the SFM 49k surface)" if below > 0 else ""
        bx.set_title(f"{str(F['name']).replace('_', ' ')}: {len(q)} positions, U {q[0, 2]:.0f} m $\\to$ {q[-1, 2]:.0f} m" + note,
                     fontsize=9 * fs, color=col)
    hs = [S._handle(plt, ls="", marker="o", mfc="w", mec="k", mew=0.7, ms=5),
          S._handle(plt, ls="", marker="*", color="#E69F00", mec="k", ms=10),
          S._handle(plt, color="0.3", lw=1.6), S._handle(plt, color="0.3", ls=":", lw=1.0)]
    fig.legend(hs, ["SfM Positions", "Epoch", "Estimated Trajectory (CH)", "Drop Line to the Surface"],
               loc="lower center", ncol=4, frameon=False, fontsize=9 * fs, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.0, right=0.99, top=0.95, bottom=0.06)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


# ═══════════════════════════════════════════════════════════════════════════
# chsh: why CH and not SH for these arcs
# ═══════════════════════════════════════════════════════════════════════════
SH_DEGREES = (2, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40)


def _fly_field(acc, r0, v0, ts, t_imp=None, dv=None):
    """
    Rotating-frame trajectory at ts (sorted, s from the epoch) in a given gravity field acc(P) -> (N, 3).  With an
    impulsive maneuver dv (body frame) at t_imp, the integration stops there, the velocity jumps, and it restarts.
    """
    from scipy.integrate import solve_ivp

    import ryugu_sci_ejecta_CH as R

    def rhs(t, y):
        return np.r_[y[3:], R.rot_frame_acc(acc(y[None, :3])[0], y[:3], y[3:])]

    ts = np.asarray(ts, float)
    kw = dict(method="DOP853", rtol=1e-11, atol=1e-10)
    if t_imp is None or dv is None or not 0.0 < t_imp < ts[-1]:
        return solve_ivp(rhs, (0.0, ts[-1]), np.r_[r0, v0], t_eval=ts, **kw).y[:3].T
    m = ts <= t_imp
    tev = np.unique(np.r_[ts[m], t_imp])
    s1 = solve_ivp(rhs, (0.0, t_imp), np.r_[r0, v0], t_eval=tev, **kw)
    y = s1.y[:, -1].copy()
    y[3:] += dv
    out = np.empty((len(ts), 3))
    out[m] = s1.y[:3, np.searchsorted(tev, ts[m])].T
    out[~m] = solve_ivp(rhs, (t_imp, ts[-1]), y, t_eval=ts[~m], **kw).y[:3].T
    return out


def _fixed_field_fit(acc, F, A0, t_imp, iters=3, td=None):
    """
    Weighted least squares of the epoch state (and an impulsive maneuver at t_imp, in the dynamics) of one arc in a
    FIXED gravity field, with the arc's final data weights: what the real positions say about that field.
    A0: partials of the RTN positions w.r.t. [r0 (3), v0 (3) (body frame), dv (RTN 3) with a maneuver] (they hardly
    depend on the field over 80 s).  Returns RTN RMS, chi2/N (and the reconstruction at td, arc RTN).
    """
    E, O, w, X = F["E"], F["O"], F["sig"], F["X"]
    tt = F["t"] - F["t"][0]
    imp = t_imp is not None
    x = np.r_[X[0], E @ F["p"][3:6], np.zeros(3 if imp else 0)]  # body r0, v0, RTN dv

    def fly(ts):
        return _fly_field(acc, x[:3], x[3:6], ts, t_imp, E @ x[6:9] if imp else None)

    Aw = (A0 / w[None, :, None]).reshape(-1, A0.shape[2])
    for _ in range(iters):
        r = (X - O) @ E - (fly(tt) - O) @ E
        x = x + np.linalg.lstsq(Aw, (r / w).ravel(), rcond=None)[0]
    r = (X - O) @ E - (fly(tt) - O) @ E
    out = (np.sqrt((r ** 2).mean(0)), float(((r / w) ** 2).sum() / r.size))
    return out if td is None else out + ((fly(td) - O) @ E,)


CH_TRUNC = (2, 4, 6, 8, 10, 12)  # CH truncations (M = N) for the prediction-error-vs-degree analysis
MAP_L = 16  # SH degree of the surface acceleration maps (as in French 2022, Fig. 4.20)


def _ch_truncated(site, K, P, g):
    """CH field truncated at (K, K), least-squares fitted to the reference accelerations g at points P."""
    import ryugu_sci_ejecta_srif as S

    ch = S.CHField(site.ch.base, site.ch.axes, site.ch.radius, site.ch.height, S.CH_ALPHA, (K, K))
    A = ch.eval(P)[1].transpose(1, 0, 2).reshape(-1, ch.K)
    sc = np.linalg.norm(A, axis=0)
    c = np.linalg.lstsq(A / sc, g.T.ravel(), rcond=1e-13)[0] / sc
    return lambda X: np.einsum("nik,k->ni", ch.eval(X)[1], c)


def _surface_hits(body, org, d, chunk=400):
    """First intersection of rays (org, d) with the shape; NaN where missed.  Chunked: trimesh's non-embree ray
    query holds every candidate triangle of every ray at once, which exhausted memory for a global grid."""
    P = np.full_like(org, np.nan)
    for i in range(0, len(org), chunk):
        hit, iray, _ = body.tm.ray.intersects_location(org[i:i + chunk], d[i:i + chunk], multiple_hits=False)
        P[i + iray] = hit
    return P


def _local_maps(body, sh, site, half=60.0, step=2.5, lift=1.0):
    """Acceleration-magnitude error [%] of SH (degree MAP_L) and of the a-priori CH, 1 m above the terrain
    within +-half of the site (site ENU), against the constant-density polyhedron."""
    e = np.arange(-half, half + 1e-9, step)
    Ge, Gn = np.meshgrid(e, e)
    E, O = site.enu.E, site.enu.O
    org = O + np.column_stack([Ge.ravel(), Gn.ravel(), np.full(Ge.size, 200.0)]) @ E.T
    P = _surface_hits(body, org, np.tile(-E[:, 2], (len(org), 1))) + lift * E[:, 2]
    ok = np.isfinite(P).all(1)
    a_p = np.full((Ge.size, 3), np.nan)
    a_p[ok] = body.acc(P[ok])
    a_s = np.full_like(a_p, np.nan)
    a_s[ok] = sh.acc(P[ok], MAP_L)
    a_c = np.full_like(a_p, np.nan)
    a_c[ok] = np.einsum("nik,k->ni", site.ch.eval(P[ok])[1], site.c_nom)
    n_p = np.linalg.norm(a_p, axis=1)
    err = lambda a: (100 * (np.linalg.norm(a, axis=1) - n_p) / n_p).reshape(Ge.shape)  # noqa: E731
    return dict(e=e, sh=err(a_s), ch=err(a_c))


def _global_map(body, sh, step=2.0, lift=1.0):
    """Acceleration-magnitude error [%] of SH (degree MAP_L) 1 m above the surface, lat/lon grid."""
    lat, lon = np.arange(-88.0, 88.1, step), np.arange(0.0, 360.0, step)
    LA, LO = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
    u = np.column_stack([(np.cos(LA) * np.cos(LO)).ravel(), (np.cos(LA) * np.sin(LO)).ravel(), np.sin(LA).ravel()])
    P = _surface_hits(body, 3 * body.RB * u, -u) + lift * u
    ok = np.isfinite(P).all(1)
    a_p, a_s = np.full_like(u, np.nan), np.full_like(u, np.nan)
    a_p[ok], a_s[ok] = body.acc(P[ok]), sh.acc(P[ok], MAP_L)
    n_p = np.linalg.norm(a_p, axis=1)
    return lat, lon, (100 * (np.linalg.norm(a_s, axis=1) - n_p) / n_p).reshape(LA.shape)


def fig_surface_maps(body, sh, out, path):
    """French-style acceleration-error maps: global SH near the surface, and SH vs CH around each arc site."""
    import ryugu_sci_ejecta_CH as R
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    lat, lon, err = R.cached("lowalt_global_map", [MAP_L, 2.0, 1.0], lambda: _global_map(body, sh))
    n = len(out)
    fig = plt.figure(figsize=(13.4, 4.6 + 4.0 * 2))
    gs = fig.add_gridspec(3, n, height_ratios=[1.25, 1.0, 1.0], hspace=0.42, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    im = ax.pcolormesh(lon, lat, np.clip(err, -100, 100), cmap="seismic", vmin=-100, vmax=100, shading="nearest")
    for o in out:
        la, lo = [float(v) for v in (o["F"]["lat"], o["F"]["lon"])]
        ax.plot(lo % 360, la, "k*", ms=13, mec="w", mew=0.8)
        ax.annotate(o["name"].replace("_", " "), (lo % 360, la), xytext=(6, 6), textcoords="offset points",
                    fontsize=8.5 * fs, color="k", bbox=dict(fc="white", ec="0.6", lw=0.5, alpha=0.85, pad=1.5))
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xlabel(r"Longitude [$^\circ$]", fontsize=10 * fs)
    ax.set_ylabel(r"Latitude [$^\circ$]", fontsize=10 * fs)
    ax.set_title(f"Acceleration Error 1 m Above the Surface: Ryugu Exterior Harmonics {MAP_L}x{MAP_L} "
                 f"(median $|\\epsilon|$ = {np.nanmedian(np.abs(err)):.0f}%)", fontsize=10.5 * fs)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("Acceleration Error [%]", fontsize=9.5 * fs)
    bxs = []
    for c, o in enumerate(out):
        m = o["maps"]
        for r, (key, lab) in enumerate((("sh", f"SH {MAP_L}x{MAP_L}"), ("ch", "CH (12,12) a priori"))):
            bx = fig.add_subplot(gs[1 + r, c])
            bxs.append(bx)
            im2 = bx.pcolormesh(m["e"], m["e"], np.clip(m[key], -10, 10), cmap="seismic", vmin=-10, vmax=10, shading="nearest")
            bx.plot(0, 0, "k+", ms=10, mew=1.2)
            bx.set_aspect("equal")
            bx.set_title(f"{o['name'].replace('_', ' ')}: {lab}\nmedian $|\\epsilon|$ = {np.nanmedian(np.abs(m[key])):.2f}%",
                         fontsize=9.5 * fs)
            if r == 1:
                bx.set_xlabel("East [m]", fontsize=9.5 * fs)
            if c == 0:
                bx.set_ylabel("North [m]", fontsize=9.5 * fs)
    cb2 = fig.colorbar(im2, ax=bxs, pad=0.015, fraction=0.025)
    cb2.set_label("Acceleration Error [%]", fontsize=9.5 * fs)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


def fig_degree_errors(out, path):
    """French-style prediction error vs degree: largest position error over each arc for SH (exterior, degree L)
    and CH (truncated at (K, K)), the estimated epoch state propagated in each model vs the polyhedron."""
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    fig, axs = plt.subplots(1, len(out), figsize=(13.4, 4.4), squeeze=False)
    for ax, o in zip(axs[0], out):
        ax.axhspan(1e3 * o["w"].min(), 1e3 * o["w"].max(), color="0.88", zorder=0, label="Data weights")
        ax.semilogy(SH_DEGREES, 1e3 * np.maximum(o["dr_sh"], 1e-7), "-o", color="#B2182B", ms=5, lw=1.6, label="Exterior SH")
        ks = sorted(o["dr_trunc"])
        ax.semilogy(ks, [1e3 * max(o["dr_trunc"][k], 1e-7) for k in ks], "-s", color=S.CH_VIOLET, ms=5, lw=1.8,
                    label="CH (M = N = degree)")
        S._grid(ax)
        ax.set_xlabel("Degree", fontsize=10 * fs)
        ax.set_title(f"{o['name'].replace('_', ' ')} ($r/R_B$ {o['rr'][0]:.2f}-{o['rr'][1]:.2f})", fontsize=10 * fs)
    axs[0, 0].set_ylabel("Arc Position Prediction Error [mm]", fontsize=10 * fs)
    hs, ls = axs[0, 0].get_legend_handles_labels()
    S._legend_below(fig, hs, ls, fs, bottom=0.18)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


def fig_recon_comparison(out, path):
    """
    French-style trajectory comparison (cf. Fig. 4.30): reconstructions of each arc in fixed fields minus the CH
    estimate, arc RTN frame, inside the CH formal 1/2/3-sigma envelopes; grey: high-process-noise batches; dash-dot:
    impulsive maneuver.  For the MASCOT coast also the LIDAR-derived trajectory of the archive.
    """
    import ryugu_sci_ejecta_srif as S
    import spiceypy as sp

    plt, G, fs = S._style()
    comp = COMP_NAMES
    cols = {"Constant-density polyhedron": "#E69F00", "SH 8": "#B2182B", "LIDAR-derived trajectory": "#0072B2"}
    # (the LIDAR curve: offset and linear drift removed)
    fig, axs = plt.subplots(len(out), 3, figsize=(13.4, 3.1 * len(out) + 1.2), squeeze=False)
    for r, o in enumerate(out):
        F, td, sd = o["F"], o["td"], 1e3 * o["s_ch"]
        curves = {k: 1e3 * v for k, v in o["recon"].items()}
        if o["name"] == "mascot_coast":  # independent reconstruction where it exists
            kd = DATA_DIR / "kernels"
            sp.kclear()
            for f in ("naif0012.tls", "ryugu_v10.tpc", "hyb2_v17.tf", "hyb2_ryugu_v01.tf", "hyb2_de430.bsp",
                      "2162173_ryugu_v02.bsp", "lidar_derived_trj_20191114_no6dofc_v03.bsp"):
                sp.furnsh(str(kd / f))
            B = []
            for u in td:
                try:
                    B.append(np.array(sp.spkpos("HAYABUSA2", F["t"][0] + u, "RYUGU_FIXED", "NONE", "RYUGU")[0]) * 1e3)
                except Exception:  # noqa: BLE001
                    B.append(np.full(3, np.nan))
            site = S.Site(float(F["lat"]), float(F["lon"]))
            q_ch, _ = _dense_partials(F, site, td)
            dl = (np.array(B) - F["O"]) @ F["E"] - q_ch
            ok = np.isfinite(dl).all(1)
            for k in range(3):  # datum offset and frame drift removed (they are m and cm/s, see fig_od_vs_bsp)
                dl[ok, k] -= np.polyval(np.polyfit(td[ok], dl[ok, k], 1), td[ok])
            curves["LIDAR-derived trajectory"] = 1e3 * dl
        b, high = F["b"], np.asarray(F["high"], bool)
        for k in range(3):
            ax = axs[r, k]
            for f_, col in ((3, "#F8C8C8"), (2, "#FCE8A8"), (1, "#B8DCA0")):
                ax.fill_between(td, -f_ * sd[:, k], f_ * sd[:, k], color=col, lw=0, zorder=0)
            ax.plot(td, 3 * sd[:, k], color="#D62728", ls="--", lw=0.8)
            ax.plot(td, -3 * sd[:, k], color="#D62728", ls="--", lw=0.8)
            for j in np.flatnonzero(high):
                ax.axvspan(b[j], b[j + 1], color="0.55", alpha=0.35, lw=0, zorder=1)
            if _t_imp(F) is not None:
                ax.axvline(_t_imp(F), color="k", ls="-.", lw=1.0)
            for lab, v in curves.items():
                ax.plot(td, v[:, k], color=cols[lab], lw=1.8, ls="--" if lab.startswith("LIDAR") else "-", label=lab)
            ax.axhline(0, color="0.3", lw=0.6)
            lim = 1.15 * max(np.nanmax(np.abs(np.vstack([v[:, k] for v in curves.values()]))), 3 * sd[:, k].max())
            ax.set_ylim(-lim, lim)
            S._grid(ax)
            ax.set_title(f"$\\Delta${comp[k]}" + (f" — {o['name'].replace('_', ' ')}" if k == 0 else ""), fontsize=9.5 * fs,
                         loc="left")
            if k == 0:
                ax.set_ylabel("Difference [mm]", fontsize=9.5 * fs)
            if r == len(out) - 1:
                ax.set_xlabel("Time from Epoch [s]", fontsize=9.5 * fs)
    hs = [S._handle(plt, color=c, lw=1.8, ls="--" if k.startswith("LIDAR") else "-") for k, c in cols.items()]
    hs += [S._handle(plt, color=c, lw=8) for c in ("#B8DCA0", "#FCE8A8", "#F8C8C8")]
    labs = ["Constant-density polyhedron", "SH 8", "LIDAR-derived (offset, drift removed)", r"CH $1\sigma$", r"$2\sigma$",
            r"$3\sigma$"]
    if any(np.asarray(o["F"]["high"], bool).any() for o in out):
        hs.append(S._handle(plt, color="0.55", lw=8, alpha=0.5))
        labs.append("High process noise")
    hs.append(S._handle(plt, color="k", ls="-."))
    labs.append("Impulsive maneuver")
    fig.suptitle("Relative to the CH Reconstruction, Arc RTN Frames", fontsize=10.5 * fs, y=0.995)
    S._legend_below(fig, hs, labs, fs, ncol=4, bottom=0.11, tight=False)
    fig.subplots_adjust(top=0.94, hspace=0.38)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


def chsh(event=None):
    """
    CH vs SH on the fitted arcs (CH prior fits).  The constant-density polyhedron is the reference field both
    models represent (SH: exterior expansion about R_B, degrees 2-40; CH: the a-priori coefficients c_nom).
    (1) acceleration error along each arc vs SH degree; (2) position error after propagating the estimated
    epoch state over the arc, against the data weights; (3) the real positions fitted in each fixed field.
    Figure Images/ryugu_lowalt_ch_vs_sh.pdf, table tables/ryugu_lowalt_ch_vs_sh.tex.
    """
    import ryugu_sci_ejecta_CH as R
    import ryugu_sci_ejecta_srif as S

    fits = [{k: (v.item() if v.ndim == 0 else v) for k, v in np.load(f, allow_pickle=True).items()}
            for f in sorted(FIT_DIR.glob("*__arc_alone.npz"))]
    order = {n: i for i, n in enumerate(ARCS)}
    fits.sort(key=lambda F: order.get(str(F["name"]), 99))
    body = R.Body()
    Lmax = max(SH_DEGREES)
    C, Sn = R.cached("sh_coeffs_lowalt", [Lmax, R.SH_LQ, R.SH_R0_FAC], lambda: R.sh_coefficients(body, L=Lmax))
    sh = R.SH(C, Sn, body.RB)
    out = []
    for F in fits:
        site = S.Site(float(F["lat"]), float(F["lon"]))
        name = str(F["name"])
        tt = F["t"] - F["t"][0]
        td, Pd = _dense_track(F, site, n=120)
        rr = np.linalg.norm(Pd, axis=1) / body.RB
        a_p = body.acc(Pd)
        ch_acc = lambda P: np.einsum("nik,k->ni", site.ch.eval(P)[1], site.c_nom)  # noqa: E731
        a_c = ch_acc(Pd)
        cum = np.cumsum(sh.acc_by_degree(Pd, Lmax), axis=0)  # (L+1, N, 3): field to degree L
        nrm = np.linalg.norm(a_p, axis=1)
        e_ch = np.linalg.norm(a_c - a_p, axis=1) / nrm
        e_sh = np.array([np.linalg.norm(cum[L] - a_p, axis=1) / nrm for L in SH_DEGREES])
        # (2) propagate the estimated epoch state in each field
        r0, v0 = Pd[0], F["E"] @ F["p"][3:6]
        Tp = _fly_field(body.acc, r0, v0, td)
        drt_ch = np.linalg.norm(_fly_field(ch_acc, r0, v0, td) - Tp, axis=1)
        drt_sh = np.array([np.linalg.norm(_fly_field(lambda P, L=L: sh.acc(P, L), r0, v0, td) - Tp, axis=1)
                           for L in SH_DEGREES])
        dr_ch, dr_sh = drt_ch.max(), drt_sh.max(axis=1)
        Lbest = SH_DEGREES[int(np.argmin(dr_sh))]
        # (3) the data in fixed fields: partials by central differences in the polyhedron field (epoch state;
        # maneuver dv in the dynamics at the CH-estimated epoch, or mid-gap for TD2, where the CH fit has process noise)
        gaps = np.flatnonzero(np.diff(tt) > ARC_GAP_MAX)
        t_imp = _t_imp(F) if _t_imp(F) is not None else (0.5 * (tt[gaps[0]] + tt[gaps[0] + 1]) if len(gaps) else None)
        A0 = np.zeros((len(tt), 3, 6 + (3 if t_imp is not None else 0)))
        for j, (dvec, h) in enumerate([(np.eye(6)[k], 1e-3 if k < 3 else 1e-6) for k in range(6)]):
            Pp = _fly_field(body.acc, r0 + h * dvec[:3], v0 + h * dvec[3:], tt)
            Pm = _fly_field(body.acc, r0 - h * dvec[:3], v0 - h * dvec[3:], tt)
            A0[:, :, j] = ((Pp - Pm) / (2 * h)) @ F["E"]
        for k in range(3 if t_imp is not None else 0):
            Pp = _fly_field(body.acc, r0, v0, tt, t_imp, 1e-4 * F["E"][:, k])
            Pm = _fly_field(body.acc, r0, v0, tt, t_imp, -1e-4 * F["E"][:, k])
            A0[:, :, 6 + k] = ((Pp - Pm) / 2e-4) @ F["E"]
        models = [("Polyhedron", body.acc), ("CH a priori", ch_acc)] + \
                 [(f"SH {L}", lambda P, L=L: sh.acc(P, L)) for L in sorted({4, 8, 16, Lbest})]
        fitres = {lab: _fixed_field_fit(fn, F, A0, t_imp) for lab, fn in models}
        # reconstructions of the arc in fixed fields (French-style comparison with the CH estimate)
        q_ch, Hd = _dense_partials(F, site, td)
        s_ch = np.sqrt(np.einsum("nik,kl,nil->ni", Hd, F["C"], Hd))
        recon = {lab: _fixed_field_fit(fn, F, A0, t_imp, td=td)[2] - q_ch
                 for lab, fn in (("Constant-density polyhedron", body.acc), ("SH 8", lambda P: sh.acc(P, 8)))}
        # CH truncated at (K, K): least-squares fits to the polyhedron at the prior's fit points
        Pfit = np.vstack([S._vacuum(site, S.CH_FIT_PTS[0], S.CH_R, S.CH_H, 1), S._vacuum(site, S.CH_FIT_PTS[1], 80.0, 60.0, 2)])
        gfit = body.acc(Pfit)
        dr_trunc = {}
        for K in CH_TRUNC:
            fn = _ch_truncated(site, K, Pfit, gfit)
            dr_trunc[K] = np.linalg.norm(_fly_field(fn, r0, v0, td) - Tp, axis=1).max()
        print("  max position error, CH truncated at (K, K): " + ", ".join(f"{K}: {1e3 * v:.2f}" for K, v in dr_trunc.items()) + " mm")
        # model bias at the reference point against the fit's posterior covariance of g (Mahalanobis, in sigma)
        mid = F["mid"][None]
        Cg = F["Jg"] @ F["C"][int(F["nl"]):, int(F["nl"]):] @ F["Jg"].T
        Ci = np.linalg.inv(Cg)
        g_p = F["E"].T @ body.acc(mid)[0]
        cum_m = np.cumsum(sh.acc_by_degree(mid, Lmax), axis=0)[:, 0]
        bias = lambda g: float(np.sqrt((g - g_p) @ Ci @ (g - g_p)))  # noqa: E731
        b_ch = bias(F["E"].T @ ch_acc(mid)[0])
        b_sh = np.array([bias(F["E"].T @ cum_m[L]) for L in SH_DEGREES])
        out.append(dict(name=name, rr=(rr.min(), rr.max()), e_ch=e_ch, e_sh=e_sh, dr_ch=dr_ch, dr_sh=dr_sh, Lbest=Lbest,
                        w=F["sig"], fit=fitres, b_ch=b_ch, b_sh=b_sh, sg=np.sqrt(np.diag(Cg)), g=g_p, td=td,
                        drt_ch=drt_ch, drt_sh=drt_sh, recon=recon, s_ch=s_ch, dr_trunc=dr_trunc, F=F,
                        maps=R.cached("lowalt_local_map", [name, float(F["lat"]), float(F["lon"]), MAP_L, 60.0, 2.5, 1.0],
                                      lambda: _local_maps(body, sh, site))))
        print(f"\n{name}: r/R_B {rr.min():.3f}-{rr.max():.3f}; data weights R/T/N {np.round(1e3 * F['sig'], 2)} mm")
        print(f"  acceleration error vs polyhedron (median over the arc): CH {100 * np.median(e_ch):.3f} %; SH "
              + ", ".join(f"{L}: {100 * np.median(e):.2f} %" for L, e in zip(SH_DEGREES, e_sh)))
        print(f"  max position error over the arc: CH {1e3 * dr_ch:.2f} mm; SH "
              + ", ".join(f"{L}: {1e3 * d:.1f}" for L, d in zip(SH_DEGREES, dr_sh)) + f" mm (best SH degree {Lbest})")
        for lab, (rms, chi) in fitres.items():
            print(f"  data in the fixed field {lab:12s}: postfit RMS R/T/N {np.round(1e3 * rms, 2)} mm, chi2/N {chi:7.2f}")
        print(f"  model bias of g at the reference point / posterior sigma (Mahalanobis): CH {b_ch:.2f}; SH "
              + ", ".join(f"{L}: {v:.2f}" for L, v in zip(SH_DEGREES, b_sh)))
    fig_ch_vs_sh(out, IMG_OUT / "ryugu_lowalt_ch_vs_sh.pdf")
    fig_degree_errors(out, IMG_OUT / "ryugu_lowalt_degree_errors.pdf")
    fig_recon_comparison(out, IMG_OUT / "ryugu_lowalt_recon_comparison.pdf")
    fig_surface_maps(body, sh, out, IMG_OUT / "ryugu_lowalt_surface_maps.pdf")
    tex = [r"% generated by ryugu_lowalt_CH.py chsh", r"\begin{table}[t]", r"\centering\small",
           r"\caption{CH versus SH on the arcs.  Reference: the constant-density polyhedron.  Acceleration error: median "
           r"along the arc; position error: largest after propagating the estimated epoch state over the arc; data "
           r"fit: postfit $\chi^2/N$ of the real positions in each fixed field (epoch state and impulse estimated, the "
           r"arc's data weights); bias: model error of $g$ at the reference point in units of the fit's "
           r"posterior covariance (Mahalanobis).}", r"\label{tab:ch-vs-sh}", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
           r"Arc & $r/R_B$ & \multicolumn{2}{c}{Accel. error [\%]} & \multicolumn{2}{c}{Position error [mm]} & "
           r"\multicolumn{2}{c}{Data fit $\chi^2/N$} & \multicolumn{2}{c}{Bias [$\sigma$]} \\",
           r" & & CH & SH (best $L$) & CH & SH (best $L$) & CH & SH (best $L$) & CH & SH 8 \\", r"\midrule"]
    for o in out:
        i = SH_DEGREES.index(o["Lbest"])
        nm_tex, chi_sh = o["name"].replace("_", r"\_"), o["fit"]["SH " + str(o["Lbest"])][1]
        tex.append(rf"{nm_tex} & {o['rr'][0]:.3f}--{o['rr'][1]:.3f} & "
                   rf"{100 * np.median(o['e_ch']):.3f} & {100 * np.median(o['e_sh'][i]):.2f} ({o['Lbest']}) & "
                   rf"{1e3 * o['dr_ch']:.2f} & {1e3 * o['dr_sh'][i]:.1f} ({o['Lbest']}) & "
                   rf"{o['fit']['CH a priori'][1]:.2f} & {chi_sh:.2f} & {o['b_ch']:.2f} & "
                   rf"{o['b_sh'][SH_DEGREES.index(8)]:.2f} \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    TAB_DIR.mkdir(exist_ok=True)
    (TAB_DIR / "ryugu_lowalt_ch_vs_sh.tex").write_text("\n".join(tex) + "\n")
    print(f"\n  table {(TAB_DIR / 'ryugu_lowalt_ch_vs_sh.tex').relative_to(PROJECT_DIR)}")


def fig_ch_vs_sh(out, path):
    """
    One row per arc.  Left: gravity-model error along the arc (|a_model - a_polyhedron| / |a|) vs time, CH and SH
    of several degrees.  Middle: position error after propagating the estimated epoch state in each model (vs the
    polyhedron), against the arc's data weights.  Right: bias of the estimated g at the reference point caused
    by the model, in units of the fit's posterior sigma.
    """
    import ryugu_sci_ejecta_srif as S

    plt, G, fs = S._style()
    shown = (4, 8, 16)
    sh_cols = {4: "#FDB863", 8: "#E66101", 16: "#B2182B"}
    fig, axs = plt.subplots(len(out), 3, figsize=(13.4, 3.3 * len(out) + 1.1), squeeze=False,
                            gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.9], wspace=0.3, hspace=0.42))
    for r, o in enumerate(out):
        td, best = o["td"], o["Lbest"]
        degs = [L for L in shown if L != best] + [best]
        cols = {**sh_cols, best: "0.35"}
        for L in degs:
            i = SH_DEGREES.index(L)
            lab = f"SH {L}" + (" (best)" if L == best else "")
            axs[r, 0].semilogy(td, 100 * o["e_sh"][i], color=cols[L], lw=1.4, ls="--" if L == best else "-", label=lab)
            axs[r, 1].semilogy(td, np.maximum(1e3 * o["drt_sh"][i], 1e-4), color=cols[L], lw=1.4,
                               ls="--" if L == best else "-")
        axs[r, 0].semilogy(td, 100 * o["e_ch"], color=S.CH_VIOLET, lw=2.6, label="CH")
        axs[r, 1].semilogy(td, np.maximum(1e3 * o["drt_ch"], 1e-4), color=S.CH_VIOLET, lw=2.6)
        axs[r, 1].axhspan(1e3 * o["w"].min(), 1e3 * o["w"].max(), color="0.85", zorder=0)
        labs = ["CH"] + [f"SH {L}" for L in shown] + [f"SH {best}"]
        vals = [o["b_ch"]] + [o["b_sh"][SH_DEGREES.index(L)] for L in shown] + [o["b_sh"][SH_DEGREES.index(best)]]
        axs[r, 2].bar(range(len(labs)), vals, color=[S.CH_VIOLET] + [sh_cols[L] for L in shown] + ["0.35"], edgecolor="k", lw=0.4)
        axs[r, 2].axhline(1.0, color="k", lw=1.0)
        axs[r, 2].set_xticks(range(len(labs)))
        axs[r, 2].set_xticklabels(labs, fontsize=8 * fs)
        axs[r, 2].set_yscale("log")
        axs[r, 0].set_ylabel(f"{o['name'].replace('_', ' ')}\n($r/R_B$ {o['rr'][0]:.2f}-{o['rr'][1]:.2f})\n"
                             "Accel. Error [%]", fontsize=8.5 * fs)
        axs[r, 1].set_ylabel("Position Error [mm]", fontsize=8.5 * fs)
        axs[r, 2].set_ylabel(r"Bias of $g$ / $\sigma_{\rm post}$", fontsize=8.5 * fs)
        for ax in axs[r]:
            S._grid(ax)
        if r == 0:
            axs[r, 0].set_title("Gravity Model Error Along the Arc", fontsize=10 * fs)
            axs[r, 1].set_title("Trajectory Error (Data Weights Shaded)", fontsize=10 * fs)
            axs[r, 2].set_title("Bias of the Estimated Gravity", fontsize=10 * fs)
        if r == len(out) - 1:
            axs[r, 0].set_xlabel("Time from Epoch [s]", fontsize=9.5 * fs)
            axs[r, 1].set_xlabel("Time from Epoch [s]", fontsize=9.5 * fs)
        axs[r, 0].legend(fontsize=7.5 * fs, ncol=2, loc="best")
    fig.subplots_adjust(left=0.1, right=0.99, top=0.95, bottom=0.07)
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")

def nuisance(event=None):
    """
    Nuisance-parameter and arc-length sensitivity of the arc fits (CH prior alone), for a reviewer's questions
    "are 35-80-s arcs enough?" and "why 10-s white stochastic batches?":
      (1) batch length 2-40 s at a constant power spectral density (sigma^2 dt fixed: the same velocity random
          walk), one batch per arc (a constant acceleration, which over a short arc is degenerate with gravity),
          first-order Gauss-Markov correlation times, and no stochastic accelerations;
      (2) arc length: the fits repeated on the first 40-100 % of each arc (radial gravity g_R at the middle of the full arc).
    Table tables/ryugu_lowalt_nuisance.tex, figure Images/ryugu_lowalt_arc_length.pdf.
    """
    import ryugu_sci_ejecta_srif as S

    dt0, sg0 = ARC_STOCH[0], ARC_STOCH[1]
    pretty = {"mascot_coast": "MASCOT Coast", "tdr1a_ascent": "TD1-R1-A Ascent", "td2_fall": "TD2 Descent"}
    variants = [(f"white, {d:g}-s batches", (d, sg0 * math.sqrt(dt0 / d), 0.0)) for d in (2.0, 5.0, 10.0, 20.0, 40.0)]
    variants += [(f"Gauss-Markov, tau = {tau:g} s", (dt0, sg0, tau)) for tau in (30.0, 300.0)]
    variants += [(f"constant per arc, sigma = {sg:.0e}", (1e4, sg, 0.0)) for sg in (1e-7, 1e-6, 1e-5)]
    variants += [("none", None)]
    rows, curves = {}, {}
    for name, a in ARCS.items():
        if event and a["event"] != event:
            continue
        sp, t, X = arc_data(name)
        site = S.Site(*[float(v[0]) for v in site_latlon(X[0])]) if a["site"] == "below" else (S.Site() if a["site"] is None else S.Site(*a["site"]))
        site.axes = _rtn_axes(t, X)
        nz, E = site.Q.shape[1], site.axes
        ti = sp.str2et(a["impulse"]) - t[0] if a.get("impulse") else None
        mid = X[np.argmin(np.abs(t - t.mean()))]
        G0 = site.ch.eval(mid[None])[1][0]
        Jg, g0 = (E.T @ G0 @ site.Q[:, :nz])[0], (E.T @ G0 @ site.c_nom)[0]  # radial gravity g_R

        def fit(tk, Xk, stoch, tim):
            site.r0 = Xk[0].copy()
            F = srif(site, tk, Xk, np.zeros(nz), np.eye(nz), t_imp=tim, stoch=stoch)
            nl = F["nl"]
            Pz = F["C"][nl:, nl:]
            return g0 + Jg @ F["p"][nl:], math.sqrt(Jg @ Pz @ Jg), nz - np.trace(Pz)

        print(f"\n{name}: {len(t)} images over {t[-1] - t[0]:.1f} s; prior g_R {1e5 * g0:.2f} +- {1e5 * np.linalg.norm(Jg):.2f} e-5 m/s^2")
        rows[name] = []
        for lab, st in variants:
            g, sg, dfs = fit(t, X, st, ti)
            rows[name].append((lab, g, sg, dfs))
            print(f"  {lab:34s} g_R {1e5 * g:7.2f} +- {1e5 * sg:.2f}  DFS {dfs:.2f}", flush=True)
        tt = t - t[0]
        cv = []
        for fr in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            k = tt <= fr * tt[-1] + 1e-6
            if k.sum() < 5 or (ti is not None and tt[k][-1] < ti + 5.0):
                continue
            g, sg, dfs = fit(t[k], X[k], ARC_STOCH, ti)
            cv.append((tt[k][-1], k.sum(), g, sg, dfs))
            print(f"  first {fr:4.0%}: {k.sum():2d} images over {tt[k][-1]:5.1f} s  g_R {1e5 * g:7.2f} +- {1e5 * sg:.2f}  DFS {dfs:.2f}", flush=True)
        curves[name] = (np.array(cv), np.linalg.norm(Jg))
    if event:
        return
    # table: one row per stochastic model, g_U and DFS per arc
    names = list(rows)
    tex = ["% generated by ryugu_lowalt_CH.py nuisance", r"\begin{tabular}{l" + "rr" * len(names) + "}", r"\hline\hline",
           "Stochastic model & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{pretty.get(n, n)}}}" for n in names) + r" \\",
           " & " + " & ".join(r"$g_R$ & DFS" for _ in names) + r" \\", r"\hline"]
    for i, (lab, _st) in enumerate(variants):
        import re
        tl = re.sub(r"sigma = 1e-0(\d)", lambda m: rf"$\sigma = 10^{{-{m.group(1)}}}$ m/s$^2$", lab).replace("tau = ", r"$\tau$ = ")
        tex.append(tl + " & " + " & ".join(
            rf"${1e5 * rows[n][i][1]:.2f}\pm{1e5 * rows[n][i][2]:.2f}$ & {rows[n][i][3]:.2f}" for n in names) + r" \\")
    tex += [r"\hline\hline", r"\end{tabular}"]
    (TAB_DIR / "ryugu_lowalt_nuisance.tex").write_text("\n".join(tex) + "\n")
    print(f"\n  table {(TAB_DIR / 'ryugu_lowalt_nuisance.tex').relative_to(PROJECT_DIR)}")
    # figure: posterior sigma(g_U) versus arc length, with the prior and a T^-5/2 reference
    plt, G, fs = S._style()
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    cols = ["#0072B2", "#D55E00", "#009E73"]
    hs, ls = [], []
    for (n, (cv, s0)), col in zip(curves.items(), cols):
        lab = pretty.get(n, n)
        ax.plot(cv[:, 0], 1e5 * cv[:, 3], "-o", color=col, lw=1.8, ms=6)
        ax.axhline(1e5 * s0, color=col, ls=":", lw=1.3)
        hs.append(S._handle(plt, color=col, marker="o", lw=1.8, ms=6))
        ls.append(lab)
    hs += [S._handle(plt, color="k", ls=":", lw=1.3)]
    ls += ["A Priori $1\\sigma$"]
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    for axis, ticks in ((ax.xaxis, [10, 15, 20, 30, 40, 60, 80]), (ax.yaxis, [0.3, 0.5, 0.7, 1.0, 1.5, 2.0])):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlim(12, 85)
    ax.set_ylim(0.25, 2.0)
    S._grid(ax)
    ax.set_xlabel("Arc Length $T$ [s]", fontsize=10 * fs)
    ax.set_ylabel(r"Formal $1\sigma$ of $g_R$ [$10^{-5}$ m/s$^2$]", fontsize=10 * fs)
    ax.set_title("Radial Gravity Uncertainty Versus Arc Length", fontsize=11 * fs)
    S._legend_below(fig, hs, ls, fs, bottom=0.2)
    path = IMG_OUT / "ryugu_lowalt_arc_length.pdf"
    S._save(G, plt, fig, path)
    print(f"  figure {path.relative_to(PROJECT_DIR)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("download", "inventory", "geometry", "measure", "information", "arcs", "scan", "report", "chsh", "nuisance"))
    ap.add_argument("--event", default=None, choices=tuple(EVENTS))
    a = ap.parse_args()
    {"download": download, "inventory": inventory, "geometry": geometry, "measure": measure,
     "information": information, "arcs": arcs, "scan": scan, "report": report,
     "chsh": chsh, "nuisance": nuisance}[a.command](a.event if a.command in ("arcs", "scan", "report", "chsh", "nuisance") else (a.event or "mascot"))


if __name__ == "__main__":
    main()
