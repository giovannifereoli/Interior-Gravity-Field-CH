#!/usr/bin/env python3
# ════════════════════════════════════════════════════════════════════════════════════════════
# TODO (Icarus paper)
#
# What would make the current paper hard to reject (ranked)
#  1. Forecast what the full DCAM3 set would give.  K24 Table S1 has camera states for all 97
#     frames from 395 to 3200 s, not just the 24 public ones.  Simulate centroids on that real
#     geometry and report how CH information, GM sigma and landing ellipses grow.  This turns
#     "weak result" into "here is what the archive holds", and gives a concrete reason to ask the
#     DCAM3 team for the frames.  Cheap: everything needed is in the pipeline.
#  2. Injection-recovery on the real geometry.  Draw a "true" interior from the density Monte
#     Carlo, simulate the 20 centroids, fit, and repeat ~200 times.  Show the posterior covers
#     the truth at the right rate (normalized-error consistency test).  Standard credibility
#     check for a covariance-heavy paper; validates the field-ranked prior and the
#     consider-parameter treatment.
#  3. Leave-one-boulder-out prediction on real data.  Fit B1+B2, predict B4's frames, and the
#     reverse.  If the CH-estimated field predicts the held-out boulder better than the a-priori
#     field, the information is real and not prior shaping.  Closest thing to ground truth.
#  4. CH vs spherical harmonics on the same real data.  The arcs start on the surface, inside
#     Ryugu's Brillouin sphere, where SH diverge.  Fit SH degree 4 and 8 the same way (as
#     Kikuchi 2026 did) and show where it breaks.  Core argument for CH; connects to the
#     earlier ryugu_sci_ejecta_CH.py tests.
#  5. Prior sensitivity.  Vary the correlation lengths, density contrast and cell size; report
#     how DFS, GM and the field above the crater move.  Reviewers will ask: the answer is
#     prior-dominated.
#  6. Show what the boulders actually constrain.  Map the one strongly informed direction
#     (sigma ratio 0.25) as a gravity map above the crater: "the boulders constrain one
#     pattern" made concrete instead of a number.
#
# Weaknesses to fix before submission
#  - B3 is dropped (faint after 795 s).  PSF-fit or stacked detection could recover it (~30 %
#    more data).
#  - The 3095 s frame of B4 sits in a distortion corner ~25 px off: treat it as an outlier or
#    justify it.
#  - Variance factor 0.60: the pixel sigma is too pessimistic.  Justify the weighting or
#    calibrate it.
#  - Shape model: switch the a-priori field and the terrain to the newer SPC 3M model (the one
#    the ONC backplanes use) instead of SFM 49k.
#  - Forward descent: the last ~13 min is extrapolated below the CH base plane.  Only 3-5 m
#    against the polyhedron, but say so in the paper.
# ════════════════════════════════════════════════════════════════════════════════════════════
"""
ryugu_sci_ejecta_srif.py — local gravity at the Hayabusa2 SCI site from the real
DCAM3 boulder tracks, estimated with an iterated SRIF and cylindrical harmonics.

References
  K26  Kikuchi et al. (2026), Icarus 452, 117023 — SCI ejecta, Table 1 / Table 3.
  K24  Kikuchi et al. (2024), Adv. Space Res. 74, 899 — DCAM3 camera model and
       per-image states (supplement Table S1).

Commands (in order; use the interpreter that has spiceypy, e.g. python3.12)
  download   24 DCAM3 TIFFs, K24 paper + supplement, Ryugu SPICE kernels, shape
  geometry   K24 Table S1 -> asteroid-fixed camera position, attitude, body rate
  verify     data integrity + projected shape limb on every image (pose check)
  measure    automatic boulder centroids: point-source detection, associated by
             fitting one ballistic track per boulder (no manual clicking)
  fit        batch SRIF on the centroids (see BatchSRIF): CH coefficients,
             per-image camera attitude biases, and per boulder the launch point,
             launch velocity and an empirical acceleration (no GM state)
  forward    the fitted boulders propagated past the last frame in the estimated
             CH field: landing point and its covariance, or exit from the CH domain

Model
  gravity  = cylindrical harmonics only, one cylinder on the local vertical
  at the SCI site that holds every observed arc:  c = c_nom + Q z,  z ~ N(0, I).
  c_nom is the constant-density shape model's field (GM0) refitted in CH (a-priori
  mean); Q spans what that model gets wrong: the CH refits of a Monte Carlo of
  mass-neutral density anomalies plus the bulk-density (GM) uncertainty, which
  scales the whole nominal field.  GM is therefore not a state; it is reported as
  a quantity derived from z.  The camera (spacecraft) states of K24 Table S1 are
  taken as perfect.
  Every pixel centroid enters with sigma = 1 px (unmodeled) (+) the K24
  distortion-correction error (~1 px at edge midpoints, ~4 px at corners).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "ryugu_sci"
IMG_OUT = PROJECT_DIR / "Images"
CACHE_DIR = Path.home() / ".cache" / "ryugu_sci"  # CH prior (minutes to build)
sys.path.insert(0, str(PROJECT_DIR))

# ── archive locations ────────────────────────────────────────────────────────
ROOT = "https://data.darts.isas.jaxa.jp/pub/hayabusa2"
IMAGE_ROOT = f"{ROOT}/paper/Kikuchi_2026/fig"
DEM_ROOT = f"{ROOT}/paper/Arakawa_2020/fig_2"
SHAPE_ROOT = f"{ROOT}/paper/Watanabe_2019"
CALIBRATION_PDF = "https://data.darts.isas.jaxa.jp/pub/pds4/data/hyb2/hyb2/document/paper/DCAM3-Calibration_Kikuchi_2024.pdf"
CALIBRATION_SUPPLEMENT = "https://ars.els-cdn.com/content/image/1-s2.0-S0273117724004198-mmc1.pdf"
SPICE_KERNELS = {
    "naif0012.tls": "https://naif.jpl.nasa.gov/pub/naif/pds/pds4/hyb2/hyb2_spice/spice_kernels/lsk/naif0012.tls",
    "pck00010.tpc": "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00010.tpc",
    "ryugu_v10.tpc": "https://naif.jpl.nasa.gov/pub/naif/pds/pds4/hyb2/hyb2_spice/spice_kernels/pck/ryugu_v10.tpc",
    "hyb2_ryugu_v01.tf": "https://naif.jpl.nasa.gov/pub/naif/pds/pds4/hyb2/hyb2_spice/spice_kernels/fk/hyb2_ryugu_v01.tf",
}

# ── epochs and frames (K24 Sec. 2.1, 3.1) ────────────────────────────────────
SEPARATION_UTC = "2019-04-05T02:14:25.0"  # DCAM3 separation (K24 Table 1)
SEPARATION_TO_IMPACT_S = 1305.0  # SCI impact 02:36:10 UTC (K26 Sec. 2.1)
# J2000 -> camera-centred-inertial (CCI) quaternion, scalar last, Hughes (passive)
# convention.  The PDF renders minus signs as a control byte: the 3rd one is negative.
J2000_FROM_CCI_QUAT = (0.632867, 0.491886, -0.493338, 0.337853)
NUTATION_RATE_DEG_S = -45.9  # K24 Sec. 6.1 (start value of the rate fit)
RELATIVE_SPIN_RATE_DEG_S = -8.2

# ── camera model (K24 Eqs. 17-23, Table 7) ───────────────────────────────────
CAM_FX, CAM_FY, CAM_CX, CAM_CY = 1626.28, 1627.62, 1008.78, 1001.21  # [px]
DISTORTION = (-0.4316, 0.2448, -0.0659)  # k1, k2, k3 (signs checked in the PDF bytes)
ROLL_JX, ROLL_JY = 2.5e-8, 6.288e-5  # rolling-shutter delay tau = x jx + y jy [s/px]

# ── K26 Table 1: image stem, time after impact [s], objects ─────────────────
IMAGE_TABLE = [
    ("01309.118", 4, "C"), ("01316.034", 11, "C"), ("01332.005", 27, "C"), ("01340.053", 35, "C"),
    ("01370.107", 65, "C"), ("01403.053", 98, "C"), ("01410.095", 105, "C"), ("01442.036", 137, "C"),
    ("01450.084", 145, "C"), ("01472.090", 167, "C"), ("01480.012", 175, "C"), ("01496.108", 191, "C"),
    ("01700.075", 395, "C;B1;B2;B3;B4"), ("01802.058", 497, "C"),
    ("02100.086", 795, "B1;B2;B3;B4"), ("02400.125", 1095, "B1;B2;B3;B4"),
    ("02500.096", 1195, "B2;B3;B4"), ("02800.010", 1495, "B1;B2;B3;B4"),
    ("02902.119", 1597, "B3;B4"), ("03200.021", 1895, "B1;B4"),
    ("03302.004", 1997, "B3;B4"), ("03702.015", 2397, "B3;B4"),
    ("04000.042", 2695, "B4"), ("04400.053", 3095, "B4"),
]
# K26 Table 3 (speed [m/s], elevation [deg], azimuth from N [deg]) and its 95 % half-widths.
# Used ONLY as starting values for the association: they come from these same images.
K26_LAUNCH = {
    "B1": (0.194, 41.2, 59.9, 0.003, 0.8, 2.1),
    "B2": (0.192, 36.8, 76.6, 0.006, 1.5, 1.8),
    "B3": (0.283, 51.9, 110.7, 0.002, 0.8, 0.2),
    "B4": (0.268, 41.1, 125.8, 0.001, 0.3, 0.2),
}
K26_RMS_PX = {"B1": (0.9, 1.8), "B2": (1.0, 1.3), "B3": (1.8, 1.3), "B4": (1.1, 1.0)}  # K26 Fig. 21

# ── estimator settings (batch SRIF; camera states taken as perfect) ─────────
GM0, GM_SIGMA = 30.0, 0.4  # [m^3/s^2] (Watanabe et al. 2019, as in K26): a direction of the CH prior, not a state
LAUNCH_LIFT = 0.3  # [m] nominal launch point above the mesh at the impact point (K26: t = 0)
SIG_R0 = np.array([5.0, 5.0, 1.0])  # launch-point offset, ENU [m]: anywhere in the ~15-m SCI crater
SIG_V0 = 1.0  # launch velocity per ENU axis [m/s]: uninformative
SIG_EMP = 1e-7  # constant empirical acceleration per boulder and ENU axis [m/s^2] (SRP on a 10-cm boulder ~7e-8)
SIG_ATT = 5e-4  # camera attitude bias per image and camera axis [rad] (~0.8 px)
SIGMA_UNMODELED = 1.0  # [px], K26 Sec. 3.6
MIN_FRAMES = 3  # a boulder enters the fit only with at least this many associated frames

# ── gravity: cylindrical harmonics only ─────────────────────────────────────
CH_R, CH_H = 430.0, 540.0  # cylinder on the local vertical at the site [m]: holds every observed arc
CH_ALPHA, CH_MODES = 5.0, (12, 12)  # k_mn = j_mn/(alpha R); degree m < 12, order n <= 12 (B_0n dropped)
# alpha: CH-vs-polyhedron track difference at the frame times <= 0.54 px with alpha = 5 (cond 3e10, no
# truncation); 0.6-0.9 px at alpha = 100 (cond 2e17, truncated); 0.4-4.6 px at 2; 1.9 px at 20
CH_FIT_PTS = (2500, 800)  # vacuum samples: the whole cylinder, and the first 80 m above the crater
CH_RCOND = 1e-13  # truncated SVD of the column-scaled design (alpha = 5 keeps all 276 columns)
# interior prior: mass-neutral Gaussian random density fields on 30-m cells, two correlation scales
# (sigma_rho / rho, correlation length): rubble-pile heterogeneity on boulder-pile and regional scales
MC_N, MC_CELL = 400, 30.0
MC_SCALES = ((0.15, 60.0), (0.20, 200.0))
PRIOR_TAIL = 1e-8  # prior directions ranked by FIELD variance; the dropped ones carry < this fraction of it
CH_INFORMED = 0.99  # case C estimates only the CH directions the data shrink below this posterior / prior sigma;
# the rest are consider parameters (held at the prior mean, their prior covariance carried: E = R^-1 R_c)

# ── forward propagation of the fitted boulders (command forward) ─────────────
FWD_T_MAX, FWD_DT = 8 * 3600.0, 10.0  # horizon after impact and output step [s]
FWD_T_MIN = 60.0  # [s] landing / domain-exit tests start here (every arc leaves the surface)
FWD_MC = 200  # posterior draws: Monte Carlo check of the linear landing covariance
FINAL_CASE = "C"  # the fit the forward propagation starts from


# ═══════════════════════════════════════════════════════════════════════════
# download / tables / camera geometry
# ═══════════════════════════════════════════════════════════════════════════
def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size:
        print(f"exists: {dst.name}")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "research-download/1.0"})
    print(f"download: {url}")
    try:
        with urllib.request.urlopen(req, timeout=60) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
    except (urllib.error.URLError, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed for {url}: {exc}") from exc
    tmp.replace(dst)


def _extract_pose_table(data_dir: Path) -> list[dict[str, str]]:
    """K24 supplement Table S1 (245 images) -> CSV, via pdftotext."""
    table_path = data_dir / "DCAM3_TableS1_camera_states.csv"
    if table_path.exists() and len(_load_csv(table_path)) == 245:
        return _load_csv(table_path)
    pdf = data_dir / "DCAM3-Calibration_Kikuchi_2024_supplement.pdf"
    _download(CALIBRATION_SUPPLEMENT, pdf)
    if not shutil.which("pdftotext"):
        raise RuntimeError("Install Poppler (pdftotext) to extract Table S1")
    text = subprocess.run(["pdftotext", "-raw", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    pattern = re.compile(
        r"(\d+)\s+(HY2DCAM3D_\S+)\s+(Full|Binned)\s+([ABC])\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+"
        r"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)"
    )
    rows = pattern.findall(text)
    if len(rows) != 245:
        raise RuntimeError(f"Expected 245 Table S1 rows, extracted {len(rows)}")
    fields = ("index", "image_name", "size", "type", "time_after_separation_s", "area_pct", "range_m",
              "longitude_deg", "latitude_deg", "roll_deg", "pitch_deg", "yaw_deg")
    with table_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)
    return _load_csv(table_path)


def write_tables(data_dir: Path) -> None:
    """image_metadata.csv: exact time after impact from the Table S1 epoch."""
    s1 = {r["image_name"]: r for r in _extract_pose_table(data_dir)}
    with (data_dir / "image_metadata.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "time_s", "objects", "filename"])
        for stem, t_tab, objects in IMAGE_TABLE:
            iid = f"HY2DCAM3D_{stem}_bin1_l1a"
            t = float(s1[iid]["time_after_separation_s"]) - SEPARATION_TO_IMPACT_S
            if abs(t - t_tab) > 0.51:  # K26 Table 1 rounds to 1 s
                raise RuntimeError(f"Table S1 / K26 Table 1 time mismatch for {iid}")
            w.writerow([iid, t, objects, iid + ".tiff"])


def _attitude_rate_model(rows):
    """Torque-free axisymmetric top (K24 Sec. 3.3): w = w_n L + w_b z, fitted to 1-s attitude pairs."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    rows = sorted(rows, key=lambda r: float(r["time_after_separation_s"]))
    t = np.array([float(r["time_after_separation_s"]) for r in rows])
    ang = np.array([[float(r[k]) for k in ("roll_deg", "pitch_deg", "yaw_deg")] for r in rows])
    # K24 Eq. 6: D = Rz(psi) Ry(theta) Rx(phi) is the PASSIVE CCI->camera DCM, so its
    # transpose (camera->CCI, active) is scipy's intrinsic "XYZ" with the same angles.
    rot = Rotation.from_euler("XYZ", ang, degrees=True)
    zax = rot.apply(np.tile([0.0, 0.0, 1.0], (len(rows), 1)))  # optical axis in CCI
    pairs = []
    for i in range(len(rows) - 1):
        dt = t[i + 1] - t[i]
        if 0.8 <= dt <= 1.2:  # consecutive images, 1 s apart
            pairs.append((i, rot[i].apply((rot[i].inv() * rot[i + 1]).as_rotvec() / dt)))
    l0 = zax.mean(0) / np.linalg.norm(zax.mean(0))
    x0 = np.r_[l0, np.radians([NUTATION_RATE_DEG_S, RELATIVE_SPIN_RATE_DEG_S])]

    def res(p):
        L = p[:3] / np.linalg.norm(p[:3])
        return np.concatenate([w - p[3] * L - p[4] * zax[i] for i, w in pairs])

    est = least_squares(res, x0, max_nfev=5000)
    L, wn, wb = est.x[:3] / np.linalg.norm(est.x[:3]), est.x[3], est.x[4]
    if wn > 0:  # same physical motion, sign convention of K24
        L, wn = -L, -wn
    return L, wn, wb, float(np.degrees(np.sqrt(np.mean(res(est.x) ** 2))))


def build_camera_geometry(data_dir: Path) -> None:
    """Table S1 (range, lon, lat, roll, pitch, yaw) -> asteroid-fixed pose + body rate."""
    import spiceypy as spice
    from scipy.spatial.transform import Rotation

    s1 = {r["image_name"]: r for r in _extract_pose_table(data_dir)}
    L, wn, wb, rms = _attitude_rate_model(list(s1.values()))
    spice.kclear()
    for name in SPICE_KERNELS:
        spice.furnsh(str(data_dir / "kernels" / name))
    et0 = spice.utc2et(SEPARATION_UTC)
    j2000_from_cci = Rotation.from_quat(J2000_FROM_CCI_QUAT).as_matrix()  # scipy active = passive^T
    meta = {r["image_id"]: float(r["time_s"]) for r in _load_csv(data_dir / "image_metadata.csv")}
    with (data_dir / "camera_geometry.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "time_s", "cam_x_m", "cam_y_m", "cam_z_m", "q_x", "q_y", "q_z", "q_w",
                    "omega_x_rad_s", "omega_y_rad_s", "omega_z_rad_s"])
        for stem, _, _ in IMAGE_TABLE:
            iid = f"HY2DCAM3D_{stem}_bin1_l1a"
            s = s1[iid]
            rr, lo, la = float(s["range_m"]), math.radians(float(s["longitude_deg"])), math.radians(float(s["latitude_deg"]))
            pos = rr * np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])  # AF frame
            cam_to_cci = Rotation.from_euler("XYZ", [float(s[k]) for k in ("roll_deg", "pitch_deg", "yaw_deg")], degrees=True)
            w_cci = wn * L + wb * cam_to_cci.apply([0.0, 0.0, 1.0])  # inertial rate of the camera
            w_cam = cam_to_cci.inv().apply(w_cci)  # ... in camera axes (for the rolling shutter)
            et = et0 + float(s["time_after_separation_s"])
            cam_to_af = spice.pxform("J2000", "RYUGU_FIXED", et) @ j2000_from_cci @ cam_to_cci.as_matrix()
            w.writerow([iid, meta[iid], *pos, *Rotation.from_matrix(cam_to_af).as_quat(), *w_cam])
    spice.kclear()
    print(f"camera poses for {len(IMAGE_TABLE)} images; rate model: nutation {math.degrees(wn):.2f} deg/s, "
          f"relative spin {math.degrees(wb):.2f} deg/s, residual RMS {rms:.2f} deg/s (K24: 45.9 / 8.2)")


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SPICE_KERNELS.items():
        _download(url, data_dir / "kernels" / name)
    for stem, _, _ in IMAGE_TABLE:
        fn = f"HY2DCAM3D_{stem}_bin1_l1a.tiff"
        _download(f"{IMAGE_ROOT}/{fn}", data_dir / "images" / fn)
    _download(f"{SHAPE_ROOT}/SHAPE_SFM_49k_v20180804.obj", data_dir / "SHAPE_SFM_49k_v20180804.obj")
    _download(CALIBRATION_PDF, data_dir / "DCAM3-Calibration_Kikuchi_2024.pdf")
    for fn in ("sci_impact_area_dem.tif", "sci_impact_area_dem.tfw"):  # not used by the fit
        _download(f"{DEM_ROOT}/{fn}", data_dir / fn)
    write_tables(data_dir)
    build_camera_geometry(data_dir)
    (data_dir / "sources.json").write_text(json.dumps(dict(
        images=IMAGE_ROOT, shape=SHAPE_ROOT, crater_dem=DEM_ROOT, camera_paper=CALIBRATION_PDF,
        camera_supplement=CALIBRATION_SUPPLEMENT, spice=SPICE_KERNELS,
        camera_geometry="K24 Table S1 + Ryugu SPICE frame; rolling-shutter delay from pixel (0,0) (K24 Eq. 21)",
    ), indent=2) + "\n")


# ═══════════════════════════════════════════════════════════════════════════
# camera
# ═══════════════════════════════════════════════════════════════════════════
def _rodrigues(v, rv):
    """Rotate each row of v by the rotation vector in the same row of rv."""
    th = np.linalg.norm(rv, axis=1)[:, None]
    k = np.divide(rv, th, out=np.zeros_like(rv), where=th > 0)
    c, s = np.cos(th), np.sin(th)
    return v * c + np.cross(k, v) * s + k * np.sum(k * v, axis=1, keepdims=True) * (1 - c)


class Camera:
    """K24 projection: body -> camera, rolling shutter, perspective, radial distortion."""

    def __init__(self, row: dict[str, str]):
        from scipy.spatial.transform import Rotation

        self.t = float(row["time_s"])
        self.pos = np.array([float(row[k]) for k in ("cam_x_m", "cam_y_m", "cam_z_m")])
        self.R = Rotation.from_quat([float(row[k]) for k in ("q_x", "q_y", "q_z", "q_w")]).as_matrix()  # cam -> body
        self.w = np.array([float(row[k]) for k in ("omega_x_rad_s", "omega_y_rad_s", "omega_z_rad_s")])

    def project(self, P, dth=None):
        P = np.atleast_2d(P)
        v0 = (P - self.pos) @ self.R  # body -> camera axes at the image epoch
        if dth is not None:  # attitude bias: camera turned by dth (camera axes), points by -dth
            v0 = _rodrigues(v0, np.tile(-np.asarray(dth, float), (len(v0), 1)))
        tau = np.zeros(len(P))
        for _ in range(5):  # fixed point: the delay depends on where the point lands
            v = _rodrigues(v0, -self.w[None, :] * tau[:, None])  # camera has turned by w*tau
            x, y = v[:, 0] / v[:, 2], v[:, 1] / v[:, 2]
            r2 = x * x + y * y
            f = 1 + DISTORTION[0] * r2 + DISTORTION[1] * r2**2 + DISTORTION[2] * r2**3
            u, w = CAM_FX * x * f + CAM_CX, CAM_FY * y * f + CAM_CY
            # K24 Eq. 21: delay counted from pixel (0, 0); clamped to the readout window, otherwise
            # far-off-axis points (folded by the distortion polynomial) get a spurious delay
            tau = np.clip(u, 0, 1999) * ROLL_JX + np.clip(w, 0, 1999) * ROLL_JY
        ok = (v[:, 2] > 0) & (r2 < 1.44)  # in front, inside the monotone distortion range
        return np.where(ok[:, None], np.column_stack([u, w]), np.nan)

    def jac(self, P, dth=None, h=0.05):
        """d(u, v)/d(position) by central differences, (N, 2, 3)."""
        P = np.atleast_2d(P)
        J = np.empty((len(P), 2, 3))
        for i in range(3):
            d = np.zeros(3)
            d[i] = h
            J[:, :, i] = (self.project(P + d, dth) - self.project(P - d, dth)) / (2 * h)
        return J

    def jac_att(self, P, dth, h=1e-6):
        """d(u, v)/d(attitude bias) by central differences, (N, 2, 3)."""
        P = np.atleast_2d(P)
        J = np.empty((len(P), 2, 3))
        for i in range(3):
            d = np.zeros(3)
            d[i] = h
            J[:, :, i] = (self.project(P, dth + d) - self.project(P, dth - d)) / (2 * h)
        return J


def load_cameras(data_dir: Path) -> dict[str, Camera]:
    return {r["image_id"]: Camera(r) for r in _load_csv(data_dir / "camera_geometry.csv")}


def pixel_sigma(uv):
    """1 px unmodeled (+) K24 distortion-correction error, ~(r/1000 px)^4: 1 px at edges, 4 px at corners."""
    r = np.hypot(uv[..., 0] - CAM_CX, uv[..., 1] - CAM_CY)
    return np.sqrt(SIGMA_UNMODELED**2 + (r / 1000.0) ** 8)


def read_image(data_dir: Path, iid: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(data_dir / "images" / f"{iid}.tiff"), dtype=float)


def body_mask(cam: Camera, body, dilate=15):
    """Projected silhouette of the shape model (front-facing facets), dilated."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_dilation

    tri = body.V[body.F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    front = np.einsum("ij,ij->i", cam.pos - tri.mean(1), n) > 0
    uv = cam.project(tri[front].reshape(-1, 3)).reshape(-1, 3, 2)
    im = Image.new("1", (2000, 2000), 0)
    dr = ImageDraw.Draw(im)
    for t in uv[np.isfinite(uv).all(axis=(1, 2))]:
        dr.polygon([tuple(p) for p in t], fill=1)
    m = np.asarray(im, bool)
    return binary_dilation(m, iterations=dilate) if dilate else m


# ═══════════════════════════════════════════════════════════════════════════
# verify
# ═══════════════════════════════════════════════════════════════════════════
def verify(data_dir: Path) -> None:
    from PIL import Image

    import ryugu_sci_ejecta_CH as R

    print("files")
    imgs = sorted((data_dir / "images").glob("*.tiff"))
    kinds = {(Image.open(p).mode, Image.open(p).size) for p in imgs}
    print(f"  images: {len(imgs)} (expect 24), formats {kinds}")
    s1 = _load_csv(data_dir / "DCAM3_TableS1_camera_states.csv")
    print(f"  Table S1 rows: {len(s1)} (expect 245)")
    pm = re.search(r"BODY2162173_PM\s*=\s*\(\s*\S+\s+(\S+)", (data_dir / "kernels" / "ryugu_v10.tpc").read_text())
    print(f"  ryugu_v10.tpc rotation period {360.0 / float(pm.group(1)) * 24:.5f} h (dynamics: 7.63262 h)")
    body = R.Body()
    print(f"  shape: {len(body.F)} facets, V = {body.volume / 1e9:.4f} km^3, R_B = {body.RB:.1f} m")
    cams = load_cameras(data_dir)
    print("pose check: projected shape silhouette vs. image (bright = above the Otsu threshold)")
    print(f"  {'image':>10} {'t [s]':>6} {'model on bright':>16} {'bright in model':>16}")
    tiles = []
    for iid, cam in cams.items():
        img = read_image(data_dir, iid)
        bright = img > _otsu(img)  # sky / asteroid split, robust to mostly-dark frames
        m = body_mask(cam, body, dilate=0)
        a = (m & bright).sum() / max(m.sum(), 1)  # precision of the predicted silhouette
        b = (m & bright).sum() / max(bright.sum(), 1)  # recall of the imaged asteroid
        print(f"  {iid[10:19]:>10} {cam.t:6.0f} {a:16.3f} {b:16.3f}")
        tiles.append((iid, cam, img, m))
    fig_pose(tiles, IMG_OUT / "ryugu_srif_pose_check.pdf")
    print(f"limb overlays: {IMG_OUT / 'ryugu_srif_pose_check.pdf'}")


def _otsu(img):
    """Otsu threshold of an 8-bit image."""
    h = np.bincount(np.clip(img, 0, 255).astype(int).ravel(), minlength=256).astype(float)
    w0 = np.cumsum(h); m0 = np.cumsum(h * np.arange(256)); w1 = w0[-1] - w0
    between = (m0[-1] * w0 - m0 * w0[-1]) ** 2 / np.maximum(w0 * w1, 1)  # between-class variance (scaled)
    return float(np.argmax(between))


# ═══════════════════════════════════════════════════════════════════════════
# gravity (CH only) and dynamics with variational equations
# ═══════════════════════════════════════════════════════════════════════════
class CHField:
    """
    Total-field cylindrical harmonics in one cylinder (repo convention, G.cyl_basis packing):
    U = sum_mn J_m(k_mn rho) e^{-k_mn z} [A_mn cos m phi + B_mn sin m phi], k_mn = j_mn / (alpha R),
    degree m < n_m, order n <= n_n, B_0n dropped; acceleration = +grad U.  Gradient and Hessian come
    from the raising / lowering relations (d_x +- i d_y)[J_m e^{i m phi}] = -+ k J_{m+-1} e^{i(m+-1) phi},
    so one call gives U, g and the gravity-gradient tensor of every mode (body frame).
    """

    def __init__(self, base, axes, radius, height, alpha, modes):
        from scipy.special import jn_zeros

        nm, nn = modes
        self.base, self.axes, self.radius, self.height = base, axes, radius, height  # axes: cyl -> body
        self.m = np.repeat(np.arange(nm), nn)
        self.k = np.concatenate([jn_zeros(m, nn) for m in range(nm)]) / (alpha * radius)
        trig = np.tile([0, 1], nm * nn)  # 0 = A (cos), 1 = B (sin), interleaved as in cyl_basis
        self.keep = (np.repeat(self.m, 2) > 0) | (trig == 0)  # B_0n == 0
        self.K = int(self.keep.sum())

    def _W(self, q, s):
        """Complex modes J_{m+s}(k rho) e^{i (m+s) phi} e^{-k z} at local points q, (N, nm*nn)."""
        from scipy.special import jv

        rho = np.maximum(np.hypot(q[:, 0], q[:, 1]), 1e-9)[:, None]  # floor: m = 1 on the axis
        o = self.m[None, :] + s
        return jv(o, self.k[None, :] * rho) * np.exp(1j * o * np.arctan2(q[:, 1], q[:, 0])[:, None]
                                                     - self.k[None, :] * q[:, 2:3])

    def _real(self, W):
        """complex (..., nm*nn) -> real (..., K): [Re, Im] interleaved, B_0n dropped."""
        out = np.empty(W.shape[:-1] + (2 * W.shape[-1],))
        out[..., 0::2], out[..., 1::2] = W.real, W.imag
        return out[..., self.keep]

    def eval(self, P, hess=False):
        """U (N, K), acceleration (N, 3, K) and, with hess, the gradient tensor (N, 3, 3, K)."""
        q = (np.atleast_2d(P) - self.base) @ self.axes
        k = self.k[None, :]
        W0, Wp, Wm = self._W(q, 0), self._W(q, 1), self._W(q, -1)
        g = np.stack([(Wm - Wp) * k / 2, -(Wp + Wm) * k / 2j, -k * W0], axis=1)  # local axes
        G = np.einsum("ij,njk->nik", self.axes, self._real(g))
        if not hess:
            return self._real(W0), G, None
        W2, Wm2, k2 = self._W(q, 2), self._W(q, -2), k * k
        hxx, hyy = k2 * (W2 - 2 * W0 + Wm2) / 4, -k2 * (W2 + 2 * W0 + Wm2) / 4
        hxy, hzz, hxz, hyz = k2 * (W2 - Wm2) / 4j, k2 * W0, -k * g[:, 0], -k * g[:, 1]
        H = np.stack([np.stack([hxx, hxy, hxz], 1), np.stack([hxy, hyy, hyz], 1), np.stack([hxz, hyz, hzz], 1)], 1)
        return self._real(W0), G, np.einsum("ia,nabk,jb->nijk", self.axes, self._real(H), self.axes)


class Site:
    """
    ENU frame at the SCI point, the launch point and the gravity model: CH only.
    The polyhedron (constant density, GM0) enters only through the a-priori CH
    coefficients c_nom (its field refitted in CH), the image masks and the terrain.
        c = c_nom + Q z,   z ~ N(0, I)   (Q: bulk-density + anomaly prior, ch_prior)
    GM is a linear function of z: E[GM | z] = GM0 + GM_SIGMA h.z (see gm).
    """

    def __init__(self, lat=None, lon=None):
        """lat / lon [deg] of the cylinder axis (default: the SCI point; ryugu_lowalt_CH puts one elsewhere)."""
        import ryugu_sci_ejecta_CH as R

        self.R = R
        self.lat, self.lon = (R.SCI_LAT if lat is None else lat), (R.SCI_LON if lon is None else lon)
        self.body = R.Body()  # SFM 49k, constant density scaled to GM0
        p, _ = self.body.surface_point(self.lat, self.lon)
        up, _ = self.body.mean_normal(p, 20.0)
        self.enu = R.ENU(p, up)
        self.r0 = p + LAUNCH_LIFT * up  # K26: every boulder leaves the impact point at t = 0
        self.W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) * R.OMEGA[2]  # [w x]
        self.ch = CHField(p - 1.0 * up, self.enu.E, CH_R, CH_H, CH_ALPHA, CH_MODES)  # base 1 m under the site
        self.c_nom, self.Q, self.h_gm, self.info = _cached_prior(self)  # h_gm: E[GM | z] = GM0 + GM_SIGMA h.z

    def coef(self, z):
        return self.c_nom + (self.Q[:, : len(z)] @ z if len(z) else 0.0)

    def gravity(self, P, z=()):
        return np.einsum("nik,k->ni", self.ch.eval(P)[1], self.coef(np.asarray(z)))

    def gm(self, z, Pz):
        """GM implied by the CH posterior N(z, Pz): mean, 1-sigma, and the floor left if c were exact."""
        h = self.h_gm[: len(z)]
        floor = max(1.0 - h @ h, 0.0)  # bulk density vs mass-neutral anomaly: not separable from c alone
        return GM0 + GM_SIGMA * h @ z, GM_SIGMA * math.sqrt(h @ Pz @ h + floor), GM_SIGMA * math.sqrt(floor)

    def propagate(self, x, z, times, partials=True):
        """
        One boulder arc in the rotating body frame:
            r'' = g_CH(r; c) - 2 w x v - w x (w x r) + a_emp
        x = [launch-point offset (ENU, 3), launch velocity (ENU, 3), a_emp (ENU, 3)].
        Returns positions at `times` and d(position)/d[x (9), z] (variational equations,
        exact CH gradient tensor); with partials="vel" also the velocities and their partials.
        """
        from scipy.integrate import solve_ivp

        z = np.asarray(z, float)
        nz, E, W = len(z), self.enu.E, self.W
        c = self.coef(z)
        a_emp = E @ x[6:9]
        npar = 9 + nz
        Qz = self.Q[:, :nz]

        def rhs(t, y):
            r, v = y[:3], y[3:6]
            _, G, H = self.ch.eval(r, hess=partials)
            a = G[0] @ c + a_emp - 2 * W @ v - W @ (W @ r)
            if not partials:
                return np.r_[v, a]
            S = y[6:].reshape(6, npar)
            dadp = np.zeros((3, npar))
            dadp[:, 6:9] = E  # empirical acceleration
            dadp[:, 9:] = G[0] @ Qz  # CH prior directions
            dS = np.vstack([S[3:], (H[0] @ c - W @ W) @ S[:3] - 2 * W @ S[3:] + dadp])
            return np.r_[v, a, dS.ravel()]

        y0 = np.r_[self.r0 + E @ x[:3], E @ x[3:6]]
        if partials:
            S0 = np.zeros((6, npar))
            S0[:3, :3], S0[3:, 3:6] = E, E
            y0 = np.r_[y0, S0.ravel()]
        tt = np.asarray(times, float)
        atol = np.r_[np.full(3, 1e-5), np.full(3, 1e-9), np.full(len(y0) - 6, 1e-6)]
        tu = np.unique(tt)
        sol = solve_ivp(rhs, (0.0, tu[-1]), y0, method="DOP853", rtol=1e-10, atol=atol, t_eval=tu)
        Y = sol.y[:, np.searchsorted(tu, tt)]
        pos = Y[:3].T
        if not partials:
            return pos, None
        S = Y[6:].T.reshape(len(tt), 6, npar)
        return (pos, S[:, :3]) if partials != "vel" else (pos, S[:, :3], Y[3:6].T, S[:, 3:])

    def fly(self, x, z, stop, t_max=FWD_T_MAX, dt=FWD_DT, acc=None):
        """
        One arc from launch until stop(t, r) crosses zero (terminal event, root-found) or t_max.
        acc(r) replaces the CH field (validation only).  Returns the samples every dt up to the
        event, and the event (t, r, v) or None.
        """
        from scipy.integrate import solve_ivp

        c, E, W = self.coef(np.asarray(z, float)), self.enu.E, self.W
        a_emp = E @ x[6:9]
        g = acc or (lambda r: self.ch.eval(r)[1][0] @ c)

        def rhs(t, y):
            return np.r_[y[3:], g(y[:3]) + a_emp - 2 * W @ y[3:] - W @ (W @ y[:3])]

        def event(t, y):
            return stop(t, y[:3])

        event.terminal, event.direction = True, -1
        sol = solve_ivp(rhs, (0.0, t_max), np.r_[self.r0 + E @ x[:3], E @ x[3:6]], method="DOP853", rtol=1e-10,
                        atol=np.r_[np.full(3, 1e-5), np.full(3, 1e-9)], events=event, dense_output=True)
        hit = len(sol.t_events[0]) > 0
        te = sol.t_events[0][0] if hit else sol.t[-1]
        ts = np.r_[np.arange(0.0, te, dt), te]
        ye = sol.y_events[0][0] if hit else sol.y[:, -1]
        return ts, sol.sol(ts)[:3].T, ((te, ye[:3], ye[3:]) if hit else None)


def _cached_prior(site):
    """ch_prior, cached off the synced tree; the key covers the code that computes it and its settings."""
    import hashlib
    import inspect

    src = "".join(inspect.getsource(f) for f in (CHField, _vacuum, ch_prior))
    cfg = repr((CH_R, CH_H, CH_ALPHA, CH_MODES, CH_FIT_PTS, CH_RCOND, MC_N, MC_CELL, MC_SCALES, PRIOR_TAIL, LAUNCH_LIFT,
                GM0, GM_SIGMA, site.lat, site.lon, len(site.body.F)))
    path = CACHE_DIR / f"ch_prior_{hashlib.sha1((src + cfg).encode()).hexdigest()[:12]}.npz"
    if path.exists():
        d = np.load(path)
        return d["c_nom"], d["Q"], d["h_gm"], json.loads(str(d["info"]))
    c_nom, Q, h_gm, info = ch_prior(site)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, c_nom=c_nom, Q=Q, h_gm=h_gm, info=json.dumps(info))
    return c_nom, Q, h_gm, info


def _inside(body, X, chunk=20000):
    """Inside test from the polyhedron's Laplacian: tr(grad grad U) = -4 pi G rho inside, 0 outside."""
    import ryugu_sci_ejecta_CH as R

    X = np.atleast_2d(X)
    out = np.empty(len(X), bool)
    for i in range(0, len(X), chunk):
        res = body.ev(computation_points=X[i:i + chunk], parallel=True)
        tr = np.array([r[2][0] + r[2][1] + r[2][2] for r in res])
        out[i:i + chunk] = tr < -2.0 * np.pi * R.G_SI * body.rho  # midway between inside and outside
    return out


def _vacuum(site, n, rmax, zmax, seed):
    """n points, uniform in volume, over the vacuum part of the ENU cylinder rho < rmax, 0 < z < zmax."""
    rng = np.random.default_rng(seed)
    out, got = [], 0
    while got < n:
        th, rr = rng.uniform(0, 2 * np.pi, 4 * n), rmax * np.sqrt(rng.uniform(0, 1, 4 * n))
        P = site.enu.to_body(np.column_stack([rr * np.cos(th), rr * np.sin(th), rng.uniform(0, zmax, 4 * n)]))
        P = P[~_inside(site.body, P)]
        out.append(P)
        got += len(P)
    return np.vstack(out)[:n]


def ch_prior(site):
    """
    A-priori CH model.  Mean: the constant-density polyhedron field (GM0) at vacuum
    points of the cylinder, refitted in CH (truncated SVD of the column-scaled
    acceleration design).  Covariance: what that model can get wrong -- a Monte
    Carlo of mass-neutral density fields (MC_CELL cells over the whole body; a sum
    of Gaussian-covariance random fields, MC_SCALES, by random Fourier features),
    each refitted the same way, plus the bulk density: GM_SIGMA / GM0 times the
    nominal field (exact rank-one term); c = c_nom + Q z spans that covariance.
    The directions are ranked by the variance of the FIELD they make at the fit points
    (CH coefficients span many orders of magnitude, so a ranking on the raw
    coefficients would keep big high-order coefficients and drop most of the field);
    h_gm regresses the bulk variable on z: E[eps | z] = h.z, GM = GM0 + GM_SIGMA eps.
    """
    R, body, ch = site.R, site.body, site.ch
    P = np.vstack([_vacuum(site, CH_FIT_PTS[0], CH_R, CH_H, 1), _vacuum(site, CH_FIT_PTS[1], 80.0, 60.0, 2)])
    N = len(P)
    A = ch.eval(P)[1].transpose(1, 0, 2).reshape(-1, ch.K)  # rows: ax of all points, then ay, az
    s = np.linalg.norm(A, axis=0)
    U, sv, Vt = np.linalg.svd(A / s, full_matrices=False)
    keep = sv > CH_RCOND * sv[0]
    pinv = (Vt[keep].T / sv[keep]) @ U[:, keep].T / s[:, None]  # (K, 3N)
    g = body.acc(P)
    c_nom = pinv @ g.T.ravel()
    e_nom = np.linalg.norm((A @ c_nom).reshape(3, N).T - g, axis=1) / np.linalg.norm(g, axis=1)
    # density cells (centres inside the body) and the random fields on them
    lo, hi = body.V.min(0), body.V.max(0)
    C = np.array(np.meshgrid(*[np.arange(lo[i] + MC_CELL / 2, hi[i], MC_CELL) for i in range(3)],
                             indexing="ij")).reshape(3, -1).T
    C = C[_inside(body, C)]
    rng, nf = np.random.default_rng(7), 400
    drho = np.zeros((len(C), MC_N))
    for sig, L in MC_SCALES:  # cov(d) = sig^2 exp(-d^2 / 2 L^2), random Fourier features
        for k in range(MC_N):
            drho[:, k] += sig * np.sqrt(2.0 / nf) * np.cos(C @ rng.normal(0, 1 / L, (3, nf)) + rng.uniform(0, 2 * np.pi, nf)).sum(1)
    dm = drho * body.rho * MC_CELL**3
    dm -= dm.mean(0)  # mass-neutral
    Y = np.empty((3 * N, MC_N))
    for i in range(0, N, 200):  # point-mass field of every cell at a chunk of points
        D = P[i:i + 200, None, :] - C[None]
        a = -R.G_SI * D / np.linalg.norm(D, axis=2, keepdims=True) ** 3
        for j in range(3):
            Y[j * N + i: j * N + i + len(D)] = a[:, :, j] @ dm
    Cz = pinv @ Y
    b = GM_SIGMA / GM0 * c_nom  # bulk density (GM): the whole nominal field scales
    # field coordinates of the CH range: U' A c = S V' diag(s) c (orthonormal in the field at the fit points)
    F = sv[keep, None] * Vt[keep] * s[None, :]
    Ys, fb = U[:, keep].T @ Y, F @ b
    mu, Wv = np.linalg.eigh(Ys @ Ys.T / MC_N + np.outer(fb, fb))
    mu, Wv = np.clip(mu[::-1], 0, None), Wv[:, ::-1]  # largest field variance first
    r = int(np.argmax(np.cumsum(mu) >= (1.0 - PRIOR_TAIL) * mu.sum())) + 1
    Q = ((Vt[keep].T / sv[keep]) / s[:, None]) @ (Wv[:, :r] * np.sqrt(mu[:r]))  # back to coefficients
    h_gm = Wv[:, :r].T @ fb / np.sqrt(mu[:r])
    dg = np.sqrt(np.mean(Y.reshape(3, N, MC_N) ** 2, axis=2).sum(0)) / np.linalg.norm(g, axis=1)  # anomalies only
    info = dict(pts=N, kept=int(keep.sum()), nom_med=float(np.median(e_nom)), nom_max=float(e_nom.max()),
                cells=len(C), rank=r, mc_refit=float(np.linalg.norm(A @ Cz - Y) / np.linalg.norm(Y)),
                dg_med=float(np.median(dg)), dg_max=float(dg.max()), gm_floor=float(math.sqrt(max(1 - h_gm @ h_gm, 0))))
    return c_nom, Q, h_gm, info


# ═══════════════════════════════════════════════════════════════════════════
# measure: detection + association
# ═══════════════════════════════════════════════════════════════════════════
def detect(img, mask, k_sigma=5.0):
    """Point sources on the sky: DoG peaks above k-sigma, background-subtracted centroids."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    bg = gaussian_filter(img, 6.0)
    dog = gaussian_filter(img, 1.2) - bg  # matched to ~2-4 px blurred spots
    sky = ~mask
    noise = 1.4826 * np.median(np.abs(dog[sky] - np.median(dog[sky])))
    pk = (maximum_filter(dog, 7) == dog) & (dog > k_sigma * noise) & sky
    out = []
    for y, x in zip(*np.nonzero(pk)):
        if 4 <= x < img.shape[1] - 4 and 4 <= y < img.shape[0] - 4:
            win = img[y - 4:y + 5, x - 4:x + 5] - bg[y - 4:y + 5, x - 4:x + 5]
            wgt = np.where(win > 0.3 * win.max(), win, 0.0)  # K26: locally thresholded blob
            if wgt.sum() <= 0:
                continue
            yy, xx = np.mgrid[-4:5, -4:5]
            out.append((x + (wgt * xx).sum() / wgt.sum(), y + (wgt * yy).sum() / wgt.sum(), dog[y, x] / noise))
    return np.array(out).reshape(-1, 3), noise


def _boulder_obs(data_dir):
    meta = _load_csv(data_dir / "image_metadata.csv")
    obs = {}
    for m in meta:
        for o in m["objects"].split(";"):
            if o.startswith("B"):
                obs.setdefault(o, []).append(m["image_id"])
    return obs


def k26_velocity(name):
    v, th, az = K26_LAUNCH[name][:3]
    th, az = np.radians(th), np.radians(az)
    return v * np.array([np.cos(th) * np.sin(az), np.cos(th) * np.cos(az), np.sin(th)])  # ENU


def _x9(v):
    """Local state of a ballistic track: nominal launch point, velocity v (ENU), no empirical acceleration."""
    return np.r_[np.zeros(3), v, np.zeros(3)]


def _pick(site, cams, cand, iids, t, v, gate):
    """Per frame, the candidate that is bright and close to the predicted track (within `gate` px)."""
    pos, _ = site.propagate(_x9(v), (), t, partials=False)
    pick = {}
    for i, iid in enumerate(iids):
        uv = cams[iid].project(pos[i])[0]
        c = cand[iid]
        if not np.isfinite(uv).all() or len(c) == 0:
            continue
        d = np.hypot(c[:, 0] - uv[0], c[:, 1] - uv[1])
        score = np.where(d < gate, c[:, 2] / (1 + (d / gate) ** 2), -1)  # SNR, down-weighted by distance
        j = int(np.argmax(score))
        if score[j] > 0:
            pick[iid] = c[j, :2]
    return pick


def _track_fit(site, cams, t_of, pick, v):
    """Robust (soft-L1) launch-velocity fit to picked centroids: a-priori CH field, impact point."""
    from scipy.optimize import least_squares

    ids = sorted(pick, key=t_of)
    t = np.array([t_of(i) for i in ids])
    cache = {"x": None}

    def both(vv):
        if cache["x"] is None or not np.array_equal(cache["x"], vv):
            p, dP = site.propagate(_x9(vv), (), t, partials=True)
            out, jac = [], []
            for k, iid in enumerate(ids):
                uv = cams[iid].project(p[k])[0]
                if not np.isfinite(uv).all():  # off the detector: flat penalty, no gradient
                    out.append(np.full(2, 100.0))
                    jac.append(np.zeros((2, 3)))
                    continue
                sig = pixel_sigma(uv)  # one scalar per centroid
                out.append((uv - pick[iid]) / sig)
                jac.append(np.nan_to_num(cams[iid].jac(p[k])[0] @ dP[k][:, 3:6] / sig))
            cache["x"], cache["r"], cache["J"] = vv.copy(), np.concatenate(out), np.vstack(jac)
        return cache

    # a wrong pick in a wide gate cannot drag the track (soft-L1, 2-sigma knee)
    return least_squares(lambda x: both(x)["r"], v, jac=lambda x: both(x)["J"], loss="soft_l1",
                         f_scale=2.0, x_scale=0.01).x


def _associate(site, cams, cand, iids, v, gates=(60.0, 30.0, 15.0)):
    """
    One boulder: growing window in time (fit the first k frames, gate the next on the
    prediction), then tighten the gate on all frames.  Returns the track velocity,
    the accepted picks {image: uv} (within 5 px of the final track) and the predictions.
    """
    t_of = lambda i: cams[i].t  # noqa: E731
    t = np.array([t_of(i) for i in iids])
    for k in range(2, len(iids) + 1):
        for gate in gates:  # shrinking association gate [px]
            pick = _pick(site, cams, cand, iids[:k], t[:k], v, gate)
            if len(pick) >= 2:
                v = _track_fit(site, cams, t_of, pick, v)
    for gate in (8.0, 5.0):
        pick = _pick(site, cams, cand, iids, t, v, gate)
        if len(pick) >= 2:
            v = _track_fit(site, cams, t_of, pick, v)
    pos, _ = site.propagate(_x9(v), (), t, partials=False)
    pred = {iid: cams[iid].project(pos[i])[0] for i, iid in enumerate(iids)}
    good = {iid: uv for iid, uv in pick.items() if np.hypot(*(uv - pred[iid])) < 5.0}
    return v, good, pred


def _angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def measure(data_dir: Path) -> None:
    from itertools import combinations

    from scipy.spatial.transform import Rotation

    site = Site()
    cams = load_cameras(data_dir)
    obs = {n: sorted(v, key=lambda i: cams[i].t) for n, v in _boulder_obs(data_dir).items()}
    cand = {}
    print("point sources on the sky (outside the dilated projected silhouette):")
    for iid in sorted({i for v in obs.values() for i in v}):
        c, noise = detect(read_image(data_dir, iid), body_mask(cams[iid], site.body))
        cand[iid] = c
        print(f"  {iid[10:19]}: {len(c):5d} peaks > 5 sigma, noise {noise:.2f} DN")
    # pass 1: every boulder from its K26 Table 3 velocity (start value only)
    tracks = {n: _associate(site, cams, cand, obs[n], k26_velocity(n)) for n in obs}
    # one detection belongs to one boulder: of two tracks sharing detections, the one that
    # strayed farther from its own K26 direction gives way; so does any track with < 80 % of its frames
    stray = {n: _angle(tracks[n][0], k26_velocity(n)) for n in tracks}
    redo = {n for n in tracks if len(tracks[n][1]) < 0.8 * len(obs[n])}
    for a, b in combinations(sorted(tracks), 2):
        if any(i in tracks[b][1] and np.hypot(*(tracks[a][1][i] - tracks[b][1][i])) < 2 for i in tracks[a][1]):
            redo.add(max((a, b), key=stray.get))
    anchors = [n for n in sorted(tracks) if n not in redo]
    rot = Rotation.identity()
    if len(anchors) >= 2:  # K26's local frame differs from ours: map their directions into it
        rot, _ = Rotation.align_vectors([tracks[n][0] for n in anchors], [k26_velocity(n) for n in anchors])
        print(f"anchors {anchors}; K26 -> our ENU rotation vector {np.round(rot.as_rotvec(degrees=True), 2)} deg")
    taken = {}
    for n in anchors:
        for iid, uv in tracks[n][1].items():
            taken.setdefault(iid, []).append(uv)
    for n in sorted(redo):  # pass 2: rotated K26 start, anchors' detections removed
        cn = {iid: c[[all(np.hypot(*(c[j, :2] - u)) > 3 for u in taken.get(iid, [])) for j in range(len(c))]]
              for iid, c in cand.items()}
        # the rotated start is close: tight gates keep the bright curtain particles out at 395 s
        tracks[n] = _associate(site, cams, cn, obs[n], rot.apply(k26_velocity(n)), gates=(20.0, 10.0, 6.0))
        print(f"  {n}: searched again from the rotated K26 velocity")
    rows, report = [], []
    for n in sorted(obs):
        v, good, pred = tracks[n]
        if len(good) < MIN_FRAMES:  # 2 frames = 4 equations for 3 unknowns: any pair of dots fits
            print(f"{n}: only {len(good)} frames associated -> not used")
            good = {}
        for iid in obs[n]:
            report.append((n, iid, cams[iid].t, pred[iid], good.get(iid), iid in good))
            if iid in good:
                rows.append([iid, n, *good[iid], float(pixel_sigma(good[iid]))])
        if not good:
            continue
        sp, el, az = _angles(v)
        print(f"{n}: {len(good)} of {len(obs[n])} frames (K26 used {len(obs[n])}); track {100 * sp:.2f} cm/s, "
              f"elev {el:.1f}, az {az:.1f} deg (our ENU)")
    with (data_dir / "pixel_measurements.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "object_id", "x_px", "y_px", "sigma_px"])
        w.writerows(rows)
    (data_dir / "tracks.json").write_text(json.dumps({n: list(tracks[n][0]) for n in tracks}, indent=1))
    fig_cutouts(data_dir, report, IMG_OUT / "ryugu_srif_boulder_cutouts.pdf")
    print(f"{len(rows)} centroids -> {data_dir / 'pixel_measurements.csv'}; cutouts: {IMG_OUT / 'ryugu_srif_boulder_cutouts.pdf'}")


# ═══════════════════════════════════════════════════════════════════════════
# fit: batch SRIF
# ═══════════════════════════════════════════════════════════════════════════
class BatchSRIF:
    """
    Batch square-root information filter, iterated (Gauss-Newton) on all centroids.
    State, whitened (xi ~ N(0, I) a priori; x = x0 + scale * xi):
      z (r)                  CH prior directions, c = c_nom + Q z (bulk density + anomalies;
                             omitted = the a-priori CH field held fixed).  With rot / n_est the
                             directions are rotated (z = rot z') and only the first n_est of z'
                             are estimated; the rest are consider parameters
      per image (3)          camera attitude bias, camera axes, SIG_ATT
      per boulder (9)        launch-point offset (ENU, SIG_R0), launch velocity (ENU, SIG_V0),
                             constant empirical acceleration (ENU, SIG_EMP)
    The camera (spacecraft) states are taken as perfect.  Each pass starts from the
    prior factor [I | -xi] and adds the data of one image at a time in time order with
    the triangular QR update of cov_analysis_SRIF (_qr_append); R d = b gives the step,
    halved until the MAP cost |r|^2 + |xi|^2 drops.
    """

    def __init__(self, site, cams, meas, v_start, use_ch=True, rot=None, n_est=None):
        self.site, self.cams, self.meas, self.rot = site, cams, meas, rot
        self.names = sorted({m[1] for m in meas})
        self.frames = sorted({m[0] for m in meas}, key=lambda i: cams[i].t)
        self.nz = site.Q.shape[1] if use_ch else 0  # z first: indices 0 .. nz-1
        self.i_att = {f: self.nz + 3 * k for k, f in enumerate(self.frames)}
        o = self.nz + 3 * len(self.frames)
        self.i_loc = {n: o + 9 * k for k, n in enumerate(self.names)}
        self.n = o + 9 * len(self.names)
        sc = np.ones(self.n)  # z is already whitened
        for f in self.frames:
            sc[self.i_att[f]:self.i_att[f] + 3] = SIG_ATT
        for n in self.names:
            i = self.i_loc[n]
            sc[i:i + 3], sc[i + 3:i + 6], sc[i + 6:i + 9] = SIG_R0, SIG_V0, SIG_EMP
        self.scale, self.x0 = sc, np.zeros(self.n)  # every prior mean is zero
        self.con = np.zeros(self.n, bool)  # consider states: never updated, covariance carried
        self.n_est = self.nz if rot is None else n_est  # estimated CH directions
        if rot is not None:
            self.con[n_est:self.nz] = True
        self.perm = np.r_[np.flatnonzero(~self.con), np.flatnonzero(self.con)]  # estimated first, consider last
        self.xi_start = np.zeros(self.n)
        for n in self.names:
            self.xi_start[self.i_loc[n] + 3:self.i_loc[n] + 6] = np.asarray(v_start[n]) / SIG_V0

    def unpack(self, xi):
        x = self.x0 + self.scale * xi
        return (x[:self.nz], {f: x[i:i + 3] for f, i in self.i_att.items()},
                {n: x[i:i + 9] for n, i in self.i_loc.items()})

    def linearize(self, xi):
        """Whitened residuals and Jacobian, rows grouped by image in time order."""
        z, att, loc = self.unpack(xi)
        if self.rot is not None:
            z = self.rot @ z  # rotated directions -> prior directions
        rows = {f: [] for f in self.frames}
        for n in self.names:
            mm = [m for m in self.meas if m[1] == n]
            pos, dP = self.site.propagate(loc[n], z, [self.cams[m[0]].t for m in mm])
            for k, m in enumerate(mm):
                cam, f, sig = self.cams[m[0]], m[0], m[4]
                uv = cam.project(pos[k], att[f])[0]
                Jp = cam.jac(pos[k], att[f])[0] @ dP[k]  # (2, 9 + nz): local(9), z
                h = np.zeros((2, self.n))
                i = self.i_loc[n]
                h[:, i:i + 9] = Jp[:, :9] * self.scale[i:i + 9]
                h[:, :self.nz] = Jp[:, 9:] if self.rot is None else Jp[:, 9:] @ self.rot
                h[:, self.i_att[f]:self.i_att[f] + 3] = cam.jac_att(pos[k], att[f])[0] * SIG_ATT
                rows[f].append(((np.array(m[2:4]) - uv) / sig, h / sig, (f, n, uv, sig)))
        res, H, tags, sl, k = [], [], [], [], 0
        for f in self.frames:
            sl.append(slice(k, k + 2 * len(rows[f])))
            k += 2 * len(rows[f])
            for r, h, tg in rows[f]:
                res.append(r), H.append(h), tags.append(tg)
        return np.concatenate(res), np.vstack(H), tags, sl

    def srif(self, xi, res, H, sl):
        """Prior factor, then one triangular QR update per image (columns: estimated, then consider)."""
        from cov_analysis_SRIF import _qr_append

        p = self.perm
        Rb = np.c_[np.eye(self.n), -xi[p]]  # prior: xi_true ~ N(0, I) -> I d = -xi
        for s in sl:
            Rb = _qr_append(Rb, np.c_[H[s][:, p], res[s]])
        return Rb[:, :self.n], Rb[:, self.n]

    def _step(self, R, b):
        """Gauss-Newton step of the estimated states, consider states held (d_c = 0): R_xx d_x = b_x."""
        from scipy.linalg import solve_triangular

        nx = int((~self.con).sum())
        d = np.zeros(self.n)
        d[self.perm[:nx]] = solve_triangular(R[:nx, :nx], b[:nx])
        return d

    def solve(self, iters=12, verbose=True):
        from scipy.linalg import solve_triangular

        xi = self.xi_start.copy()
        res, H, tags, sl = self.linearize(xi)
        self.res0, self.tags0 = res, tags  # prefit: the a-priori reference
        cost = res @ res + xi @ xi
        for it in range(iters):
            R, b = self.srif(xi, res, H, sl)
            step = self._step(R, b)
            fac = 1.0
            while fac > 1e-3:  # step halving on the MAP cost
                xt = xi + fac * step
                rt, Ht, tt, st = self.linearize(xt)
                ct = rt @ rt + xt @ xt
                if ct <= cost:
                    break
                fac *= 0.5
            if not ct <= cost:  # no descent even at 1/1000 of the step
                break
            xi, res, H, tags, sl, dc, cost = xt, rt, Ht, tt, st, cost - ct, ct
            if verbose:
                print(f"    iter {it + 1}: MAP cost {cost:10.3f}  pixel chi2/N {res @ res / len(res):6.3f}  |step| {fac * np.linalg.norm(step):.2e}")
            if fac * np.linalg.norm(step) < 1e-4 or dc < 1e-6 * cost:
                break
        R, _ = self.srif(xi, res, H, sl)
        nx = int((~self.con).sum())
        Ri = solve_triangular(R[:nx, :nx], np.eye(nx))
        S = -Ri @ R[:nx, nx:]  # consider sensitivity (consider prior covariance = I, whitened)
        Pp = np.eye(self.n)
        Pp[:nx, :nx] = Ri @ Ri.T + S @ S.T  # formal + consider
        Pp[:nx, nx:], Pp[nx:, :nx] = S, S.T
        cov = np.empty_like(Pp)
        cov[np.ix_(self.perm, self.perm)] = Pp
        self.cov_formal = np.zeros(self.n)
        self.cov_formal[self.perm[:nx]] = np.diag(Ri @ Ri.T)
        if self.rot is not None:  # back to the prior directions, so every consumer sees one layout
            T = np.eye(self.n)
            T[:self.nz, :self.nz] = self.rot
            xi, cov = T @ xi, T @ cov @ T.T
            self.rot = None
        self.xi, self.cov_xi, self.res, self.tags = xi, cov, res, tags
        return self

    def sigma(self):
        """Posterior 1-sigma of every state in physical units."""
        return self.scale * np.sqrt(np.diag(self.cov_xi))


def fit(data_dir: Path) -> None:
    t0 = time.time()
    sys.path.insert(0, str(PROJECT_DIR.parent))  # cov_analysis_SRIF (the repo's SRIF update)
    cams = load_cameras(data_dir)
    meas = [(r["image_id"], r["object_id"], float(r["x_px"]), float(r["y_px"]), float(r["sigma_px"]))
            for r in _load_csv(data_dir / "pixel_measurements.csv")]
    if not meas:
        raise SystemExit("pixel_measurements.csv is empty: run `measure` first")
    meas.sort(key=lambda m: (cams[m[0]].t, m[1]))
    v_start = json.loads((data_dir / "tracks.json").read_text())  # measure's ballistic tracks (start only)
    site = Site()
    pi = site.info
    print(f"gravity: CH only, cylinder R = {CH_R:.0f} m, H = {CH_H:.0f} m on the local vertical, alpha = {CH_ALPHA:g}, "
          f"modes {CH_MODES} -> K = {site.ch.K} ({pi['kept']} kept)")
    print(f"  a-priori coefficients: constant-density SFM polyhedron refitted at {pi['pts']} vacuum points, "
          f"|da|/|a| median {pi['nom_med']:.1e}, max {pi['nom_max']:.1e}")
    print(f"  interior prior: {MC_N} mass-neutral density fields on {pi['cells']} cells ({MC_CELL:.0f} m; sigma_rho, L = "
          f"{MC_SCALES}), CH refit residual {pi['mc_refit']:.1%}, anomaly |dg|/|g| median {pi['dg_med']:.2%}, max "
          f"{pi['dg_max']:.2%}; + bulk density GM {GM0} +- {GM_SIGMA} ({GM_SIGMA / GM0:.2%} of g) -> rank {pi['rank']} (field tail {PRIOR_TAIL:.0e}); GM floor with c exact {pi['gm_floor'] * GM_SIGMA:.3f}")
    print(f"data: {len(meas)} centroids, {len({m[0] for m in meas})} images, boulders {sorted({m[1] for m in meas})}")
    print(f"state priors: z ~ N(0, I), launch point {SIG_R0} m, v {SIG_V0} m/s, a_emp {SIG_EMP:.0e} m/s^2, "
          f"attitude bias {SIG_ATT:.0e} rad ({SIG_ATT * CAM_FX:.2f} px) per image")
    cases = [("A  locals + attitude, a-priori CH field", False),
             ("B  + all CH directions", True)]
    out = {}
    for label, uc in cases:
        print(f"\n{label}")
        out[label] = BatchSRIF(site, cams, meas, v_start, use_ch=uc).solve()
    # C: only the directions the data inform (from B's posterior), the rest considered
    fb = out[cases[-1][0]]
    lam, U = np.linalg.eigh(fb.cov_xi[:fb.nz, :fb.nz])  # ascending: most informed first
    k = int(np.sum(np.sqrt(np.clip(lam, 0, None)) < CH_INFORMED))
    label = f"C  {k} informed CH directions, {fb.nz - k} consider"
    print(f"\n{label} (posterior / prior sigma < {CH_INFORMED})")
    out[label] = BatchSRIF(site, cams, meas, v_start, use_ch=True, rot=U, n_est=k).solve()
    report(site, out, data_dir)
    print(f"\ntotal {time.time() - t0:.0f} s")


def _angles(v):
    sp = np.linalg.norm(v)
    return sp, np.degrees(np.arcsin(v[2] / sp)), np.degrees(np.arctan2(v[0], v[1])) % 360


def report(site, out, data_dir):
    labels = list(out)
    print("\n" + "=" * 86 + "\nRESULTS (batch SRIF, CH gravity)\n" + "=" * 86)
    print(f"{'case':<44} {'chi2/N':>7} {'RMS px':>7} {'GM implied [m^3/s^2]':>21} {'DFS CH':>7} {'DFS att':>8}")
    for lab in labels:
        f = out[lab]
        rms = math.sqrt(np.mean((f.res * np.repeat([t[3] for t in f.tags], 2)) ** 2))
        dfs = lambda i, n: n - np.trace(f.cov_xi[i:i + n, i:i + n])  # noqa: E731
        ia = f.i_att[f.frames[0]]
        gm, sg, _ = site.gm(f.xi[:f.nz], f.cov_xi[:f.nz, :f.nz])
        print(f"{lab:<44} {f.res @ f.res / len(f.res):7.3f} {rms:7.3f} {f'{gm:7.3f} +- {sg:5.3f}':>21} {dfs(0, f.nz):7.2f} "
              f"{dfs(ia, 3 * len(f.frames)):8.2f}")
    best = out[labels[-1]]
    sig = best.sigma()
    print("\nlaunch velocity (our ENU) +- 95 %; K26 Table 3 for reference (their frame):")
    print(f"{'':>4} {'case':<5} {'speed [cm/s]':>15} {'elev [deg]':>13} {'az [deg]':>14}")
    for n in best.names:
        k = K26_LAUNCH[n]
        print(f"{n:>4} {'K26':<5} {100 * k[0]:8.2f} +- {100 * k[3]:4.2f} {k[1]:6.1f} +- {k[4]:3.1f} {k[2]:7.1f} +- {k[5]:3.1f}")
        for lab in labels:
            f = out[lab]
            i = f.i_loc[n] + 3
            v = f.x0[i:i + 3] + f.scale[i:i + 3] * f.xi[i:i + 3]
            C = f.cov_xi[i:i + 3, i:i + 3] * np.outer(f.scale[i:i + 3], f.scale[i:i + 3])
            J = np.array([(np.array(_angles(v + d)) - np.array(_angles(v - d))) / 2e-6 for d in np.eye(3) * 1e-6]).T
            s = 1.96 * np.sqrt(np.diag(J @ C @ J.T))
            sp, el, az = _angles(v)
            print(f"{'':>4} {lab[:1]:<5} {100 * sp:8.2f} +- {100 * s[0]:4.2f} {el:6.1f} +- {s[1]:3.1f} {az:7.1f} +- {s[2]:3.1f}")
    print(f"\ncase {labels[-1][0]}, per boulder: launch-point offset [m] and empirical acceleration [1e-8 m/s^2], ENU, +- 1 sigma:")
    for n in best.names:
        i = best.i_loc[n]
        x = best.x0 + best.scale * best.xi
        r0 = " ".join(f"{x[i + j]:+5.1f}({sig[i + j]:.1f})" for j in range(3))
        ae = " ".join(f"{1e8 * x[i + 6 + j]:+5.1f}({1e8 * sig[i + 6 + j]:.1f})" for j in range(3))
        print(f"  {n}: r0 {r0}   a_emp {ae}")
    ia = np.array([best.i_att[f] + j for f in best.frames for j in range(3)])
    xa = (best.scale * best.xi)[ia]
    print(f"camera attitude bias: estimate RMS {np.sqrt(np.mean(xa**2)) * CAM_FX:.2f} px, posterior/prior sigma "
          f"median {np.median(sig[ia] / SIG_ATT):.2f} (prior {SIG_ATT * CAM_FX:.2f} px)")
    print(f"\nper-boulder residual RMS [px] (horizontal / vertical), case {labels[-1][0]} vs K26 Fig. 21:")
    for n in best.names:
        r = np.array([best.res[2 * i:2 * i + 2] * t[3] for i, t in enumerate(best.tags) if t[1] == n])
        print(f"  {n}: {np.sqrt(np.mean(r[:, 0] ** 2)):.2f} / {np.sqrt(np.mean(r[:, 1] ** 2)):.2f}   "
              f"(K26 {K26_RMS_PX[n][0]} / {K26_RMS_PX[n][1]}), N = {len(r)}")
    C = best.cov_xi
    om = best.res @ best.res + best.xi @ best.xi
    print(f"a-posteriori variance factor (MAP cost / {len(best.res)} data rows): {om / len(best.res):.2f}")
    if best.nz:
        Sz = C[:best.nz, :best.nz]
        gm, sg, fl = site.gm(best.xi[:best.nz], Sz)
        w = np.zeros(best.n)
        w[:best.nz] = GM_SIGMA * site.h_gm  # d(GM)/d(xi): the implied GM as a linear function of the state
        names = [f"{n} {q}" for n in best.names for q in ("aE", "aN", "aU")]
        idx = [best.i_loc[n] + 6 + j for n in best.names for j in range(3)]
        rho = (C[idx] @ w) / np.sqrt((w @ C @ w) * np.diag(C)[idx])
        print(f"implied GM {gm:.3f} +- {sg:.3f} m^3/s^2 (prior {GM0} +- {GM_SIGMA}; floor with c known exactly "
              f"{fl:.3f}: bulk density vs anomalies); max |rho| with a_emp {np.abs(rho).max():.2f} ({names[np.argmax(np.abs(rho))]})")
        if best.n_est < best.nz:
            lam = np.sqrt(np.clip(np.linalg.eigvalsh(Sz), 0, None))
            print(f"case {labels[-1][0]}: {best.n_est} CH directions estimated (posterior/prior sigma "
                  f"{', '.join(f'{v:.3f}' for v in lam[:best.n_est])}), {best.nz - best.n_est} consider")
        ratio = np.sqrt(np.diag(Sz))
        print(f"\nCH prior directions: posterior/prior sigma min {ratio.min():.3f}; {np.sum(ratio < 0.9)} of "
              f"{best.nz} below 0.9, {np.sum(ratio < 0.5)} below 0.5")
        z = best.xi[:best.nz]
        for h in (10.0, 100.0, 300.0):  # the estimated correction to the a-priori field above the crater
            P0 = site.enu.to_body(np.array([[0.0, 0.0, h]]))
            G = site.ch.eval(P0)[1][0] @ site.Q
            g0 = np.linalg.norm(site.gravity(P0)[0])
            print(f"  {h:5.0f} m above the crater: |dg| = {np.linalg.norm(G @ z) / g0:.2%} of g; "
                  f"1-sigma {np.sqrt(np.diag(G @ Sz @ G.T)).max() / g0:.2%} (prior {np.sqrt(np.diag(G @ G.T)).max() / g0:.2%})")
    outdir = data_dir / "fit"
    outdir.mkdir(exist_ok=True)
    for lab, f in out.items():
        np.savez_compressed(outdir / f"srif_case{lab[0]}.npz", xi=f.xi, cov_xi=f.cov_xi, x0=f.x0, scale=f.scale,
                            c_nom=site.c_nom, Q=site.Q if f.nz else np.zeros((site.ch.K, 0)), res=f.res,
                            frames=np.array(f.frames), names=np.array(f.names), nz=f.nz, n_est=f.n_est)
    with (outdir / f"residuals_case{labels[-1][0]}.csv").open("w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["image_id", "object_id", "du_px", "dv_px", "sigma_px"])
        for i, t in enumerate(best.tags):
            w.writerow([t[0], t[1], *(best.res[2 * i:2 * i + 2] * t[3]), t[3]])
    figs = {"residuals": lambda p: fig_residuals(best, p), "trajectories": lambda p: fig_trajectories(site, best, p),
            "gm_ch": lambda p: fig_gm_ch(site, out, p),
            "ch_coefficients": lambda p: fig_ch_coefficients(site, best, p), "field": lambda p: fig_field(site, out, p),
            "ch_validation": lambda p: fig_ch_validation(site, best, p)}
    for k, fn in figs.items():
        fn(IMG_OUT / f"ryugu_srif_{k}.pdf")
    print(f"saved: {outdir}/ (npz per case, residuals_case{labels[-1][0]}.csv); figures {IMG_OUT}/ryugu_srif_{{{','.join(figs)}}}.pdf")


# ═══════════════════════════════════════════════════════════════════════════
# forward: the fitted boulders past the last frame, in the estimated CH field
# ═══════════════════════════════════════════════════════════════════════════
def _terrain(site):
    """Terrain height z(E, N) over the CH footprint (shape model as geometry only) and its interpolator."""
    from scipy.interpolate import RegularGridInterpolator

    g, H = site.R.height_map(site.body, site.enu, half=CH_R + 20.0, step=4.0, top=CH_H)
    return g, H, RegularGridInterpolator((g, g), H, bounds_error=False, fill_value=np.nan)


def _stop(site, terr):
    """stop(t, r) > 0 while the arc is above the terrain and inside the CH cylinder (radius, top)."""
    base, axes = site.ch.base, site.ch.axes

    def stop(t, r):
        if t < FWD_T_MIN:
            return 1.0
        q, ql = site.enu.to_enu(r)[0], (r - base) @ axes
        dom = min(CH_R - math.hypot(ql[0], ql[1]), CH_H - ql[2])
        hab = q[2] - terr(q[None, :2])[0]
        return min(dom, hab) if np.isfinite(hab) else dom

    return stop


def _kind(site, terr, r):
    q = site.enu.to_enu(r)[0]
    return "land" if abs(q[2] - terr(q[None, :2])[0]) < 1e-3 else "exit"


def forward(data_dir: Path) -> None:
    """
    Every fitted boulder (FINAL_CASE: informed CH directions + consider, attitude, locals) propagated in the
    CH field until it reaches the terrain (landing) or leaves the CH cylinder; the shape model
    enters only as the terrain that ends an arc.  Landing point and time get the linear
    covariance (posterior covariance through the variational equations, projected on the
    terrain along the velocity) and a Monte Carlo check on posterior draws.  An exit gets the
    inertial two-body energy with the implied GM (far field: escape test only).  Validation:
    the same initial state in the constant-density polyhedron vs the a-priori CH (GM0).
    """
    t0 = time.time()
    site = Site()
    d = np.load(data_dir / "fit" / f"srif_case{FINAL_CASE}.npz")
    nz, names, nf = int(d["nz"]), [str(n) for n in d["names"]], len(d["frames"])
    xi, C, x0, sc = d["xi"], d["cov_xi"], d["x0"], d["scale"]
    x, o, E, W = x0 + sc * xi, nz + 3 * nf, site.enu.E, site.W
    g, H, terr = _terrain(site)
    stop = _stop(site, terr)
    rng = np.random.default_rng(11)
    draws = xi + rng.standard_normal((FWD_MC, len(xi))) @ np.linalg.cholesky(C + 1e-12 * np.eye(len(C))).T
    gm = site.gm(x[:nz], C[:nz, :nz])[0]
    cams = load_cameras(data_dir)
    tobs = {n: np.array(sorted(cams[r["image_id"]].t for r in _load_csv(data_dir / "pixel_measurements.csv")
                               if r["object_id"] == n)) for n in names}
    out = {}
    print(f"forward: CH only, cylinder R = {CH_R:.0f} m, top {CH_H:.0f} m; stop at the terrain or the cylinder wall/top; "
          f"{FWD_MC} posterior draws")
    for k, n in enumerate(names):
        il = o + 9 * k
        loc = x[il:il + 9]
        ts, P, ev = site.fly(loc, x[:nz], stop)
        r = dict(t=ts, q=site.enu.to_enu(P), kind=None)
        if ev is None:
            print(f"  {n}: no event within {FWD_T_MAX / 3600:.0f} h")
            out[n] = r
            continue
        te, re, ve = ev
        kind = _kind(site, terr, re)
        _, dP, _, dV = site.propagate(loc, x[:nz], [te], partials="vel")
        J = np.zeros((6, len(xi)))  # d(position, velocity at te) / d(whitened state)
        J[:3, il:il + 9], J[:3, :nz] = dP[0][:, :9] * sc[il:il + 9], dP[0][:, 9:]
        J[3:, il:il + 9], J[3:, :nz] = dV[0][:, :9] * sc[il:il + 9], dV[0][:, 9:]
        qe, ve_enu = site.enu.to_enu(re)[0], E.T @ ve
        r.update(kind=kind, te=te, qe=qe, ve=ve_enu)
        if kind == "land":
            h = 2.0  # terrain normal from the height map
            zt = terr(qe[:2] + np.array([[h, 0], [-h, 0], [0, h], [0, -h]]))
            nrm = np.array([-(zt[0] - zt[1]) / (2 * h), -(zt[2] - zt[3]) / (2 * h), 1.0])
            nrm /= np.linalg.norm(nrm)
            M = np.eye(3) - np.outer(ve_enu, nrm) / (nrm @ ve_enu)  # slide along v onto the terrain plane
            Jq = M @ E.T @ J[:3]
            r.update(Cq=Jq @ C @ Jq.T, st=math.sqrt((nrm @ E.T @ J[:3]) @ C @ (nrm @ E.T @ J[:3])) / abs(nrm @ ve_enu))
        else:  # exit through the wall (radial normal) or the top (axis)
            ql = (re - site.ch.base) @ site.ch.axes
            wall = CH_R - math.hypot(ql[0], ql[1]) < CH_H - ql[2]
            nrm = E.T @ site.ch.axes @ (np.r_[ql[:2] / math.hypot(ql[0], ql[1]), 0.0] if wall else np.r_[0.0, 0.0, 1.0])
            M = np.eye(3) - np.outer(ve_enu, nrm) / (nrm @ ve_enu)
            Jq = M @ E.T @ J[:3]
            vin = ve + np.cross(site.R.OMEGA, re)  # inertial velocity at the exit
            r.update(Cq=Jq @ C @ Jq.T, st=math.sqrt((nrm @ E.T @ J[:3]) @ C @ (nrm @ E.T @ J[:3])) / abs(nrm @ ve_enu),
                     energy=0.5 * vin @ vin - gm / np.linalg.norm(re))
        # what drives the event uncertainty: launch state / a_emp (locals) vs gravity (CH z), linear
        Jl, Jz = Jq.copy(), Jq.copy()
        Jl[:, :nz], Jz[:, nz:] = 0.0, 0.0
        r["split"] = [math.sqrt(np.trace((Jx @ C @ Jx.T)[:2, :2])) for Jx in (Jl, Jz)]
        mc = []  # Monte Carlo on the posterior
        for dr in draws:
            xd = x0 + sc * dr
            _, _, evd = site.fly(xd[il:il + 9], xd[:nz], stop)
            if evd is not None:
                vin = evd[2] + np.cross(site.R.OMEGA, evd[1])  # two-body energy: meaningful for exits only
                mc.append((evd[0], *site.enu.to_enu(evd[1])[0], _kind(site, terr, evd[1]) == "land",
                           0.5 * vin @ vin - gm / np.linalg.norm(evd[1])))
        r["mc"] = np.array(mc)
        # representation check: a-priori CH vs constant-density polyhedron, same initial state
        tc, Pc, evc = site.fly(loc, (), stop)
        tp, Pp, evp = site.fly(loc, (), stop, acc=lambda rr: site.body.acc(rr[None])[0])
        r["dval"] = (np.linalg.norm(site.enu.to_enu(evc[1])[0] - site.enu.to_enu(evp[1])[0]) if evc and evp else np.nan,
                     (evc[0] - evp[0]) if evc and evp else np.nan)
        out[n] = r
        sq = np.sqrt(np.diag(r["Cq"]))
        m = r["mc"]
        land = m[:, 4] > 0.5 if len(m) else np.array([], bool)
        txt = (f"  {n}: {kind:4s} t = {te / 3600:5.2f} h +- {r['st'] / 60:4.1f} min; ENU ({qe[0]:6.1f}, {qe[1]:6.1f}, {qe[2]:6.1f}) m "
               f"+- ({sq[0]:5.1f}, {sq[1]:5.1f}, {sq[2]:5.1f}); |v| {100 * np.linalg.norm(ve_enu):5.2f} cm/s")
        if kind == "exit":
            txt += f"; two-body energy {r['energy']:+.2e} m^2/s^2 ({'escaping' if r['energy'] > 0 else 'bound'})"
        print(txt)
        print(f"      linear horizontal 1-sigma (RSS) from the locals {r['split'][0]:.1f} m, from the CH field {r['split'][1]:.1f} m")
        if len(m):
            sel = land if kind == "land" else ~land
            mq = m[sel]
            print(f"      MC: {land.sum()} land / {(~land).sum()} exit of {len(m)}; exits with E > 0: {np.sum(~land & (m[:, 5] > 0))}; "
                  f"{kind} draws: median {np.median(mq[:, 1:4], 0).round(1)}, 1-sigma {mq[:, 1:4].std(0, ddof=1).round(1)} m, "
                  f"t {np.median(mq[:, 0]) / 3600:.2f} h +- {mq[:, 0].std(ddof=1) / 60:.1f} min")
        print(f"      a-priori CH vs polyhedron (same state): event point {r['dval'][0]:.1f} m, time {r['dval'][1]:+.0f} s")
    res = {n: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if k not in ("t", "q")}
           for n, r in out.items()}
    (data_dir / "fit" / "forward.json").write_text(json.dumps(res, indent=1, default=float))
    fig_forward(out, g, H, tobs, IMG_OUT / "ryugu_srif_forward.pdf")
    print(f"saved: {data_dir / 'fit' / 'forward.json'}, {IMG_OUT / 'ryugu_srif_forward.pdf'}  ({time.time() - t0:.0f} s)")


# ═══════════════════════════════════════════════════════════════════════════
# figures: the conventions of cylinder_mass_estimation_GLOBAL / _pt2
# (shared rcParams and FONT_SCALE, titled small multiples, corner boxes, dotted
#  grids, one legend under the figure, OneDrive-safe G._savefig, vector PDF)
# ═══════════════════════════════════════════════════════════════════════════
BOULDER_STYLE = {"B1": ("#0072B2", "o"), "B2": ("#D55E00", "s"), "B3": ("#009E73", "^"), "B4": ("#CC79A7", "D")}
DET_COLOR = "#F0E442"  # detected centroid on grey images
LIMB_COLOR = "#D55E00"
STRUCT_COLOR = "#882255"  # structural elements (cylinder), as in GLOBAL
CH_VIOLET = "#5D3A9B"  # CH, as in GLOBAL


def _style():
    """Agg backend + the shared rcParams of cylinder_mass_estimation_GLOBAL; returns (plt, G, FONT_SCALE)."""
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(PROJECT_DIR.parent))
    import cylinder_mass_estimation_GLOBAL as G
    import matplotlib.pyplot as plt

    return plt, G, G.FONT_SCALE


def _save(G, plt, fig, path):
    G._savefig(fig, str(path), bbox_inches="tight")
    plt.close(fig)


def _grid(ax):
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.set_axisbelow(True)


def _box(ax, txt, fs, where="ul"):
    """Numbers in a white corner box (pt2 style)."""
    x, ha = (0.03, "left") if where[1] == "l" else (0.97, "right")
    y, va = (0.96, "top") if where[0] == "u" else (0.04, "bottom")
    ax.text(x, y, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=7.0 * fs, linespacing=1.32,
            bbox=dict(fc="white", ec="0.8", lw=0.5, alpha=0.92, pad=2.5), zorder=10)


def _legend_below(fig, handles, labels, fs, ncol=None, bottom=0.11, tight=True):
    if tight:
        fig.tight_layout(rect=[0, bottom, 1, 1])
    else:  # hand-built gridspec: tight_layout would ignore it
        fig.subplots_adjust(left=0.08, right=0.985, top=0.95, bottom=bottom)
    fig.legend(handles, labels, loc="lower center", ncol=ncol or len(labels), frameon=False, fontsize=9 * fs,
               bbox_to_anchor=(0.5, 0.005))


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(which="both", length=0)


def _handle(plt, **kw):
    from matplotlib.lines import Line2D

    return Line2D([], [], **kw)


def fig_pose(tiles, path, ncol=6):
    """Every frame with the projected shape-model limb (pose check)."""
    from PIL import Image

    plt, G, fs = _style()
    nrow = math.ceil(len(tiles) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(11.4, 2.15 * nrow))
    for ax, (iid, cam, img, m) in zip(axs.flat, tiles):
        small = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((500, 500), Image.BILINEAR), float)
        ms = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((500, 500), Image.NEAREST)) > 127
        ax.imshow(small, cmap="gray", vmin=np.percentile(small, 1), vmax=small.max(), interpolation="nearest")
        if ms.any():
            ax.contour(ms, levels=[0.5], colors=LIMB_COLOR, linewidths=0.9)
        ax.set_title(f"{cam.t:.0f} s", fontsize=9 * fs, pad=3)
        _bare(ax)
    for ax in axs.flat[len(tiles):]:
        ax.axis("off")
    _legend_below(fig, [_handle(plt, color=LIMB_COLOR, lw=1.5)], ["Projected Shape-Model Limb (K24 Camera States)"], fs,
                  bottom=0.04)
    _save(G, plt, fig, path)


def fig_cutouts(data_dir, report, path, half=24):
    """Boulder x frame cutouts: final predicted position and associated centroid."""
    plt, G, fs = _style()
    names = sorted({r[0] for r in report if r[5]})  # boulders that enter the fit
    ncol = max(sum(r[0] == n for r in report) for n in names)
    fig, axs = plt.subplots(len(names), ncol, figsize=(12.0, 1.2 * len(names) + 0.8), squeeze=False)
    imgs = {}
    for i, n in enumerate(names):
        rows = [r for r in report if r[0] == n]
        col, _ = BOULDER_STYLE[n]
        for j, ax in enumerate(axs[i]):
            _bare(ax)
            if j >= len(rows) or not np.isfinite(rows[j][3]).all():
                ax.axis("off")
                continue
            _, iid, t, uv, meas, got = rows[j]
            img = imgs.setdefault(iid, np.pad(read_image(data_dir, iid), half, constant_values=np.nan))
            cx, cy = int(round(uv[0])), int(round(uv[1]))
            sub = img[cy:cy + 2 * half + 1, cx:cx + 2 * half + 1]  # padded: centred even at the frame edge
            lo, hi = np.nanpercentile(sub, [2, 99.8])
            ax.set_facecolor("k")
            ax.imshow(sub, cmap="gray", vmin=lo, vmax=max(hi, lo + 1), interpolation="nearest",
                      extent=(cx - half - 0.5, cx + half + 0.5, cy + half + 0.5, cy - half - 0.5))
            ax.add_patch(plt.Circle(uv, 5.0, fill=False, ec=col, lw=1.3))
            if got:
                ax.plot(*meas, "x", color=DET_COLOR, ms=7, mew=1.4)
            ax.set_title(f"{t:.0f} s", fontsize=8 * fs, pad=2)
        axs[i, 0].set_ylabel(n, fontsize=10 * fs, color=col, rotation=0, ha="right", va="center", labelpad=8)
    hs = [_handle(plt, ls="", marker="o", mfc="none", mec="0.3", ms=10, mew=1.3),
          _handle(plt, ls="", marker="x", color=DET_COLOR, mec="0.2", ms=8, mew=1.6)]
    _legend_below(fig, hs, ["Fitted Track (Final Prediction)", "Associated Centroid"], fs, bottom=0.12)
    _save(G, plt, fig, path)


def _arcs(site, f, z=None, dt=5.0):
    """Posterior arc of every boulder (ENU), dense and at its observation epochs."""
    zz, _, loc = f.unpack(f.xi)
    out = {}
    for n in f.names:
        to = np.array(sorted(f.cams[m[0]].t for m in f.meas if m[1] == n))
        tt = np.arange(0.0, to.max() + dt, dt)
        tt[0] = 0.5
        p, _ = site.propagate(loc[n], zz if z is None else z, np.r_[tt, to], partials=False)
        q = site.enu.to_enu(p)
        out[n] = (tt, q[:len(tt)], to, q[len(tt):])
    return out


def fig_trajectories(site, f, path):
    """(a) top view over the terrain, (b) height vs horizontal distance; CH cylinder outlined."""
    plt, G, fs = _style()
    arcs = _arcs(site, f)
    g, H = site.R.height_map(site.body, site.enu, half=CH_R + 20.0, step=5.0, top=CH_H)
    H = np.where(np.isfinite(H), H, np.nan)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.6), gridspec_kw=dict(width_ratios=[1.0, 1.1]))
    lv = np.arange(50 * math.floor(np.nanmin(H) / 50), 50 * math.ceil(np.nanmax(H) / 50) + 1, 50.0)  # round 50-m levels
    cf = a.contourf(g, g, H.T, levels=lv, cmap="Greys_r")
    cb = fig.colorbar(cf, ax=a, fraction=0.046, pad=0.03)
    cb.set_label(r"Terrain Height $z$ [m]", fontsize=10 * fs)
    th = np.linspace(0, 2 * np.pi, 361)
    a.plot(CH_R * np.cos(th), CH_R * np.sin(th), "--", color=STRUCT_COLOR, lw=1.4)
    b.add_patch(plt.Rectangle((0, 0), CH_R, CH_H, fill=False, ls="--", ec=STRUCT_COLOR, lw=1.4))
    for n, (tt, q, to, qo) in arcs.items():
        col, mk = BOULDER_STYLE[n]
        a.plot(q[:, 0], q[:, 1], color=col, lw=2.0)
        a.plot(qo[:, 0], qo[:, 1], mk, color=col, ms=6.5, mec="k", mew=0.5)
        az = math.atan2(q[-1, 1], q[-1, 0])  # terrain under the arc's azimuth
        rr = np.linspace(0, CH_R, 150)
        ix = np.clip(np.round((rr * math.cos(az) + g[-1]) / (g[1] - g[0])).astype(int), 0, len(g) - 1)
        iy = np.clip(np.round((rr * math.sin(az) + g[-1]) / (g[1] - g[0])).astype(int), 0, len(g) - 1)
        b.plot(rr, H[ix, iy], ":", color=col, lw=1.4)
        b.plot(np.hypot(q[:, 0], q[:, 1]), q[:, 2], color=col, lw=2.0)
        b.plot(np.hypot(qo[:, 0], qo[:, 1]), qo[:, 2], mk, color=col, ms=6.5, mec="k", mew=0.5)
    for ax in (a, b):
        ax.plot(0, 0, "*", color="k", ms=13, mec="w", mew=0.6, zorder=6)
        _grid(ax)
    a.set_xlim(-CH_R - 20, CH_R + 20)
    a.set_ylim(-CH_R - 20, CH_R + 20)
    a.set_aspect("equal")
    a.set_xlabel(r"East $E$ [m]", fontsize=10 * fs)
    a.set_ylabel(r"North $N$ [m]", fontsize=10 * fs)
    a.set_title("Top View, Local ENU at the SCI Site", fontsize=10.5 * fs)
    b.set_xlim(0, CH_R + 20)
    b.set_ylim(min(-60.0, np.nanmin(H) * 0.3), CH_H + 25)
    b.set_xlabel(r"Horizontal Distance $\rho$ [m]", fontsize=10 * fs)
    b.set_ylabel(r"Height $z$ [m]", fontsize=10 * fs)
    b.set_title("Side View (Range vs. Height)", fontsize=10.5 * fs)
    hs = [_handle(plt, color=BOULDER_STYLE[n][0], marker=BOULDER_STYLE[n][1], mec="k", mew=0.5, lw=2.0, ms=6.5) for n in arcs]
    hs += [_handle(plt, color=STRUCT_COLOR, ls="--", lw=1.4), _handle(plt, color="0.3", ls=":", lw=1.4),
           _handle(plt, ls="", marker="*", color="k", ms=12)]
    _legend_below(fig, hs, [f"{n} (Fitted Arc, Observed Epochs)" for n in arcs] + ["CH Cylinder", "Terrain Under Each Arc",
                                                                                  "Impact Point"], fs, ncol=3, bottom=0.15)
    _save(G, plt, fig, path)


def fig_residuals(f, path):
    """
    One row per boulder: prefit (a-priori reference: ballistic start, a-priori CH field, no attitude
    bias) and postfit residuals vs time, sample u and line v, with the prefit and postfit histograms
    (normal fit) and the RMS / mean of each.
    """
    plt, G, fs = _style()
    names = list(f.names)
    fig = plt.figure(figsize=(12.6, 3.1 * len(names) + 1.2))
    gs = fig.add_gridspec(len(names), 3, width_ratios=[4.0, 1.25, 1.25], wspace=0.07, hspace=0.16)
    mk_c = {0: "o", 1: "^"}  # sample u, line v
    for r, n in enumerate(names):
        col, _ = BOULDER_STYLE[n]
        ax = fig.add_subplot(gs[r, 0])
        hp, hq = fig.add_subplot(gs[r, 1], sharey=ax), fig.add_subplot(gs[r, 2], sharey=ax)
        data = {}
        for kind, res, tags in (("pre", f.res0, f.tags0), ("post", f.res, f.tags)):
            idx = [i for i, t in enumerate(tags) if t[1] == n]
            t = np.array([f.cams[tags[i][0]].t for i in idx]) / 60.0
            sig = np.array([tags[i][3] for i in idx])
            px = np.array([res[2 * i:2 * i + 2] for i in idx]) * sig[:, None]  # (N, 2) [px]
            data[kind] = (t, px, sig)
        lim = 1.15 * max(np.abs(data["pre"][1]).max(), np.abs(data["post"][1]).max(), 1.0)
        for kind, dx in (("pre", -0.18), ("post", 0.18)):  # small time offset: pre / post side by side
            t, px, sig = data[kind]
            for c in (0, 1):
                if kind == "pre":
                    ax.plot(t + dx, px[:, c], mk_c[c], ms=7, mfc="w", mec="0.45", mew=1.2, zorder=3)
                else:
                    ax.errorbar(t + dx, px[:, c], yerr=sig, fmt=mk_c[c], color=col, ms=7, mec="k", mew=0.5,
                                elinewidth=1.0, capsize=2.5, zorder=4)
        ax.axhline(0, color="0.4", lw=0.9)
        ax.set_ylim(-lim, lim)
        ax.set_ylabel(f"{n} Residual [px]", fontsize=10 * fs, color=col)
        _grid(ax)
        bins = np.linspace(-lim, lim, 13)
        yy = np.linspace(-lim, lim, 300)
        lines = []
        for hx, kind, fc, name in ((hp, "pre", "0.75", "prefit"), (hq, "post", col, "postfit")):
            v = data[kind][1].ravel()
            hx.hist(v, bins=bins, orientation="horizontal", color=fc, alpha=0.8, edgecolor="k", lw=0.4)
            mu, sd = v.mean(), v.std(ddof=1)
            hx.plot(len(v) * (bins[1] - bins[0]) * np.exp(-0.5 * ((yy - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)),
                    yy, color="k", lw=1.2)
            hx.tick_params(labelleft=False)
            hx.xaxis.set_major_locator(plt.MaxNLocator(nbins=3, integer=True))
            _grid(hx)
            lines.append(f"{name}: RMS {math.sqrt(np.mean(v**2)):.2f} px, $\\mu$ ${mu:+.2f}$ px")
        _box(ax, "\n".join(lines), fs, "ll")
        if r == 0:
            ax.set_title("Residuals vs. Time (Open: Prefit, Filled: Postfit)", fontsize=10.5 * fs)
            hp.set_title("Prefit", fontsize=10.5 * fs)
            hq.set_title("Postfit", fontsize=10.5 * fs)
        if r < len(names) - 1:
            for a_ in (ax, hp, hq):
                a_.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Time After Impact [min]", fontsize=10 * fs)
            hp.set_xlabel("Count", fontsize=10 * fs)
            hq.set_xlabel("Count", fontsize=10 * fs)
    hs = [_handle(plt, ls="", marker="o", mfc="w", mec="0.45", mew=1.2, ms=7),
          _handle(plt, ls="", marker="o", color="0.35", mec="k", mew=0.5, ms=7),
          _handle(plt, ls="", marker="o", color="0.6", ms=7), _handle(plt, ls="", marker="^", color="0.6", ms=7),
          _handle(plt, color="k", lw=1.2)]
    _legend_below(fig, hs, ["Prefit", r"Postfit ($\pm 1\sigma$)", "Sample $u$", "Line $v$", "Normal Fit"], fs,
                  bottom=0.115, tight=False)
    _save(G, plt, fig, path)

def _poly_track(site, x, times):
    """The same arc in the constant-density polyhedron field, GM0 (validation only: the filter never uses it)."""
    from scipy.integrate import solve_ivp

    E, W = site.enu.E, site.W

    def rhs(t, y):
        return np.r_[y[3:], site.body.acc(y[:3])[0] + E @ x[6:9] - 2 * W @ y[3:] - W @ (W @ y[:3])]

    tu = np.unique(times)
    sol = solve_ivp(rhs, (0.0, tu[-1]), np.r_[site.r0 + E @ x[:3], E @ x[3:6]], method="DOP853", rtol=1e-10,
                    atol=1e-9, t_eval=tu)
    return sol.y[:3, np.searchsorted(tu, times)].T


def fig_ch_validation(site, f, path):
    """Nominal CH vs the constant-density polyhedron: (a) field error in the vertical plane of the longest arc, (b) tracks in pixels."""
    from matplotlib.colors import LogNorm

    plt, G, fs = _style()
    arcs = _arcs(site, f, z=())
    nref = max(arcs, key=lambda n: arcs[n][0][-1])
    q = arcs[nref][1]
    az = math.atan2(q[-1, 1], q[-1, 0])
    u = np.array([math.cos(az), math.sin(az), 0.0])
    s, zz = np.linspace(-CH_R, CH_R, 87), np.linspace(-80.0, CH_H, 63)
    S2, Z2 = np.meshgrid(s, zz)
    P = site.enu.to_body(np.column_stack([S2.ravel() * u[0], S2.ravel() * u[1], Z2.ravel()]))
    out = _inside(site.body, P)
    err = np.full(len(P), np.nan)
    gp = site.body.acc(P[~out])
    err[~out] = np.linalg.norm(site.gravity(P[~out]) - gp, axis=1) / np.linalg.norm(gp, axis=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw=dict(width_ratios=[1.3, 1.0]))
    im = a.pcolormesh(s, zz, err.reshape(S2.shape), norm=LogNorm(1e-5, 1e-1), cmap="Purples", shading="nearest",
                       edgecolors="face", linewidth=0, rasterized=True)  # no cell seams in the PDF
    cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.02)
    cb.set_label(r"$|\mathbf{a}_{\rm CH}-\mathbf{a}_{\rm poly}|\,/\,|\mathbf{a}_{\rm poly}|$  [-]", fontsize=10 * fs)
    a.contourf(s, zz, out.reshape(S2.shape).astype(float), levels=[0.5, 1.5], colors=["0.55"])
    a.plot([-CH_R, -CH_R, CH_R, CH_R], [zz[0], CH_H, CH_H, zz[0]], "--", color=STRUCT_COLOR, lw=1.4)
    for n, (tt, qq, to, qo) in arcs.items():  # every arc, projected on this plane
        a.plot(qq @ u, qq[:, 2], color=BOULDER_STYLE[n][0], lw=2.0)
    a.set_aspect("equal")
    a.set_xlim(s[0], s[-1])
    a.set_ylim(zz[0], zz[-1])
    a.set_xlabel(f"Distance Along the {nref} Azimuth [m]", fontsize=10 * fs)
    a.set_ylabel(r"Height $z$ [m]", fontsize=10 * fs)
    a.set_title("Field Error, Vertical Plane", fontsize=10.5 * fs)
    _, _, loc = f.unpack(f.xi)
    dmax = 0.0
    for n in f.names:
        col, mk = BOULDER_STYLE[n]
        mm = sorted([m for m in f.meas if m[1] == n], key=lambda m: f.cams[m[0]].t)
        t = np.array([f.cams[m[0]].t for m in mm])
        pc, _ = site.propagate(loc[n], (), t, partials=False)  # a-priori CH: representation error only
        pp = _poly_track(site, loc[n], t)
        d = [np.hypot(*(f.cams[m[0]].project(pc[k])[0] - f.cams[m[0]].project(pp[k])[0])) for k, m in enumerate(mm)]
        dmax = max(dmax, max(d))
        b.plot(t / 60.0, d, mk + "-", color=col, ms=6.5, mec="k", mew=0.5, lw=1.4)
    b.axhline(1.0, color="0.35", lw=1.0, ls="--")
    b.set_yscale("log")
    b.set_ylim(1e-3, 3)
    b.set_xlabel("Time After Impact [min]", fontsize=10 * fs)
    b.set_ylabel("Track Difference at the Frames [px]", fontsize=10 * fs)
    b.set_title("CH vs. Polyhedron, Image Plane", fontsize=10.5 * fs)
    _box(b, f"max {dmax:.2f} px", fs, "lr")
    _grid(b)
    hs = [_handle(plt, color=BOULDER_STYLE[n][0], marker=BOULDER_STYLE[n][1], mec="k", mew=0.5, lw=1.6, ms=6.5) for n in f.names]
    hs += [_handle(plt, color=STRUCT_COLOR, ls="--", lw=1.4), _handle(plt, color="0.35", ls="--", lw=1.0)]
    _legend_below(fig, hs, list(f.names) + ["CH Cylinder", r"$1\sigma$ Centroid Noise"], fs, bottom=0.12)
    _save(G, plt, fig, path)


def fig_gm_ch(site, out, path):
    """(a) GM implied by the CH coefficients, prior vs posterior, (b) principal posterior / prior sigma of the CH prior directions."""
    plt, G, fs = _style()
    best = out[list(out)[-1]]
    Sz = best.cov_xi[:best.nz, :best.nz]
    m, sd, fl = site.gm(best.xi[:best.nz], Sz)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.0, 4.9))
    x = np.linspace(GM0 - 3.5 * GM_SIGMA, GM0 + 3.5 * GM_SIGMA, 400)
    pdf = lambda m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))  # noqa: E731
    a.plot(x, pdf(GM0, GM_SIGMA), color="0.5", ls="--", lw=1.6, label="Prior (Watanabe et al. 2019)")
    a.plot(x, pdf(m, sd), color=CH_VIOLET, lw=2.0, label="Implied by the CH Posterior")
    a.axvspan(m - fl, m + fl, color=CH_VIOLET, alpha=0.12, lw=0)
    a.set_ylim(0, None)
    a.set_xlabel(r"$GM$ [m$^3$ s$^{-2}$]", fontsize=10 * fs)
    a.set_ylabel("Probability Density [-]", fontsize=10 * fs)
    a.set_title("Gravitational Parameter (Derived, Not a State)", fontsize=10.5 * fs)
    a.legend(loc="upper right", fontsize=8 * fs)
    _box(a, rf"prior: ${GM0:.2f}\pm{GM_SIGMA:.2f}$" + "\n" + rf"CH: ${m:.2f}\pm{sd:.2f}$" + "\n"
         + rf"shaded: $\pm{fl:.2f}$ floor" + "\n(c exact; bulk vs. anomalies)", fs, "ul")
    _grid(a)
    ev = np.sqrt(np.clip(np.linalg.eigvalsh(0.5 * (Sz + Sz.T)), 0, None))
    ns = len(ev)  # every principal direction
    xb = np.arange(1, ns + 1)
    b.bar(xb[:best.n_est], ev[:best.n_est], color=CH_VIOLET, alpha=0.8, edgecolor="k", lw=0.4,
          label=f"Case {list(out)[-1][0]}: {best.n_est} Estimated")
    b.bar(xb[best.n_est:], ev[best.n_est:ns], color="0.82", edgecolor="none",
          label=f"Case {list(out)[-1][0]}: {best.nz - best.n_est} Consider (Prior Kept)")
    if len(out) > 2:  # all directions estimated, for reference
        fB = out[list(out)[-2]]
        eB = np.sqrt(np.clip(np.linalg.eigvalsh(fB.cov_xi[:fB.nz, :fB.nz]), 0, None))
        b.step(np.arange(1, len(eB) + 1), eB, where="mid", color="k", lw=1.0, label=f"Case {list(out)[-2][0]}: All Estimated")
        b.legend(loc="center right", fontsize=8 * fs)
    b.axhline(1 / math.sqrt(2), color="0.35", lw=1.0, ls="--")
    b.set_ylim(0, 1.12)
    b.set_xlim(0.3, ns + 0.7)
    b.set_xlabel("Principal Posterior Direction (Sorted)", fontsize=10 * fs)
    b.set_ylabel(r"$\sigma_{\rm post}\,/\,\sigma_{\rm prior}$  [-]", fontsize=10 * fs)
    b.set_title("CH Coefficients: Information From the Boulders", fontsize=10.5 * fs)
    b.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    _box(b, f"DFS $= {best.nz - np.trace(Sz):.2f}$ of {best.nz}\n"
         + r"dashed: $1/\sqrt{2}$ (data = prior)", fs, "lr")
    _grid(b)
    fig.tight_layout()
    _save(G, plt, fig, path)


def fig_ch_coefficients(site, f, path):
    """Posterior / prior sigma of every CH coefficient (A_mn top, B_mn bottom), grouped by degree m."""
    plt, G, fs = _style()
    Q = site.Q[:, :f.nz]
    Pz = f.cov_xi[:f.nz, :f.nz]
    ratio = np.sqrt(np.einsum("ik,kl,il->i", Q, Pz, Q) / np.einsum("ik,ik->i", Q, Q))  # sqrt(diag Q Pz Q' / diag Q Q')
    ch = site.ch
    nn = CH_MODES[1]
    m_all = np.repeat(ch.m, 2)[ch.keep]
    n_all = np.repeat(np.tile(np.arange(1, nn + 1), CH_MODES[0]), 2)[ch.keep]
    trig = np.tile([0, 1], len(ch.m))[ch.keep]  # 0 = A (cos), 1 = B (sin)
    fig, axs = plt.subplots(2, 1, figsize=(13.4, 7.2), sharey=True)
    for ax, t, name in zip(axs, (0, 1), (r"$A_{mn}$ (cos $m\varphi$)", r"$B_{mn}$ (sin $m\varphi$)")):
        sel = np.flatnonzero(trig == t)
        sel = sel[np.lexsort((n_all[sel], m_all[sel]))]  # by degree m, then order n
        x = np.arange(len(sel))
        ax.bar(x, ratio[sel], width=0.85, color=CH_VIOLET, alpha=0.8, edgecolor="none")
        ax.axhline(1 / math.sqrt(2), color="0.35", lw=1.0, ls="--")
        ms = m_all[sel]
        for k in np.flatnonzero(np.diff(ms)) + 0.5:  # degree separators
            ax.axvline(k, color="0.55", lw=0.7)
        for mm in np.unique(ms):
            xm = x[ms == mm].mean()
            ax.text(xm, 1.035, f"$m={mm}$", ha="center", va="bottom", fontsize=7.5 * fs)
        ax.set_xlim(-0.7, len(sel) - 0.3)
        ax.set_ylim(0, 1.12)
        ax.set_xticks(x[n_all[sel] == 1])
        ax.set_xticklabels([])
        ax.set_ylabel(r"$\sigma_{\rm post}\,/\,\sigma_{\rm prior}$  [-]", fontsize=10 * fs)
        ax.grid(True, axis="y", ls=":", alpha=0.45)
        ax.set_axisbelow(True)
        r = ratio[sel]
        _box(ax, f"{name}: {len(sel)} coefficients\nmin {r.min():.3f}, {np.sum(r < 0.99)} below 0.99", fs, "ll")
    axs[1].set_xlabel(rf"Coefficient, Grouped by Degree $m$ (Order $n = 1 \ldots {nn}$ Within Each Group)", fontsize=10 * fs)
    fig.suptitle(f"CH Coefficients: Posterior / Prior $1\\sigma$ (Case B, DFS $= {f.nz - np.trace(Pz):.2f}$)",
                 fontsize=10.5 * fs)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(G, plt, fig, path)


def fig_field(site, out, path):
    """
    What the boulders say about gravity where they flew: along each fitted arc (x = height above
    the site), the change of the downward pull relative to the a-priori model (constant-density
    shape, GM0), in per cent of the local |g|.  Grey: what the prior allows (1 sigma); colour:
    what is left after the fit (posterior mean +- 1 sigma).  Markers: heights of the frames.
    """
    plt, G, fs = _style()
    best = out[list(out)[-1]]
    Sz = best.cov_xi[:best.nz, :best.nz]
    down = -site.enu.E[:, 2]
    arcs = _arcs(site, best)
    fig, axs = plt.subplots(1, len(arcs), figsize=(12.6, 4.9), sharey=True, squeeze=False)
    for ax, (n, (tt, q, to, qo)) in zip(axs[0], arcs.items()):
        col, mk = BOULDER_STYLE[n]
        k = np.argsort(q[:, 2])  # the arcs rise monotonically in the observed window
        h = q[k, 2]
        P = site.enu.to_body(q[k])
        Gd = np.einsum("i,nik->nk", down, site.ch.eval(P)[1]) @ site.Q[:, :best.nz]  # downward pull per prior direction
        g0 = np.linalg.norm(site.gravity(P), axis=1) / 100.0  # -> per cent of the local |g|
        d = Gd @ best.xi[:best.nz] / g0
        sp = np.sqrt(np.einsum("nk,kl,nl->n", Gd, Sz, Gd)) / g0
        s0 = np.sqrt(np.sum(Gd**2, 1)) / g0
        ax.fill_between(h, -s0, s0, color="0.86", lw=0)
        ax.fill_between(h, d - sp, d + sp, color=col, alpha=0.35, lw=0)
        ax.plot(h, d, color=col, lw=2.2)
        ax.axhline(0, color="0.4", lw=0.9)
        ax.plot(qo[:, 2], np.zeros(len(qo)), mk, color=col, ms=7, mec="k", mew=0.5, zorder=5, clip_on=False)
        ax.set_title(n, fontsize=10.5 * fs, color=col)
        ax.set_xlabel("Height Above the Site [m]", fontsize=10 * fs)
        ax.set_xlim(0, h.max())
        j = np.argmin(np.abs(h - 100.0))
        _box(ax, f"at 100 m:\nprior $\\pm{s0[j]:.1f}$\\%\nfit ${d[j]:+.1f}\\pm{sp[j]:.1f}$\\%", fs, "ur")
        _grid(ax)
    axs[0, 0].set_ylabel("Change in Downward Gravity\nvs. A-Priori Model [\\% of $|\\mathbf{g}|$]", fontsize=10 * fs)
    fig.suptitle("Gravity Along the Boulder Arcs: Prior Uncertainty vs. What the Fit Leaves", fontsize=10.5 * fs)
    hs = [_handle(plt, color="0.3", lw=2.2), _handle(plt, color="0.5", lw=7, alpha=0.5), _handle(plt, color="0.86", lw=7),
          _handle(plt, ls="", marker="o", color="0.6", mec="k", ms=7)]
    _legend_below(fig, hs, ["Fit (Posterior Mean)", r"Fit $1\sigma$", r"Prior $1\sigma$", "Observed Frames"], fs, bottom=0.14)
    _save(G, plt, fig, path)

def _ellipse(Cxy, k):
    """k-sigma ellipse of a 2x2 covariance, (2, 181) offsets."""
    lam, V = np.linalg.eigh(Cxy)
    th = np.linspace(0, 2 * np.pi, 181)
    return k * V @ (np.sqrt(np.clip(lam, 0, None))[:, None] * np.array([np.cos(th), np.sin(th)]))


def fig_forward(out, g, H, tobs, path):
    """(a) top view of the fitted + forward arcs, (b) height vs time, (c) landing sites with 1/3-sigma and Monte Carlo."""
    plt, G, fs = _style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.2, 5.6), gridspec_kw=dict(width_ratios=[1.15, 1.25, 1.0]))
    lv = np.arange(-400.0, 50 * math.ceil(H.max() / 50) + 1, 50.0)  # the flank beyond -400 m: one shade
    cf = a.contourf(g, g, H.T, levels=lv, cmap="Greys_r", extend="min")
    cb = fig.colorbar(cf, ax=a, fraction=0.046, pad=0.03)
    cb.set_label(r"Terrain Height $z$ [m]", fontsize=10 * fs)
    th = np.linspace(0, 2 * np.pi, 361)
    a.plot(CH_R * np.cos(th), CH_R * np.sin(th), "--", color=STRUCT_COLOR, lw=1.4)
    t_win = max(t.max() for t in tobs.values())
    lines, pts = [], []
    b.axvspan(0, t_win / 3600, color="0.9", lw=0)
    b.axhline(-1.0, color=STRUCT_COLOR, ls="--", lw=1.2)
    for n, r in out.items():
        col, mk = BOULDER_STYLE[n]
        t, q = r["t"], r["q"]
        obs, below = t <= tobs[n].max(), q[:, 2] < -1.0
        qo = np.column_stack([np.interp(tobs[n], t, q[:, j]) for j in range(3)])
        for ax, X, Y in ((a, q[:, 0], q[:, 1]), (b, t / 3600, q[:, 2])):
            ax.plot(np.where(obs, X, np.nan), np.where(obs, Y, np.nan), color=col, lw=2.8)
            ax.plot(np.where(~obs & ~below, X, np.nan), np.where(~obs & ~below, Y, np.nan), color=col, lw=1.4)
            ax.plot(np.where(below, X, np.nan), np.where(below, Y, np.nan), color=col, lw=1.4, ls="--")
        a.plot(qo[:, 0], qo[:, 1], mk, color=col, ms=6, mec="k", mew=0.5, zorder=5)
        b.plot(tobs[n] / 3600, qo[:, 2], mk, color=col, ms=6, mec="k", mew=0.5, zorder=5)
        if r["kind"] is None:
            continue
        qe = np.asarray(r["qe"])
        if r["kind"] == "land":
            for ax, X, Y in ((a, qe[0], qe[1]), (b, r["te"] / 3600, qe[2])):
                ax.plot(X, Y, "X", color=col, ms=11, mec="k", mew=0.8, zorder=6)
            m = r["mc"]
            m = m[m[:, 4] > 0.5]
            c.plot(m[:, 1], m[:, 2], ".", color=col, ms=3.5, alpha=0.5, zorder=2)
            e = _ellipse(np.asarray(r["Cq"])[:2, :2], 1)
            c.plot(qe[0] + e[0], qe[1] + e[1], color=col, lw=1.8, zorder=4)
            c.plot(*qe[:2], "X", color=col, ms=11, mec="k", mew=0.8, zorder=6)
            pts.append(m[:, 1:3])
            lines.append(f"{n}: {r['te'] / 3600:.2f} h, $\\sigma_t$ {r['st'] / 60:.0f} (MC {m[:, 0].std(ddof=1) / 60:.0f}) min")
        else:
            u = np.asarray(r["ve"])[:2] / np.linalg.norm(np.asarray(r["ve"])[:2])
            a.plot(*qe[:2], "o", color=col, ms=9, mfc="w", mec=col, mew=2.0, zorder=6)
            a.annotate("", qe[:2] + 70 * u, qe[:2], arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6), zorder=6)
            b.plot(r["te"] / 3600, qe[2], "o", color=col, ms=9, mfc="w", mec=col, mew=2.0, zorder=6)
            a.annotate(("escaping" if r["energy"] > 0 else "bound") + f", {r['te'] / 60:.0f} min", qe[:2],
                       xytext=(10, 4), textcoords="offset points", ha="left", fontsize=7.5 * fs, color=col,
                       bbox=dict(fc="white", ec="0.8", lw=0.5, alpha=0.9, pad=1.5))
    for ax in (a, b):
        ax.plot(0, 0, "*", color="k", ms=13, mec="w", mew=0.6, zorder=7)
        _grid(ax)
    a.set_xlim(-CH_R - 20, CH_R + 20)
    a.set_ylim(-CH_R - 20, CH_R + 20)
    a.set_aspect("equal")
    a.set_xlabel(r"East $E$ [m]", fontsize=10 * fs)
    a.set_ylabel(r"North $N$ [m]", fontsize=10 * fs)
    a.set_title("Top View, Local ENU", fontsize=10.5 * fs)
    b.set_xlim(0, None)
    b.set_xlabel("Time After Impact [h]", fontsize=10 * fs)
    b.set_ylabel(r"Height $z$ [m]", fontsize=10 * fs)
    b.set_title("Height Above the Site Tangent Plane", fontsize=10.5 * fs)
    _box(b, f"shaded: observed window (0\u2013{t_win / 60:.0f} min)", fs, "ur")
    if pts:  # frame the bulk of the Monte Carlo landings
        allp = np.vstack(pts)
        lo, hi = np.percentile(allp, 3, axis=0), np.percentile(allp, 97, axis=0)
        mid, half = (lo + hi) / 2, 0.6 * max(hi - lo) + 15.0
        c.set_xlim(mid[0] - half, mid[0] + half)
        c.set_ylim(mid[1] - half, mid[1] + half)
        _box(c, "\n".join(lines) + "\nellipse: linear $1\\sigma$", fs, "ll")
    c.set_aspect("equal")
    c.set_xlabel(r"East $E$ [m]", fontsize=10 * fs)
    c.set_ylabel(r"North $N$ [m]", fontsize=10 * fs)
    c.set_title("Landing Sites (Posterior Draws)", fontsize=10.5 * fs)
    _grid(c)
    names = list(out)
    hs = [_handle(plt, color=BOULDER_STYLE[n][0], marker=BOULDER_STYLE[n][1], mec="k", mew=0.5, lw=2.0, ms=6.5) for n in names]
    hs += [_handle(plt, color="0.3", lw=2.8), _handle(plt, color="0.3", lw=1.4), _handle(plt, color="0.3", lw=1.4, ls="--"),
           _handle(plt, ls="", marker="X", color="0.5", mec="k", ms=10), _handle(plt, ls="", marker="o", mfc="w", mec="0.3", mew=2.0, ms=9),
           _handle(plt, ls="", marker=".", color="0.4", ms=7), _handle(plt, color=STRUCT_COLOR, ls="--", lw=1.4),
           _handle(plt, ls="", marker="*", color="k", ms=12)]
    labs = names + ["Fitted (Observed Window)", "Forward, CH Domain", "Forward, Below the CH Base Plane", "Landing",
                    "Exit From the CH Cylinder", "Monte Carlo Landing", "CH Cylinder / Base Plane", "Impact Point"]
    _legend_below(fig, hs, labs, fs, ncol=6, bottom=0.17)
    _save(G, plt, fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("download", "geometry", "verify", "measure", "fit", "forward", "all"))
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    a = ap.parse_args()
    if a.command in ("download", "all"):
        download(a.data_dir)
    if a.command == "geometry":
        write_tables(a.data_dir)
        build_camera_geometry(a.data_dir)
    if a.command in ("verify", "all"):
        verify(a.data_dir)
    if a.command in ("measure", "all"):
        measure(a.data_dir)
    if a.command in ("fit", "all"):
        fit(a.data_dir)
    if a.command in ("forward", "all"):
        forward(a.data_dir)


if __name__ == "__main__":
    main()
