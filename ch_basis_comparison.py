"""
Truncated-SVD CH vs normalized CH — one comparison over GLOBAL pt1, GLOBAL pt2
and BENNU_TAG
==============================================================================

Each pipeline's own CH fit (raw basis, truncated SVD at its own (modes, rcond)
and, for TAG, its calibrated basis) is set against the normalized basis of
ch_normalized_basis_demo.py at α = 100: every mode with kR ≤ 12 for m < 16,
unit-RMS normalization, the Kaula-like prior with hyperparameters set by
marginal likelihood, solved in dual form.  The geometry, the field points and
the truth are each pipeline's own.

The common noise model is white noise on the field samples: σ_g = 1 µGal per
acceleration component and σ_U = σ_g·R on the potential, the convention
BENNU_TAG uses.  The normalized fit carries that noise covariance in K, and its
hyperparameters are fitted with it.  Coefficient-level noise rules (od_sigma)
are not used: they are anchored on the magnitude of the coefficients
themselves, which is a property of the basis, so the two bases would see
different noise for the same data.

Metrics
  held-out   relative error of the predicted field at fresh points of the same
             cylinder, ‖ŷ − y‖/‖y‖; for pt1/pt2 it is also given relative to
             the anomaly part ‖ΔF‖ (the total field is dominated by the bulk).
  σ_β        (pt1, pt2) CH-only 1σ of each anomaly mass fraction from the
             information the coefficients keep about the samples:
                 F = Aᵀ U_r (U_rᵀ Σ U_r)⁻¹ U_rᵀ A,
             U_r = the data directions kept — left singular vectors of Φ above
             rcond (truncated SVD), or eigenvectors of Φ̃PΦ̃ᵀ above rcond²·λ_max
             (normalized, same cutoff).  The samples themselves give the bound
             AᵀΣ⁻¹A.  In exact arithmetic the dual coefficients are an
             invertible map of the samples and keep the bound; the equal-cutoff
             number is what survives at the same numerical dynamic range.
  ΔM         (TAG) bias and 1σ of the flat-sheet mass change from the pipeline's
             mass functional, f_0n = (R*/G)·J₁(j_0n/α) on the zonal cosine
             terms (÷ N_0n in the normalized basis); 1σ by exact propagation of
             the sample noise of both epochs.

The normalized TAG fit uses TAG_N_FIT of the pipeline's points (K is
4·N_fit square); the truncated SVD is evaluated on the same subset and on all
of the pipeline's points.

Gains (SH vs SH+CH): the pipeline's od_sigma CH block against the TSVD and
normalized CH blocks at a common sample noise calibrated to it — see GAINS.

Run:  /opt/homebrew/bin/python3.11 ch_basis_comparison.py         (all, ~9 min)
      /opt/homebrew/bin/python3.11 ch_basis_comparison.py gains   (gains only)
"""

import os
import sys
import time

import numpy as np
from scipy.special import jv, jvp

import cylinder_mass_estimation_GLOBAL as G
import cylinder_mass_estimation_GLOBAL_pt2 as G2
import cylinder_mass_estimation_BENNU_TAG as B
import ch_normalized_basis_demo as D

# This script compares against the PIPELINE as it was: od_sigma on the
# truncated-SVD coefficients.  The density scripts now default to the
# normalized model (G.NOISE_MODEL), so pin the legacy rule here.
G.NOISE_MODEL = "od"

ALPHA = D.ALPHA  # 100
SIGMA_UGAL = 1.0
GM_EROS_SI = 4.4621e5  # m³/s²  (Miller et al. 2002)
UGAL_EROS = 1.0e-8 / (GM_EROS_SI / (G.LU_KM * 1e3) ** 2)  # 1 µGal in GLOBAL units
MAXITER = 300  # marginal-likelihood evaluations per fit
TAG_N_FIT, TAG_N_TEST, TAG_N_HYPER = 2000, 1000, 300
PT2_N_TEST = 180
THETA0 = D.THETA0.copy()
THETA0[4] = 0.0  # nugget × 1: K carries the actual noise rows
SEP = "=" * 96


# ═══════════════════════════════════════════════════════════════════════════
# SHARED PIECES
# ═══════════════════════════════════════════════════════════════════════════


def noise_rows(n, R, sigma_g):
    """σ per row in the [U; g₁; g₂; g₃] block layout."""
    return np.concatenate([np.full(n, sigma_g * R), np.full(3 * n, sigma_g)])


def fit_normalized(B_hyp, y_hyp, s_hyp, B_fit, y_fit, s_fit, alpha=ALPHA):
    """ML hyperparameters, then the dual fit; data scaled to unit RMS first."""
    sc = float(np.sqrt(np.mean(y_fit**2)))
    th, r = D.fit_hyper(B_hyp, y_hyp / sc, D.kaula_prior, THETA0, D.FREE_KAULA,
                        maxiter=MAXITER, alpha=alpha, nugget_row=s_hyp / sc)
    fit = D.DualFit(B_fit, y_fit / sc, th, D.kaula_prior, alpha=alpha, nugget_row=s_fit / sc)
    return fit, sc, th


def tsvd_U(Phi, rc):
    U, s, _ = np.linalg.svd(Phi, full_matrices=False)
    return U[:, s > rc * s[0]]


def dual_U(fit, rc):
    lam, Ue = np.linalg.eigh(sum((Bm * p) @ Bm.T for (Bm, _), p in zip(fit.blocks, fit.P)))
    return Ue[:, lam > rc**2 * lam.max()]


def kept_fisher(A, sig, Ur):
    UA = Ur.T @ A
    return UA.T @ np.linalg.solve(Ur.T @ (sig[:, None] ** 2 * Ur), UA)


def sample_fisher(A, sig):
    return (A / sig[:, None] ** 2).T @ A


def sig_of(F):
    return np.sqrt(np.diag(np.linalg.inv(F)))


def rel(pred, y, ref=None):
    return float(np.linalg.norm(pred - y) / np.linalg.norm(y if ref is None else ref))


# ═══════════════════════════════════════════════════════════════════════════
# GLOBAL pt1 — one cylinder over the Eros +z pole
# ═══════════════════════════════════════════════════════════════════════════


def run_pt1():
    t0 = time.time()
    S = D.setup()
    cyl, obs, fld = S["cyl"], S["obs"], S["fields"]
    sg, R = UGAL_EROS * SIGMA_UGAL, cyl.radius
    sig = {k: noise_rows(len(o), R, sg) for k, o in obs.items()}
    Bb = {k: D.build_blocks(ALPHA, cyl, obs[k]) for k in ("fit", "test", "hyper")}
    y, yt = fld["fit"]["total"], fld["test"]["total"]
    dFt = fld["test"]["dF"]
    fit, sc, th = fit_normalized(Bb["hyper"], fld["hyper"]["total"], sig["hyper"],
                                 Bb["fit"], y, sig["fit"])
    pred_n = fit.predict(Bb["test"]) * sc
    modes, rc = G.CH_MODES, G.CH_RCOND
    pred_t = D.tsvd_predict(cyl, obs["fit"], obs["test"], y, modes, rc)[0]
    A = G.A_field_contrast(S["P"], S["bulk"], obs["fit"])
    Phi = G.cyl_basis(cyl, obs["fit"], *modes)
    Ut, Un = tsvd_U(Phi, rc), dual_U(fit, rc)
    out = dict(
        name="GLOBAL pt1", names=S["names"], beta=S["beta"], modes=modes, rc=rc,
        n_pts=len(obs["fit"]), n_cols_t=Phi.shape[1], n_cols_n=sum(b.shape[1] for b, _ in Bb["fit"]),
        kept_t=Ut.shape[1], kept_n=Un.shape[1],
        err_t=(rel(pred_t, yt), rel(pred_t, yt, dFt)), err_n=(rel(pred_n, yt), rel(pred_n, yt, dFt)),
        sb_t=sig_of(kept_fisher(A, sig["fit"], Ut)), sb_n=sig_of(kept_fisher(A, sig["fit"], Un)),
        sb_s=sig_of(sample_fisher(A, sig["fit"])), theta=th, sec=time.time() - t0,
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# GLOBAL pt2 — the six-cylinder network, CH only
# ═══════════════════════════════════════════════════════════════════════════


def run_pt2():
    t0 = time.time()
    V, F, tm, Rb = G.load_eros()
    net = G2.build_network(V, F, tm, n_cyl=6)
    names, P, beta = G2.place_mascons(net)
    bulk = G.Bulk(V, F)
    bb = G.bulk_fraction(beta)
    sg = UGAL_EROS * SIGMA_UGAL
    modes, rc = G2.CH_MODES, G2.CH_RCOND
    Ft, Fn, Fs = 0.0, 0.0, 0.0
    per = []
    for i, c in enumerate(net):
        cyl, o = c["cyl"], c["obs"]
        ot = G.cylinder_points(cyl, n=PT2_N_TEST, seed=1000 + i)
        ot = ot[~G.inside_body(tm, V, F, ot)]
        y, yt = G.field_samples_total(beta, P, bulk, o), G.field_samples_total(beta, P, bulk, ot)
        dFt = yt - bb * bulk.field(ot)
        s = noise_rows(len(o), cyl.radius, sg)
        Bf, Bt = D.build_blocks(cyl.alpha, cyl, o), D.build_blocks(cyl.alpha, cyl, ot)
        fit, sc, th = fit_normalized(Bf, y, s, Bf, y, s, alpha=cyl.alpha)
        pred_n = fit.predict(Bt) * sc
        pred_t = D.tsvd_predict(cyl, o, ot, y, modes, rc)[0]
        A = G.A_field_contrast(P, bulk, o)
        Ut, Un = tsvd_U(G.cyl_basis(cyl, o, *modes), rc), dual_U(fit, rc)
        Ft, Fn, Fs = Ft + kept_fisher(A, s, Ut), Fn + kept_fisher(A, s, Un), Fs + sample_fisher(A, s)
        per.append(dict(site=c.get("site_name", f"C{i}"), n=len(o), kept_t=Ut.shape[1], kept_n=Un.shape[1],
                        err_t=(rel(pred_t, yt), rel(pred_t, yt, dFt)),
                        err_n=(rel(pred_n, yt), rel(pred_n, yt, dFt))))
        print(f"    pt2 C{i}: n = {len(o)}, kept {Ut.shape[1]} / {Un.shape[1]}, held-out ΔF-rel "
              f"{per[-1]['err_t'][1]:.2e} / {per[-1]['err_n'][1]:.2e}  [{time.time() - t0:.0f} s]",
              flush=True)
    return dict(name="GLOBAL pt2", names=list(names), beta=beta, modes=modes, rc=rc, per=per,
                sb_t=sig_of(Ft), sb_n=sig_of(Fn), sb_s=sig_of(Fs), sec=time.time() - t0)


# ═══════════════════════════════════════════════════════════════════════════
# BENNU_TAG — mass moved at the TAG site
# ═══════════════════════════════════════════════════════════════════════════


def tag_blocks(alpha, rho, phi, z, R):
    """Normalized columns in [U; gρ; gφ; gz] block layout (TAG's sign convention)."""
    out = []
    rs = np.maximum(rho, 1e-9)
    for m, j in enumerate(D.mode_table(alpha)):
        k = j / (alpha * R)
        N = D.normalization(m, j)
        x, ez = np.outer(rho, k), np.exp(-np.outer(z, k))
        Jm, dJ = jv(m, x) * ez / N, jvp(m, x) * ez / N
        c, s = np.cos(m * phi)[:, None], np.sin(m * phi)[:, None]
        cols = []
        for tc, ts in ((c, s), (s, -c))[: 1 if m == 0 else 2]:
            cols.append(np.vstack([Jm * tc, k * dJ * tc, -(m / rs[:, None]) * Jm * ts, -k * Jm * tc]))
        out.append((np.hstack(cols), np.tile(k, len(cols))))
    return out


def run_tag():
    t0 = time.time()
    L = B.L_REF
    setup = dict(path_pre="3dmeshes/Bennu_preTag.obj", path_post="3dmeshes/Bennu_afterTag.obj",
                 density=B.RHO_BULK, grid_res=0.30 / L, site_center=None, R_star=B.R_STAR_SI / L,
                 H=16.0 / L, clearance=0.25 / L, alpha=B.CH_ALPHA, m_max=B.CH_M_MAX,
                 n_max=B.CH_N_MAX, N_field=10000)
    ch = B.calibrated_basis(setup, verbose=False)
    setup.update(alpha=ch["alpha"], m_max=ch["m_max"], n_max=ch["n_max"])
    r = B.run_bennu_tag(**setup, cond=ch["cond"], do_covariance=False, refine_map=False, verbose=False)
    Rs, a_t, mm, nn, cond = r["R_star"], r["alpha"], r["m_max"], r["n_max"], r["cond"]
    sg = SIGMA_UGAL * B.UGAL / B.TO_SI["acceleration"]
    sU = sg * Rs
    dU, dgr = r["U_post"] - r["U_pre"], r["gr_post"] - r["gr_pre"]
    dgp, dgz = r["gphi_post"] - r["gphi_pre"], r["gz_post"] - r["gz_pre"]
    f_t = B.mass_functional(Rs, a_t, mm, nn, r["zeros_dict"])
    dM_true = r["dM_true"]

    def tsvd(idx_fit, idx_test=None):
        A = B.build_design_matrix(r["rp"][idx_fit], r["pp"][idx_fit], r["zp"][idx_fit],
                                  r["R_alpha"], mm, nn)[0]
        c = B.fit_coefficients(A, dU[idx_fit], dgr[idx_fit], dgp[idx_fit], dgz[idx_fit], cond=cond)[0]
        Sg = B.field_sample_covariance(A, cond, sg, sU)["Sigma_cs"]
        o = dict(dM=float(f_t @ c), sdM=float(np.sqrt(f_t @ Sg @ f_t)), kept=None)
        if idx_test is not None:
            At = B.build_design_matrix(r["rp"][idx_test], r["pp"][idx_test], r["zp"][idx_test],
                                       r["R_alpha"], mm, nn)[0]
            p = At @ c
            o["pred"] = (p[0::4], p[1::4], p[2::4], p[3::4])
        return o

    rng = np.random.default_rng(7)
    perm = rng.permutation(len(dU))
    i_fit, i_test = perm[:TAG_N_FIT], perm[TAG_N_FIT : TAG_N_FIT + TAG_N_TEST]
    i_hyp = i_fit[:TAG_N_HYPER]
    full = tsvd(np.arange(len(dU)))
    sub = tsvd(i_fit, i_test)

    # normalized: lengths scaled so R* → D.CYL_RADIUS (the prior's bounds are in
    # those units); coefficients are unchanged, g rows scale by 1/s_len.
    s_len = D.CYL_RADIUS / Rs

    def yvec(i):
        return np.concatenate([dU[i], dgr[i] / s_len, dgp[i] / s_len, dgz[i] / s_len])

    def blocks(i):
        return tag_blocks(ALPHA, r["rp"][i] * s_len, r["pp"][i], r["zp"][i] * s_len, D.CYL_RADIUS)

    # σ rows of the DIFFERENCE (two epochs): √2·[σ_U; σ_g/s_len ×3]
    def sig_diff(n):
        return np.sqrt(2.0) * np.concatenate([np.full(n, sU), np.full(3 * n, sg / s_len)])

    Bh, Bf, Bt = blocks(i_hyp), blocks(i_fit), blocks(i_test)
    fit, sc, th = fit_normalized(Bh, yvec(i_hyp), sig_diff(len(i_hyp)), Bf, yvec(i_fit), sig_diff(len(i_fit)))
    j0 = D.mode_table(ALPHA)[0]
    f_n = (Rs / B.G_W) * jv(1, j0 / ALPHA) / D.normalization(0, j0)
    c0 = fit.coefficients()[0] * sc
    dM_n = float(f_n @ c0)
    from scipy.linalg import cho_solve

    v = cho_solve(fit.cf, fit.blocks[0][0] @ (fit.P[0] * f_n))  # K⁻¹Φ̃₀P₀f̃ (scaled units)
    sdM_n = float(np.sqrt(np.sum(v**2 * (sig_diff(len(i_fit)) / sc) ** 2)) * sc)
    yt = yvec(i_test)
    pred_n = fit.predict(Bt) * sc
    pt = sub["pred"]
    pred_t = np.concatenate([pt[0], pt[1] / s_len, pt[2] / s_len, pt[3] / s_len])
    n = len(i_test)
    err = lambda p: (rel(p[:n], yt[:n]), rel(p[n:], yt[n:]))  # (U rows, g rows)
    return dict(name="BENNU_TAG", basis=(a_t, mm, nn, cond), dM_true=dM_true,
                full=full, sub=sub, dM_n=dM_n, sdM_n=sdM_n, n_full=len(dU), n_fit=TAG_N_FIT,
                err_t=err(pred_t), err_n=err(pred_n), theta=th,
                n_cols_t=2 * mm * nn, n_cols_n=sum(b.shape[1] for b, _ in Bf), sec=time.time() - t0)


# ═══════════════════════════════════════════════════════════════════════════
# REPORT
# ═══════════════════════════════════════════════════════════════════════════


def report(p1, p2, tg):
    print(f"\n{SEP}\n  TRUNCATED SVD vs NORMALIZED CH (α = {ALPHA:g}, kR ≤ {D.KR_MAX:g}, m < {D.M_MAX})"
          f" — white sample noise {SIGMA_UGAL:g} µGal, σ_U = σ_g·R\n{SEP}")
    for p in (p1,):
        th = p["theta"]
        print(f"\n  {p['name']}: {p['n_pts']} points; TSVD {p['modes']}, rcond {p['rc']:.0e} → "
              f"{p['kept_t']}/{p['n_cols_t']} kept;  normalized {p['n_cols_n']} columns, "
              f"{p['kept_n']} directions above the same cutoff")
        print(f"    prior: K² = {np.exp(th[0]):.2e}, d0 = {np.exp(th[1]):.3f}, γ = {th[2]:.2f}, "
              f"r_s = {np.exp(th[3]):.3f} LU")
        print(f"    held-out error, total field: TSVD {p['err_t'][0]:.2e}   normalized {p['err_n'][0]:.2e}")
        print(f"    held-out error / ‖ΔF‖:       TSVD {p['err_t'][1]:.2e}   normalized {p['err_n'][1]:.2e}")
    for p in (p1, p2):
        print(f"\n  {p['name']}: CH-only 1σ of each anomaly mass fraction β")
        print(f"    {'anomaly':26s} {'β true':>9s} {'TSVD':>10s} {'normalized':>11s} {'samples':>10s} "
              f"{'TSVD/norm':>10s}")
        for nm, b, t, nz, s in zip(p["names"], p["beta"], p["sb_t"], p["sb_n"], p["sb_s"]):
            print(f"    {nm[:26]:26s} {b:9.4f} {t:10.2e} {nz:11.2e} {s:10.2e} {t / nz:10.1f}")
    print(f"\n  GLOBAL pt2 per cylinder: TSVD {p2['modes']}, rcond {p2['rc']:.0e}")
    print(f"    {'cyl':5s} {'pts':>4s} {'kept T/N':>9s} {'err tot T':>10s} {'err tot N':>10s} "
          f"{'err/ΔF T':>10s} {'err/ΔF N':>10s}")
    for i, q in enumerate(p2["per"]):
        print(f"    C{i:<4d} {q['n']:4d} {q['kept_t']:4d}/{q['kept_n']:<4d} {q['err_t'][0]:10.2e} "
              f"{q['err_n'][0]:10.2e} {q['err_t'][1]:10.2e} {q['err_n'][1]:10.2e}")
    a, mm, nn, cond = tg["basis"]
    th = tg["theta"]
    print(f"\n  BENNU_TAG: calibrated TSVD basis α = {a:g}, m < {mm}, n ≤ {nn}, cond {cond:.1e} "
          f"({tg['n_cols_t']} columns); normalized {tg['n_cols_n']} columns")
    print(f"    prior: K² = {np.exp(th[0]):.2e}, d0 = {np.exp(th[1]):.3f}, γ = {th[2]:.2f}, "
          f"r_s = {np.exp(th[3]):.3f} (R* = {D.CYL_RADIUS})")
    dt = tg["dM_true"]
    rows = (("TSVD, all points", tg["n_full"], tg["full"]["dM"], tg["full"]["sdM"]),
            ("TSVD, subset", tg["n_fit"], tg["sub"]["dM"], tg["sub"]["sdM"]),
            ("normalized, subset", tg["n_fit"], tg["dM_n"], tg["sdM_n"]))
    print(f"    ΔM true = {dt:+.4e} kg")
    print(f"    {'method':22s} {'points':>7s} {'ΔM [kg]':>12s} {'bias':>8s} {'1σ [kg]':>9s} {'1σ/|ΔM|':>8s}")
    for lab, npt, dm, sd in rows:
        print(f"    {lab:22s} {npt:7d} {dm:+12.4e} {100 * (dm / dt - 1):+7.1f}% {sd:9.0f} "
              f"{100 * sd / abs(dt):7.2f}%")
    print(f"    held-out Δfield error (U rows, g rows): TSVD {tg['err_t'][0]:.2e}, {tg['err_t'][1]:.2e}"
          f"   normalized {tg['err_n'][0]:.2e}, {tg['err_n'][1]:.2e}")
    print(f"\n  run times: pt1 {p1['sec']:.0f} s, pt2 {p2['sec']:.0f} s, TAG {tg['sec']:.0f} s")


# ═══════════════════════════════════════════════════════════════════════════
# GAINS — SH vs SH+CH, pipeline noise rule vs common field noise
# ═══════════════════════════════════════════════════════════════════════════
# Three CH observation models side by side, each combined with the SAME SH
# block (the pipeline's: Stokes coefficients, od_sigma at eps):
#   pipeline   truncated-SVD coefficients with the od_sigma rule on them, i.e.
#              exactly what the pt1/pt2 tables use;
#   TSVD       the same truncated coefficients, white sample noise σ_g, where σ_g
#              is CALIBRATED so that this model's CH-only σ_β equals the
#              pipeline's (pt1: the target; pt2: geometric mean over anomalies);
#   normalized the normalized dual at that same σ_g (hyperparameters fitted with
#              it), information kept at the pipeline's rcond.
# So the TSVD column says what the od rule is worth in µGal, and the normalized
# column what changes at the same physical noise when only the basis changes.

GAIN_LMAX, GAIN_EPS = 6, 0.001


def _post(F_list, n, prior):
    F = np.eye(n) / prior**2 + sum(F_list)
    return np.linalg.inv(F)


def _wfisher(A, s):
    Aw = A / s[:, None]
    return Aw.T @ Aw


def gains_pt1(n_pts=1000):
    t0 = time.time()
    V, F, tm, Rb = G.load_eros()
    names, P, beta = G.mascon_arrays()
    bulk = G.Bulk(V, F)
    zmax = V[:, 2].max()
    cyl = G.Cylinder(center=np.array([0.0, 0.0, zmax + 0.005]), radius=0.12, height=0.40)
    obs = G.cylinder_points(cyl, n=n_pts)
    obs = obs[~G.inside_body(tm, V, F, obs)]
    n, na = len(obs), len(P)
    modes, rc = G.CH_MODES, G.CH_RCOND
    A_sh = G.A_stokes_contrast(P, bulk, G.SH_LMIN, GAIN_LMAX, Rb)
    s_sh = G.od_sigma(G.sh_coefficients_total(beta, P, bulk, G.SH_LMIN, GAIN_LMAX, Rb), GAIN_EPS,
                      Lmin=G.SH_LMIN)
    pinv = G.ch_pinv_for(cyl, obs, modes)
    A_f = G.A_field_contrast(P, bulk, obs)
    s_ch = G.od_sigma(G.ch_coefficients_total(beta, P, bulk, obs, pinv), GAIN_EPS, kind="ch",
                      n_max=modes[1])
    J_sh, J_chp = G.position_jacobians(P, obs, GAIN_LMAX, Rb, pinv, masses=beta)
    _, J_f = G.position_jacobians(P, obs, GAIN_LMAX, Rb, np.eye(4 * n), masses=beta)
    Fm_sh, Fp_sh = _wfisher(A_sh, s_sh), _wfisher(J_sh, s_sh)
    Fm = {"pipeline": _wfisher(pinv @ A_f, s_ch)}
    Fp = {"pipeline": _wfisher(J_chp, s_ch)}
    # calibrate σ_g on the target's CH-only mass σ (prior negligible: σ ∝ σ_g)
    s1 = noise_rows(n, cyl.radius, UGAL_EROS)
    Ut = tsvd_U(G.cyl_basis(cyl, obs, *modes), rc)
    sd_pipe = np.sqrt(np.diag(_post([Fm["pipeline"]], na, G.PRIOR_SIGMA)))
    sd_t1 = np.sqrt(np.diag(_post([kept_fisher(A_f, s1, Ut)], na, G.PRIOR_SIGMA)))
    kcal = sd_pipe[0] / sd_t1[0]
    sg = kcal * s1
    Fm["TSVD"], Fp["TSVD"] = kept_fisher(A_f, sg, Ut), kept_fisher(J_f, sg, Ut)
    Bf = D.build_blocks(ALPHA, cyl, obs)
    ih = np.arange(min(300, n))
    Bh = D.build_blocks(ALPHA, cyl, obs[ih])
    y = G.field_samples_total(beta, P, bulk, obs)
    yh = G.field_samples_total(beta, P, bulk, obs[ih])
    fit, sc, th = fit_normalized(Bh, yh, noise_rows(len(ih), cyl.radius, kcal * UGAL_EROS), Bf, y, sg)
    Un = dual_U(fit, rc)
    Fm["normalized"], Fp["normalized"] = kept_fisher(A_f, sg, Un), kept_fisher(J_f, sg, Un)
    out = dict(name="GLOBAL pt1", names=names, n=n, modes=modes, rc=rc, ugal=kcal, mass={}, pos={},
               kept=(Ut.shape[1], Un.shape[1]))
    for k in Fm:
        sm = {c: np.sqrt(np.diag(_post(L, na, G.PRIOR_SIGMA)))
              for c, L in (("SH", [Fm_sh]), ("CH", [Fm[k]]), ("SH+CH", [Fm_sh, Fm[k]]))}
        sp = {c: G.posterior_norm(_post(L, 3 * na, G.POS_PRIOR_SIGMA)[:3, :3])
              for c, L in (("SH", [Fp_sh]), ("CH", [Fp[k]]), ("SH+CH", [Fp_sh, Fp[k]]))}
        out["mass"][k], out["pos"][k] = sm, sp
    out["sec"] = time.time() - t0
    return out


def gains_pt2():
    t0 = time.time()
    V, F, tm, Rb = G.load_eros()
    net = G2.build_network(V, F, tm, n_cyl=6)
    names, P, beta = G2.place_mascons(net)
    bulk = G.Bulk(V, F)
    na = len(P)
    modes, rc = G2.CH_MODES, G2.CH_RCOND
    A_sh = G.A_stokes_contrast(P, bulk, G.SH_LMIN, GAIN_LMAX, Rb)
    s_sh = G.od_sigma(G.sh_coefficients_total(beta, P, bulk, G.SH_LMIN, GAIN_LMAX, Rb), GAIN_EPS,
                      Lmin=G.SH_LMIN)
    pre = G2.precompute_ch(P, bulk, net, modes)
    F_pipe, F_t1, geo = 0.0, 0.0, []
    for c, q in zip(net, pre):
        s_ch = G.od_sigma(G.ch_coefficients_total(beta, P, bulk, q["obs"], q["pinv"]), GAIN_EPS,
                          kind="ch", n_max=modes[1])
        F_pipe = F_pipe + _wfisher(q["A"], s_ch)
        A_f = G.A_field_contrast(P, bulk, c["obs"])
        Ut = tsvd_U(G.cyl_basis(c["cyl"], c["obs"], *modes), rc)
        s1 = noise_rows(len(c["obs"]), c["cyl"].radius, UGAL_EROS)
        F_t1 = F_t1 + kept_fisher(A_f, s1, Ut)
        geo.append((A_f, Ut, s1))
    sd_pipe = np.sqrt(np.diag(_post([F_pipe], na, G.PRIOR_SIGMA)))
    sd_t1 = np.sqrt(np.diag(_post([F_t1], na, G.PRIOR_SIGMA)))
    kcal = float(np.exp(np.mean(np.log(sd_pipe / sd_t1))))
    F_t, F_n = F_t1 / kcal**2, 0.0
    for i, (c, (A_f, Ut, s1)) in enumerate(zip(net, geo)):
        Bf = D.build_blocks(c["cyl"].alpha, c["cyl"], c["obs"])
        y = G.field_samples_total(beta, P, bulk, c["obs"])
        fit, sc, th = fit_normalized(Bf, y, kcal * s1, Bf, y, kcal * s1, alpha=c["cyl"].alpha)
        F_n = F_n + kept_fisher(A_f, kcal * s1, dual_U(fit, rc))
        print(f"    gains pt2 C{i} [{time.time() - t0:.0f} s]", flush=True)
    Fm_sh = _wfisher(A_sh, s_sh)
    out = dict(name="GLOBAL pt2", names=list(names), modes=modes, rc=rc, ugal=kcal, mass={})
    for k, Fc in (("pipeline", F_pipe), ("TSVD", F_t), ("normalized", F_n)):
        out["mass"][k] = {c: np.sqrt(np.diag(_post(L, na, G.PRIOR_SIGMA)))
                          for c, L in (("SH", [Fm_sh]), ("CH", [Fc]), ("SH+CH", [Fm_sh, Fc]))}
    out["sec"] = time.time() - t0
    return out


def report_gains(g1, g2):
    meth = ("pipeline", "TSVD", "normalized")
    print(f"\n{SEP}\n  GAINS σ(SH) / σ(SH+CH) — SH: Stokes deg {G.SH_LMIN}..{GAIN_LMAX}, od_sigma eps "
          f"{GAIN_EPS:g}\n{SEP}")
    for g in (g1, g2):
        print(f"\n  {g['name']}: CH {g['modes']}, rcond {g['rc']:.0e}; calibrated sample noise "
              f"σ_g = {g['ugal']:.0f} µGal (σ_U = σ_g·R)"
              + (f"; kept {g['kept'][0]} (TSVD) / {g['kept'][1]} (normalized)" if "kept" in g else ""))
        print(f"    {'anomaly':22s} {'σ SH':>9s} | " + " | ".join(
            f"{m:^31s}" for m in meth))
        print(f"    {'':22s} {'':>9s} | " + " | ".join(
            f"{'σ CH':>9s} {'σ SH+CH':>9s} {'gain':>9s}" for _ in meth))
        for j, nm in enumerate(g["names"]):
            s_sh = g["mass"]["pipeline"]["SH"][j]
            row = " | ".join(f"{g['mass'][m]['CH'][j]:9.2e} {g['mass'][m]['SH+CH'][j]:9.2e} "
                             f"{s_sh / g['mass'][m]['SH+CH'][j]:8.1f}×" for m in meth)
            print(f"    {nm[:22]:22s} {s_sh:9.2e} | {row}")
        if "pos" in g:
            s_sh = g["pos"]["pipeline"]["SH"]
            row = " | ".join(f"{g['pos'][m]['CH']:9.2e} {g['pos'][m]['SH+CH']:9.2e} "
                             f"{s_sh / g['pos'][m]['SH+CH']:8.1f}×" for m in meth)
            print(f"    {'target position [LU]':22s} {s_sh:9.2e} | {row}")
    print(f"\n  run times: pt1 {g1['sec']:.0f} s, pt2 {g2['sec']:.0f} s")


def main():
    import matplotlib

    matplotlib.use("Agg")
    print(f"  1 µGal = {UGAL_EROS:.3e} GLOBAL acceleration units (GM = {GM_EROS_SI:.4e} m³/s², "
          f"LU = {G.LU_KM} km)", flush=True)
    p1 = run_pt1()
    print(f"  pt1 done [{p1['sec']:.0f} s]", flush=True)
    p2 = run_pt2()
    print(f"  pt2 done [{p2['sec']:.0f} s]", flush=True)
    tg = run_tag()
    print(f"  TAG done [{tg['sec']:.0f} s]", flush=True)
    report(p1, p2, tg)
    return p1, p2, tg


def main_gains():
    import matplotlib

    matplotlib.use("Agg")
    g1 = gains_pt1()
    print(f"  gains pt1 done [{g1['sec']:.0f} s]", flush=True)
    g2 = gains_pt2()
    report_gains(g1, g2)
    return g1, g2


if __name__ == "__main__":
    if "gains" in sys.argv[1:]:
        main_gains()
    else:
        main()
        main_gains()
