"""TAG dM error budget and mass kernel in ch_thin_sheet_error.pdf (this folder)
(run from anywhere, ~2 min).

The pipeline is bennu_tag.run_bennu_tag as it stands: GLOBAL's normalized CH set
(alpha = 100, orders m < 6, one radial mode per k R* in ch_normalized.KR_SET),
plain least squares of the acceleration at the hover stations, no cutoff.

Part 1 applies the pipeline's own fit + Wahr inversion (same stations, same LS
operator) to point masses rho*dh*dA from the DTMs, one assumption at a time.
Part 2 computes the same numbers from the mass kernel w(x) = h.g(x),
h = A+^T f_M, gives the upper bounds, and writes ch_thin_sheet_kernel.pdf (this folder).
Part 3 checks the second-order closed forms (thickness, cell size). The
complete-band closed forms of the note (w_N, Gibbs, rim, Cauchy-Schwarz) need the
first N zonal zeros; the pipeline's set is one mode per k R*, so only the kernel
measures the basis term.
"""
import os, sys, time, ast, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "common"), os.path.join(ROOT, "density")]
os.chdir(ROOT)
import bennu_tag as T
t0 = time.time()
src = open(T.__file__).read(); i = src.index("    setup = dict(", src.index('if __name__ == "__main__"'))
node = ast.parse(src[i:].lstrip().split(chr(10)*2)[0]).body[0].value
setup = eval(compile(ast.Expression(node), "setup", "eval"), vars(T))
res = T.run_bennu_tag(**setup, do_covariance=True, verbose=False)
bs, op = res["basis"], res["fit_op"]
Rs, kk = res["R_star"], bs["k"]; kmax = kk.max()
print(f"sigma_dM {res['sigma_dM']:.1f} kg = {abs(res['sigma_dM']/res['dM_true'])*100:.2f}%")
print(f"pipeline run {time.time()-t0:.0f}s  basis alpha {bs['alpha']:g}, m < {bs['m_max']}, kR* {bs['kr_set']}: "
      f"{bs['n_coef']} coefficients ({int((bs['m'] == 0).sum())} zonal), {len(res['zp'])} stations; "
      f"k_max {kmax:.3f} /m, lambda_min {2*np.pi/kmax:.2f} m")
P, pp, z0, rho = res["pts_cart"], res["pp"], res["z_sheet"], res["density"]
GX, GY = np.meshgrid(res["gx"], res["gy"], indexing="ij")
if GX.shape != res["dh"].shape: GX, GY = np.meshgrid(res["gx"], res["gy"])
hp, hq, dh = res["h_pre"], res["h_post"], res["dh"]
dA = (res["gx"][1]-res["gx"][0])*(res["gy"][1]-res["gy"][0])
r = np.hypot(GX-res["cx"], GY-res["cy"])
ok = np.isfinite(dh) & (np.abs(dh) > 0)
Mt = res["dM_true"]
fM = T.mass_functional(bs)
h = op["Ut"].T @ (op["W"].T @ fM)          # dM = h . d  (d: [g_rho, g_phi, g_z] per station)
def field(x, y, z, dm, chunk=48):
    """[g_rho, g_phi, g_z] at the stations of point masses dm at (x, y, z)."""
    src = np.column_stack([x, y, z]); out = np.zeros(3*len(P))
    for i in range(0, len(P), chunk):
        sl = slice(i, i+chunk); d = P[sl, None, :]-src[None]
        rr = np.sqrt(np.einsum("ijk,ijk->ij", d, d)); ir3 = T.G_W/rr**3
        gx = -(ir3*d[..., 0])@dm; gy = -(ir3*d[..., 1])@dm; gz = -(ir3*d[..., 2])@dm
        c, s = np.cos(pp[sl]), np.sin(pp[sl]); n = len(rr)
        out[3*i:3*(i+n):3] = gx*c+gy*s; out[3*i+1:3*(i+n):3] = -gx*s+gy*c; out[3*i+2:3*(i+n):3] = gz
    return out
dM_of = lambda b: float(h @ b)
pct = lambda v: (v/Mt-1)*100
print(f"truth {Mt:+.4e}  pipeline dM_est {res['dM_est']:+.4e} ({pct(res['dM_est']):+.2f}%)  refined {res['dM_refined']:+.4e} ({pct(res['dM_refined']):+.2f}%)")
print(f"check h.d (polyhedral Delta-field) {pct(dM_of(res['field_draws'][0][3])):+.2f}%")
hm = 0.5*(hp+hq)
out = {}
for lab, msk in [("in R*", ok & (r < Rs)), ("patch", ok)]:
    x, y, d = GX[msk], GY[msk], dh[msk]; dm = rho*d*dA
    a = dM_of(field(x, y, np.full_like(x, z0), dm))
    b = dM_of(field(x, y, hm[msk], dm))
    o = d/(2*np.sqrt(3))
    c = dM_of(field(x, y, hm[msk]+o, dm/2)+field(x, y, hm[msk]-o, dm/2))
    out[lab] = (a, b, c)
    print(f"[{lab}] flat@z0 {pct(a):+.2f}%  mid-height pts {pct(b):+.2f}%  +thickness {pct(c):+.2f}%   ({time.time()-t0:.0f}s)")
a, b, c = out["patch"]; e = res["dM_est"]
print(f"budget (patch, % of truth): basis+leak {pct(a):+.2f} | wander {(b-a)/Mt*100:+.2f} | thickness {(c-b)/Mt*100:+.2f} | mesh/discret {(e-c)/Mt*100:+.2f} | total {pct(e):+.2f}")
ai, bi, ci = out["in R*"]; print(f"leakage from outside R* (flat) {(a-ai)/Mt*100:+.2f}%  basis only {pct(ai):+.2f}%")

# ── Part 2: mass kernel w(x) = h.g(x), the estimator's response to 1 kg at x ──
def kern(x, y, z, chunk=48):
    """w at sources (x, y, z): transpose of field()."""
    src = np.column_stack([x, y, z]); w = np.zeros(len(x))
    for i in range(0, len(P), chunk):
        sl = slice(i, i+chunk); d = P[sl, None, :]-src[None]
        rr = np.sqrt(np.einsum("ijk,ijk->ij", d, d)); ir3 = T.G_W/rr**3
        c, s = np.cos(pp[sl]), np.sin(pp[sl]); hh = h[3*i:3*(i+len(rr))].reshape(len(rr), 3)
        hx = hh[:, 0]*c-hh[:, 1]*s; hy = hh[:, 0]*s+hh[:, 1]*c
        w -= (ir3*d[..., 0]).T @ hx+(ir3*d[..., 1]).T @ hy+(ir3*d[..., 2]).T @ hh[:, 2]
    return w
x, y, d = GX[ok], GY[ok], dh[ok]; dm = rho*d*dA; rr = r[ok]; inR = rr < Rs; one = inR.astype(float)
hm_ = hm[ok]; zeta = hm_-z0; o = d/(2*np.sqrt(3))
w0 = kern(x, y, np.full_like(x, z0)); wm = kern(x, y, hm_)
wt = 0.5*(kern(x, y, hm_+o)+kern(x, y, hm_-o))
q = lambda v: v/Mt*100; adm = np.abs(dm)
e0, et = w0-one, wt-one
print(f"signed b_i: basis {q(np.sum((e0*dm)[inR])):+.2f} outside {q(np.sum((e0*dm)[~inR])):+.2f} "
      f"wander {q(np.sum((wm-w0)*dm)):+.2f} thickness {q(np.sum((wt-wm)*dm)):+.2f} total {q(np.sum(et*dm)):+.2f} | "
      f"any-density bound: basis {np.sum((np.abs(e0)*adm)[inR])/abs(Mt)*100:.1f} outside {np.sum((np.abs(e0)*adm)[~inR])/abs(Mt)*100:.1f} "
      f"wander {np.sum(np.abs(wm-w0)*adm)/abs(Mt)*100:.1f} thickness {np.sum(np.abs(wt-wm)*adm)/abs(Mt)*100:.2f} "
      f"kappa {np.sum(np.abs(et)*adm)/abs(Mt):.2f}")
print(f"moved mass / net: {adm.sum()/abs(Mt):.2f} (excavated {adm[d < 0].sum()/abs(Mt):.2f}, deposited {adm[d > 0].sum()/abs(Mt):.2f}; "
      f"inside R* {adm[inR].sum()/abs(Mt):.2f});  mean |w-1| {np.average(np.abs(et), weights=adm):.3f}, max {np.abs(et).max():.2f}")
print(f"kernel on z0: inside R* mean {w0[inR].mean():.3f} sd {w0[inR].std():.3f}; outside mean {w0[~inR].mean():.3f} sd {w0[~inR].std():.3f}")
# ── Part 3: second-order closed forms (thickness, cell size) ──
dz, ac = 0.1, np.sqrt(dA)   # w harmonic in x: cell ac*ac*dh average = w + (dh^2-ac^2)/24 d2w/dz2
d2 = (kern(x, y, hm_+dz)+kern(x, y, hm_-dz)-2*wm)/dz**2
print(f"second order: thickness {q(np.sum(d**2/24*d2*dm)):+.2f}%  cell {q(-ac**2/24*np.sum(d2*dm)):+.3f}% "
      f"(a {ac:.2f} m, (kmax a)^2/24 {(kmax*ac)**2/24*100:.1f}%)")
zp = res["zp"]
print(f"stations: {(zp < 0.5).mean()*100:.1f}% within 0.5 m of the sheet, {(zp < 0).mean()*100:.2f}% below z0 (min {zp.min():+.2f} m)")
rows = dict(basis=ai-Mt, outside=a-ai, wander=b-a, thickness=c-b, mesh=e-c)
print("sigma_sys " + f"{sum(abs(v) for v in rows.values())/abs(Mt)*100:.2f}% = sum |b_i| over "
      + ", ".join(f"{k} {q(v):+.2f}" for k, v in rows.items()) + f";  noise 1 sigma {abs(res['sigma_dM']/Mt)*100:.2f}%"
      + f";  error {pct(e):+.2f}% = {abs(e-Mt)/res['sigma_dM']:.2f} sigma")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import figstyle as FIG  # noqa: E402  shared figure style (MCMC journal look)
B, O = FIG.BLUE, FIG.VERMILLION
fig, ax = plt.subplots(figsize=(FIG.TXT_W, 2.4)); bx = ax.twinx()
eb = np.arange(0, 24.5, 0.5); cb = 0.5*(eb[1:]+eb[:-1]); ib = np.digitize(rr, eb)-1
ring = lambda v, f: np.array([f(v[ib == i]) if (ib == i).any() else np.nan for i in range(len(cb))])
share = np.array([adm[ib == i].sum() for i in range(len(cb))])/adm.sum()/0.5
bx.bar(cb, share, width=0.45, color="0.88", edgecolor="w", lw=0.3, zorder=0)
bx.set_ylabel("Moved Mass per m  [share]", color="0.5")
bx.tick_params(colors="0.5"); bx.set_ylim(0, 3*share.max()); bx.spines["top"].set_visible(False)
ax.set_zorder(1); ax.patch.set_visible(False)
rp = np.linspace(0.01, 24, 2000)
ax.plot(rp, rp < Rs, "k", lw=0.8, label="Ideal $1_{R^*}$")
for v, col, mk, lab in [(w0, B, "o", r"$w$ on $z_0$"), (wm, O, "s", r"$w$ at Column Middle")]:
    mu, sd = ring(v, np.mean), ring(v, np.std)
    ax.fill_between(cb, mu-sd, mu+sd, color=col, alpha=0.18, lw=0)
    ax.plot(cb, mu, "-"+mk, lw=0.9, ms=3.2, color=col, mec="w", mew=0.5, label=lab+r", Ring Mean $\pm$ s.d.")
ax.axvline(Rs, color="0.6", lw=0.6, ls=":"); ax.set_xlim(0, 24)
ax.set_xlabel(r"Distance from TAG Centre $\rho$  [m]"); ax.set_ylabel("Mass Kernel $w$  [kg/kg]")
ax.grid(True, axis="y"); ax.set_axisbelow(True)
FIG.legend_above(ax, ncol=3, fontsize=FIG.FS_NOTE)
FIG.fit_width(fig); FIG.save(fig, os.path.join(HERE, "ch_thin_sheet_kernel.pdf")); print(f"done {time.time()-t0:.0f}s")
