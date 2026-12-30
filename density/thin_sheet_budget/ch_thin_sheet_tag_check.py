"""TAG thin-sheet error check: numbers in ch_thin_sheet_error.pdf (this folder) (run from anywhere).

The wavenumbers are those of the pipeline's basis, bennu_tag.ch_basis (GLOBAL's
normalized set: alpha = 100, m < 6, one radial mode per k R* in KR_SET)."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "common"), os.path.join(ROOT, "density")]
os.chdir(ROOT)
import bennu_tag as T
Rs = T.R_STAR_SI; bs = T.ch_basis(Rs); kz = bs["k"][bs["m"] == 0]
Pp = T.load_terrain_points("meshes/Bennu_preTag.obj"); Pq = T.load_terrain_points("meshes/Bennu_afterTag.obj")
gx, gy, GX, GY = T.common_grid(Pp, Pq, grid_res=0.30)
hp = T.height_map(Pp, GX, GY); hq = T.height_map(Pq, GX, GY); dh = hq-hp
dA = (gx[1]-gx[0])*(gy[1]-gy[0])
cx, cy = T.locate_tag_site(dh, GX, GY); r = np.hypot(GX-cx, GY-cy); foot = r < Rs
z0 = T.differential_sheet_plane(hp, hq, foot, fallback=float(hp[foot].mean()))
d = dh[foot]; zeta = 0.5*(hp+hq)[foot]-z0; rho = r[foot]; phi = np.arctan2((GY-cy)[foot], (GX-cx)[foot])
w = np.abs(d); mv = w > 1e-3
print(f"z0={z0:.3f}  pre-mean={hp[foot].mean():.3f}  cells={foot.sum()} moved(|dh|>1mm)={mv.sum()}")
print(f"dh: min {d.min():.3f} max {d.max():.3f}  sum dh*dA={d.sum()*dA:.2f} m3  exc {d[d<0].sum()*dA:.2f} dep {d[d>0].sum()*dA:.2f}")
q = lambda x, p: np.percentile(x, p)
# |dh|-weighted stats (mass-weighted)
def wq(x, p):
    i = np.argsort(x); c = np.cumsum(w[i]); return x[i][np.searchsorted(c, p/100*c[-1])]
print(f"|dh| mass-weighted: median {wq(w,50):.3f} p90 {wq(w,90):.3f} p99 {wq(w,99):.3f} max {w.max():.3f}  rms {np.sqrt(np.average(d**2,weights=w)):.3f}")
print(f"zeta mass-weighted: mean(signed dh) {np.sum(d*zeta)/d.sum():.2e}  mean|dh|-w {np.average(zeta,weights=w):.3f} std {np.sqrt(np.average(zeta**2,weights=w)):.3f} min {zeta[mv].min():.3f} max {zeta[mv].max():.3f}")
s2 = np.sum(d*(zeta**2+d**2/12))/d.sum(); print(f"s (signed) = {np.sqrt(s2) if s2>0 else s2:.3f}  thickness part sqrt(sum d*d^2/12/sum d)={np.sqrt(np.sum(d**3/12)/d.sum()) if np.sum(d**3)/d.sum()>0 else 'neg'}")
kmax = bs["k"].max(); print(f"basis: {bs['n_coef']} coefficients, k_max {kmax:.3f} /m, lambda_min {2*np.pi/kmax:.2f} m; "
      f"eps = 5%: |zeta| <= {0.05/kmax:.3f} m, |dh| <= {np.sqrt(24*0.05)/kmax:.2f} m")
S = lambda u: np.where(np.abs(u) < 1e-8, 1.0, np.sinh(u/2)/(u/2+1e-300))
for lab, k in [("kmax", kmax), ("1/R*", 1/Rs)]:
    e = S(k*w)-1
    print(f"thickness err at {lab} (k={k:.3f}): mass-w mean {np.average(e,weights=w)*100:.2f}%  max {e.max()*100:.1f}%  mass frac >5%: {w[e>0.05].sum()/w.sum()*100:.1f}%")
print(f"mass frac with |dh|>sqrt(24 eps)/kmax: {w[w>np.sqrt(24*0.05)/kmax].sum()/w.sum()*100:.1f}%;  lam where max|dh| gives 5%: {2*np.pi*w.max()/1.0874:.2f} m; p90: {2*np.pi*wq(w,90)/1.0874:.2f} m")
# per-column wander / combined errors (volume-weighted)
az = np.abs(zeta)
print(f"|zeta| vol-w: median {wq(az,50):.3f} p90 {wq(az,90):.3f} max {az.max():.3f}; mean zeta {np.average(zeta,weights=w):.3f} rms {np.sqrt(np.average(zeta**2,weights=w)):.3f}")
for eps in (0.05, 0.01):
    print(f"vol frac |zeta|<=eps/kmax ({eps}): {w[az<=eps/kmax].sum()/w.sum()*100:.1f}%;  lam for rms/p90/max zeta: "
          f"{2*np.pi*np.sqrt(np.average(zeta**2,weights=w))/np.log(1+eps):.0f} {2*np.pi*wq(az,90)/np.log(1+eps):.0f} {2*np.pi*az.max()/np.log(1+eps):.0f} m")
for lab, k in [("kmax", kmax), ("1/R*", 1/Rs), ("k_min zonal", kz.min())]:
    ew = np.exp(k*zeta)-1; eb = np.exp(k*zeta)*S(k*w)-1
    print(f"{lab} k={k:.3f}: wander |e| vol-w mean {np.average(np.abs(ew),weights=w)*100:.1f}% median {wq(np.abs(ew),50)*100:.1f}% max {np.abs(ew).max()*100:.0f}%  | both mean {np.average(np.abs(eb),weights=w)*100:.1f}% median {wq(np.abs(eb),50)*100:.1f}%")
