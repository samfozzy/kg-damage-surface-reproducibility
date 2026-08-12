"""
Stage 3 - Damage surface, support diagnostics, country-block bootstrap, +2C damages.

Changes relative to the original p2_curves.py:
  * grid refined from 16 points (2 C spacing) to 31 points (1 C spacing)
  * bootstrap raised from B=40 to B=500; crossings AND non-crossings are counted
  * zero crossing obtained by linear interpolation, not by grid-cell midpoint
  * a locally-supported marginal-effect curve is computed alongside the partial-
    dependence curve, so extrapolation into empty regions of baseline climate is
    visible rather than silent
  * +2 C damages computed by INTEGRATING the marginal-effect curve (equation 15),
    which is what the paper claims; the old direct `X[:,0]+=2` shift is gone
  * damages also recomputed on AREA baselines to quantify incidence sensitivity
  * resumable: bootstrap replicates are checkpointed, so the stage can be run in
    chunks on a single core.

Usage:  python3 code/s03_curves.py [B] [max_seconds]
Outputs: out/curves.npz, out/boot_ckpt.npz, out/damages2C.csv, out/support.csv
"""
import numpy as np, pandas as pd, pickle, sys, time, os
import lightgbm as lgb

SEED = 42
B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
MAXSEC = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
np.random.seed(SEED)
t0 = time.time()

d = pd.read_csv('out/panel_final.csv')
FEATS = ['T_dev', 'T_dev_l1', 'T_base_adj', 'abslat', 'lgdppc_l1']
X = d[FEATS].values
y = d.g_res.values
anchor = pickle.load(open('out/anchor.pkl', 'rb'))
b1, b2 = anchor['b1'], anchor['b2']

GRID = np.linspace(0, 30, 31)          # 1 C spacing
H = 0.5
I_DEV, I_BASE = 0, 2


class BurkeHybrid:
    """Interaction-quadratic theory backbone + gradient-boosted residual branch."""

    def __init__(self, n_est=300, lr=0.04):
        self.n_est, self.lr = n_est, lr

    def _design(self, X):
        Td, Tb = X[:, I_DEV], X[:, I_BASE]
        return np.column_stack([np.ones(len(X)), Td, Td ** 2, Td * Tb])

    def fit(self, Xtr, ytr):
        A = self._design(Xtr)
        self.coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
        self.gbm = lgb.LGBMRegressor(
            n_estimators=self.n_est, learning_rate=self.lr, num_leaves=15,
            min_child_samples=40, subsample=0.8, reg_lambda=2,
            random_state=SEED, verbose=-1).fit(Xtr, ytr - A @ self.coef)
        return self

    def predict(self, X):
        return self._design(X) @ self.coef + self.gbm.predict(X)


rng_sub = np.random.RandomState(7)
SUB = rng_sub.choice(len(X), size=min(1500, len(X)), replace=False)
BASE = X[SUB]

# design matrices for the marginal-effect curve, built once and reused
_G, _n = len(GRID), len(BASE)
_P = np.repeat(BASE[None, :, :], _G, axis=0).reshape(_G * _n, -1)
_M = _P.copy()
_tb = np.repeat(GRID, _n)
_P[:, I_BASE] = _tb; _M[:, I_BASE] = _tb
_P[:, I_DEV] += H;   _M[:, I_DEV] -= H


def me_curve(model):
    dp = (model.predict(_P) - model.predict(_M)).reshape(_G, _n)
    return dp.mean(axis=1) / (2 * H)


def me_curve_local(model, Xall=X, grid=GRID, h=H, bw=2.0, nmin=100):
    """Marginal effect evaluated only on observations whose OWN baseline climate is
    within `bw` of the grid point. NaN where support is too thin to average."""
    out, cnt = [], []
    for Tb in grid:
        m = np.abs(Xall[:, I_BASE] - Tb) <= bw
        cnt.append(int(m.sum()))
        if m.sum() < nmin:
            out.append(np.nan); continue
        Xs = Xall[m]
        if len(Xs) > 1500:
            Xs = Xs[np.random.RandomState(11).choice(len(Xs), 1500, False)]
        Xp = Xs.copy(); Xm = Xs.copy()
        Xp[:, I_DEV] += h; Xm[:, I_DEV] -= h
        out.append(np.mean(model.predict(Xp) - model.predict(Xm)) / (2 * h))
    return np.array(out), np.array(cnt)


def crossing(c, grid=GRID):
    """First downward zero crossing, linearly interpolated (not grid-quantised)."""
    k = np.where(np.diff(np.sign(c)) < 0)[0]
    if len(k) == 0:
        return np.nan
    i = k[0]
    return grid[i] + (grid[i + 1] - grid[i]) * c[i] / (c[i] - c[i + 1])


# ------------------------------------------------------------------ main curves
MAIN = 'out/main_curves.npz'
if not os.path.exists(MAIN):
    hyb = BurkeHybrid(n_est=300).fit(X, y)
    c_hyb = me_curve(hyb)
    c_loc, n_loc = me_curve_local(hyb)
    lgf = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                            reg_lambda=2, random_state=SEED, verbose=-1).fit(X, y)
    c_lgb = me_curve(lgf)
    np.savez(MAIN, hyb=c_hyb, lgbc=c_lgb, local=c_loc, n_local=n_loc)
    pickle.dump(hyb, open('out/hybrid.pkl', 'wb'))
    print('main curves saved; hybrid crossing %.2f C (anchor T* %.2f C)'
          % (crossing(c_hyb), anchor['Topt']))
z = np.load(MAIN)
c_hyb, c_lgb, c_loc, n_loc = z['hyb'], z['lgbc'], z['local'], z['n_local']
c_bur = b1 + 2 * b2 * GRID
hyb = pickle.load(open('out/hybrid.pkl', 'rb'))

# ------------------------------------------------------- resumable bootstrap
CKPT = 'out/boot_ckpt.npz'
done = np.load(CKPT)['curves'] if os.path.exists(CKPT) else np.zeros((0, len(GRID)))
isos = d.iso_code.unique()
gidx = {i: d.index[d.iso_code == i].values for i in isos}
acc = list(done)
while len(acc) < B and time.time() - t0 < MAXSEC:
    rng = np.random.RandomState(1000 + len(acc))
    ii = np.concatenate([gidx[i] for i in rng.choice(isos, len(isos), True)])
    acc.append(me_curve(BurkeHybrid(n_est=300).fit(X[ii], y[ii])))
    if len(acc) % 25 == 0:
        np.savez(CKPT, curves=np.array(acc))
        print('  boot %d/%d  (%.0fs)' % (len(acc), B, time.time() - t0), flush=True)
curves = np.array(acc)
np.savez(CKPT, curves=curves)
if len(curves) < B:
    print('PAUSED at %d/%d replicates - rerun to continue' % (len(curves), B))
    sys.exit(0)

# ------------------------------------------------------------------ summarise
lo, hi = np.percentile(curves, [5, 95], axis=0)
xings = np.array([crossing(c) for c in curves])
ok = ~np.isnan(xings)
xs = xings[ok]
T_star = crossing(c_hyb)
print('\nB = %d replicates; %d (%.0f%%) produced a downward zero crossing'
      % (len(curves), ok.sum(), 100 * ok.mean()))
print('point estimate T* = %.2f C | bootstrap 5/50/95 = %.1f / %.1f / %.1f C'
      % (T_star, *np.percentile(xs, [5, 50, 95])))
print('replicates with ME(28 C) < 0 : %.2f' % np.mean(curves[:, 28] < 0))
print('replicates with ME(5 C)  > 0 : %.2f' % np.mean(curves[:, 5] > 0))
print('replicates with ME(15 C) < 0 : %.2f' % np.mean(curves[:, 15] < 0))

np.savez('out/curves.npz', grid=GRID, hyb=c_hyb, lgbc=c_lgb, burke=c_bur,
         local=c_loc, n_local=n_loc, lo=lo, hi=hi, boot=curves,
         xings=xings, T_star=T_star, n_cross=int(ok.sum()), B=len(curves))
pd.DataFrame(dict(T_base=GRID, n_within_2C=n_loc, me_pdp=c_hyb,
                  me_local=c_loc)).round(4).to_csv('out/support.csv', index=False)

# --------------------------------------------------- +2 C damages by integration
def integrate(curve, T0, delta=2.0, npts=201):
    s = np.linspace(T0, T0 + delta, npts)
    return float(np.trapezoid(np.interp(s, GRID, curve), s))


rec = d[d.year >= 2013]
cur = (rec.groupby(['iso_code', 'country'])
          .agg(T_base_adj=('T_base_adj', 'first'), T_base_area=('T_base', 'first'),
               anom_recent=('temp_anom', 'mean')).reset_index())
cur['T_now_adj'] = cur.T_base_adj + cur.anom_recent
cur['T_now_area'] = cur.T_base_area + cur.anom_recent
cur['in_support'] = (cur.T_now_adj >= GRID[0]) & (cur.T_now_adj + 2 <= GRID[-1])
cur['dmg2C'] = [integrate(c_hyb, t) for t in cur.T_now_adj]
cur['dmg2C_lo'] = [integrate(lo, t) for t in cur.T_now_adj]
cur['dmg2C_hi'] = [integrate(hi, t) for t in cur.T_now_adj]
cur['dmg2C_area'] = [integrate(c_hyb, t) for t in cur.T_now_area]
cur['rank_adj'] = cur.dmg2C.rank()
cur['rank_area'] = cur.dmg2C_area.rank()
cur['rank_shift'] = (cur.rank_adj - cur.rank_area).abs()
cur = cur.sort_values('dmg2C').reset_index(drop=True)
cur.round(4).to_csv('out/damages2C.csv', index=False)

print('\n+2 C curve-integrated damages: %d countries, %d negative, %d positive, %d outside grid support'
      % (len(cur), (cur.dmg2C < 0).sum(), (cur.dmg2C > 0).sum(), (~cur.in_support).sum()))
cols = ['country', 'T_now_adj', 'dmg2C', 'dmg2C_lo', 'dmg2C_hi']
print(cur[cols].head(6).round(2).to_string(index=False))
print(cur[cols].tail(5).round(2).to_string(index=False))
print('\nGhana:'); print(cur[cur.iso_code == 'GHA'][cols].round(2).to_string(index=False))
print('\nrank correlation adjusted vs area exposure = %.4f | max shift = %d places'
      % (cur.dmg2C.corr(cur.dmg2C_area, method='spearman'), cur.rank_shift.max()))
print(cur.nlargest(6, 'rank_shift')[['country', 'T_now_area', 'T_now_adj',
                                     'dmg2C_area', 'dmg2C', 'rank_shift']].round(2).to_string(index=False))
cc = cur.merge(d[['iso_code', 'Continent']].drop_duplicates(), on='iso_code')
print('\nContinental means (pp/yr):')
print(cc.groupby('Continent').dmg2C.agg(['mean', 'count']).round(2).to_string())
cc.groupby('Continent').dmg2C.mean().round(3).to_csv('out/continent.csv')
print('\nelapsed %.0fs' % (time.time() - t0))
