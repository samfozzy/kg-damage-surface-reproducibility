"""
Stage 4 - Ground-truth attribution audit on a SELF-SPECIFIED generative process.

The original version of this experiment used an external synthetic dataset whose
generative structure was known only from a data dictionary. Here the DGP is written
down explicitly below, so the true attribution ordering holds by construction rather
than by description, and the audit is replicated across R independent draws.

Generative process (country i = 1..N, year t = 1..T):

    v_i        ~ N(0,1)                       latent, time-invariant vulnerability
    lat_i      ~ U(-60,60)                    real geography
    lon_i      ~ U(-180,180)                  PLACEBO (static)
    area_i     ~ LogNormal                    PLACEBO (static)
    Tbar_i     = 27 - 0.30|lat_i| + N(0,1.5)  baseline climate
    Tdev_it    ~ N(0, 0.40)                   weather deviation (matches real panel)
    C_i        = 0.9 v_i + N(0,0.4)           coastal risk   - TRUE, static
    D_it       = 0.7 v_i + 0.5 Tdev_it + N(0,0.6)  drought    - TRUE, time-varying
    H_it       = 1.2 Tdev_it + N(0,0.7)       heatwave days   - PARTIAL
    W_it       = 0.8 Tdev_it + N(0,0.9)       wildfires       - PARTIAL
    R_it       = AR(1), rho=0.8               PLACEBO (time-varying, non-causal)

    Y_it = th1 * Tdev_it * (Tbar_i - 13) + th2 * v_i + th3 * D_it + N(0, sig)

Y is climate-attributable GDP loss. Tdev is a documented driver whose effect is
moderated by baseline climate exactly as in the empirical model. v_i is latent and is
NOT supplied to the learner, so the only route to it is through country identity -
which static geography supplies uniquely. R_it is included so that the within-
transformation remedy is not trivially advantaged: it survives demeaning.

Outputs: out/audit.json, out/audit_reps.csv, out/audit_shap.npz
"""
import numpy as np, pandas as pd, json
import lightgbm as lgb, shap
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.model_selection import GroupKFold

SEED = 42
N_COUNTRY, N_YEAR, R_REPS = 150, 40, 20
# TH2 is set large relative to TH1 so that the latent country factor dominates the
# weather signal by roughly the ratio observed in the real panel (residual growth SD
# 5.9 pp against marginal weather effects of a few tenths of a pp). This is the
# regime in which identity leakage is a live hazard.
TH1, TH2, TH3, SIG = -0.030, 2.00, 0.45, 0.80

FEATS = ['Tdev', 'Drought', 'CoastRisk', 'Heatwave', 'Wildfire', 'Lon', 'Area', 'Recycle']
# 2 = documented driver, 1 = partial (driver-derived), 0 = placebo
TRUTH = dict(Tdev=2, Drought=2, CoastRisk=2, Heatwave=1, Wildfire=1,
             Lon=0, Area=0, Recycle=0)
STATIC = {'CoastRisk', 'Lon', 'Area'}
PLACEBO = [f for f in FEATS if TRUTH[f] == 0]
DRIVER = [f for f in FEATS if TRUTH[f] == 2]


def simulate(seed):
    rng = np.random.RandomState(seed)
    i = np.repeat(np.arange(N_COUNTRY), N_YEAR)
    v = rng.normal(size=N_COUNTRY)
    lat = rng.uniform(-60, 60, N_COUNTRY)
    lon = rng.uniform(-180, 180, N_COUNTRY)
    area = np.exp(rng.normal(12, 1.5, N_COUNTRY))
    Tbar = 27 - 0.30 * np.abs(lat) + rng.normal(0, 1.5, N_COUNTRY)
    n = N_COUNTRY * N_YEAR
    Tdev = rng.normal(0, 0.40, n)
    Cst = (0.9 * v + rng.normal(0, 0.4, N_COUNTRY))[i]
    Dro = 0.7 * v[i] + 0.5 * Tdev + rng.normal(0, 0.6, n)
    Hea = 1.2 * Tdev + rng.normal(0, 0.7, n)
    Wld = 0.8 * Tdev + rng.normal(0, 0.9, n)
    rec = np.zeros(n)
    e = rng.normal(0, 0.5, n)
    for k in range(1, n):
        rec[k] = rec[k - 1] * 0.8 + e[k] if k % N_YEAR else e[k]
    Y = (TH1 * Tdev * (Tbar[i] - 13) + TH2 * v[i] + TH3 * Dro + rng.normal(0, SIG, n))
    return pd.DataFrame(dict(iso=i, year=np.tile(np.arange(N_YEAR), N_COUNTRY),
                             Tdev=Tdev, Drought=Dro, CoastRisk=Cst, Heatwave=Hea,
                             Wildfire=Wld, Lon=lon[i], Area=area[i], Recycle=rec, Y=Y))


def audit(df, within):
    X = df[FEATS].copy()
    y = df.Y.values.copy()
    if within:
        X = X.groupby(df.iso).transform(lambda c: c - c.mean())
        y = y - pd.Series(y).groupby(df.iso).transform('mean').values
    Xv = X.values
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                          min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED, verbose=-1).fit(Xv, y)
    # grouped-CV fit, for reference
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(Xv, y, df.iso):
        mm = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                               min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
                               random_state=SEED, verbose=-1).fit(Xv[tr], y[tr])
        oof[te] = mm.predict(Xv[te])
    r2 = 1 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2)

    sv = shap.TreeExplainer(m).shap_values(Xv)
    imp = np.abs(sv).mean(0)
    s = pd.Series(imp, index=FEATS).sort_values(ascending=False)
    rank = {f: int(list(s.index).index(f)) + 1 for f in FEATS}

    truth = np.array([TRUTH[f] for f in FEATS])
    rho = spearmanr(truth, imp).statistic
    dvals = imp[[FEATS.index(f) for f in DRIVER]]
    pvals = imp[[FEATS.index(f) for f in PLACEBO]]
    u = mannwhitneyu(dvals, pvals, alternative='greater')
    auc = u.statistic / (len(dvals) * len(pvals))
    # fair comparison restricted to time-varying features (demeaning zeroes statics)
    tv = [f for f in FEATS if f not in STATIC]
    tvi = imp[[FEATS.index(f) for f in tv]]
    tvt = np.array([TRUTH[f] for f in tv])
    dv2, pv2 = tvi[tvt == 2], tvi[tvt == 0]
    auc_tv = mannwhitneyu(dv2, pv2, alternative='greater').statistic / (len(dv2) * len(pv2))
    j = FEATS.index('Tdev')
    slope = np.cov(Xv[:, j], sv[:, j])[0, 1] / np.var(Xv[:, j])
    return dict(rank_temp=rank['Tdev'], rank_lon=rank['Lon'], rank_area=rank['Area'],
                rho=float(rho), auc=float(auc), auc_tv=float(auc_tv),
                p_auc=float(u.pvalue), slope=float(slope), r2=float(r2),
                imp={f: float(v) for f, v in zip(FEATS, imp)})


import os, sys, time
MAXSEC = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
t0 = time.time()
CK = 'out/audit_ckpt.csv'
rows = pd.read_csv(CK).to_dict('records') if os.path.exists(CK) else []
done_reps = {int(r['rep']) for r in rows}
keep = None
for r in range(R_REPS):
    if r in done_reps:
        continue
    if time.time() - t0 > MAXSEC:
        break
    df = simulate(SEED + r)
    out = {}
    for lab, w in [('pooled', False), ('within', True)]:
        a = audit(df, w)
        out[lab] = a['imp']
        a = {k: v for k, v in a.items() if k != 'imp'}
        a.update(rep=r, arm=lab)
        rows.append(a)
    if r == 0:
        json.dump(out, open('out/audit_imp_rep0.json', 'w'), indent=1)
    pd.DataFrame(rows).to_csv(CK, index=False)
    print('rep %2d | pooled: temp rank %d, rho %.2f, AUC %.2f | within: temp rank %d, rho %.2f, AUC %.2f'
          % (r, rows[-2]['rank_temp'], rows[-2]['rho'], rows[-2]['auc'],
             rows[-1]['rank_temp'], rows[-1]['rho'], rows[-1]['auc']), flush=True)

R = pd.DataFrame(rows)
if R.rep.nunique() < R_REPS:
    print('PAUSED at %d/%d reps - rerun to continue' % (R.rep.nunique(), R_REPS))
    sys.exit(0)
R.to_csv('out/audit_reps.csv', index=False)
keep = json.load(open('out/audit_imp_rep0.json'))

summ = {}
for lab in ['pooled', 'within']:
    g = R[R.arm == lab]
    summ[lab] = dict(
        rank_temp_median=float(g.rank_temp.median()),
        rank_temp_iqr=[float(g.rank_temp.quantile(.25)), float(g.rank_temp.quantile(.75))],
        share_temp_rank1=float((g.rank_temp == 1).mean()),
        share_placebo_beats_temp=float(((g.rank_lon < g.rank_temp) |
                                        (g.rank_area < g.rank_temp)).mean()),
        rho_mean=float(g.rho.mean()), rho_sd=float(g.rho.std()),
        auc_mean=float(g.auc.mean()), auc_tv_mean=float(g.auc_tv.mean()),
        slope_mean=float(g.slope.mean()),
        share_slope_correct_sign=float((g.slope < 0).mean()),
        r2_mean=float(g.r2.mean()))
summ['dgp'] = dict(n_country=N_COUNTRY, n_year=N_YEAR, reps=R_REPS,
                   th1=TH1, th2=TH2, th3=TH3, sigma=SIG, truth=TRUTH)
summ['imp_rep0'] = keep

print('\n%-28s %12s %12s' % ('', 'pooled', 'within'))
for k in ['rank_temp_median', 'share_temp_rank1', 'share_placebo_beats_temp',
          'rho_mean', 'auc_mean', 'auc_tv_mean', 'share_slope_correct_sign', 'r2_mean']:
    print('%-28s %12.3f %12.3f' % (k, summ['pooled'][k], summ['within'][k]))

json.dump(summ, open('out/audit.json', 'w'), indent=1)
np.savez('out/audit_shap.npz',
         feats=np.array(FEATS),
         pooled=np.array([keep['pooled'][f] for f in FEATS]),
         within=np.array([keep['within'][f] for f in FEATS]),
         truth=np.array([TRUTH[f] for f in FEATS]))
print('\nsaved out/audit.json')
