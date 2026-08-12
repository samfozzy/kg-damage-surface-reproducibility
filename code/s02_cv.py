"""
Stage 2 - Country-grouped cross-validation with a CORRECT ablation for every model.

Bug fixed relative to the original p2_main.py: the hybrid was previously fitted on the
full feature matrix in BOTH the 'all features' and the 'climate removed' arms, which
forced dR2 == 0 by construction. The hybrid now honours the feature subset, and its
theory backbone degenerates gracefully when the temperature deviations are withheld.

Outputs: out/cv.json
"""
import numpy as np, pandas as pd, json
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb, lightgbm as lgb

SEED = 42
np.random.seed(SEED)

d = pd.read_csv('out/panel_final.csv')
FEATS = ['T_dev', 'T_dev_l1', 'T_base_adj', 'abslat', 'lgdppc_l1']
CLIM_WEATHER = ['T_dev', 'T_dev_l1']              # identifying weather variation
CLIM_ALL = ['T_dev', 'T_dev_l1', 'T_base_adj']    # weather + baseline climate

X = d[FEATS].values
y = d.g_res.values
grp = d.iso_code.values
folds = list(GroupKFold(5).split(X, y, grp))


class BurkeHybrid:
    """Theory-guided: interaction-quadratic backbone + LightGBM residual branch.

    `has_dev` / `has_base` record which theory inputs survive the ablation, so the
    backbone reduces to the largest representable subset of equation (9) rather than
    silently reading columns that were supposed to be withheld.
    """

    def __init__(self, i_dev=None, i_base=None, n_est=400, lr=0.03):
        self.i_dev, self.i_base, self.n_est, self.lr = i_dev, i_base, n_est, lr

    def _design(self, X):
        cols = [np.ones(len(X))]
        if self.i_dev is not None:
            Td = X[:, self.i_dev]
            cols += [Td, Td ** 2]
            if self.i_base is not None:
                cols.append(Td * X[:, self.i_base])
        return np.column_stack(cols)

    def fit(self, Xtr, ytr):
        A = self._design(Xtr)
        self.coef = np.linalg.lstsq(A, ytr, rcond=None)[0]
        r = ytr - A @ self.coef
        self.gbm = lgb.LGBMRegressor(
            n_estimators=self.n_est, learning_rate=self.lr, num_leaves=15,
            min_child_samples=40, subsample=0.8, reg_lambda=2,
            random_state=SEED, verbose=-1).fit(Xtr, r)
        return self

    def predict(self, X):
        return self._design(X) @ self.coef + self.gbm.predict(X)


def mk(name, i_dev, i_base):
    if name == 'Ridge':    return Ridge(1.0)
    if name == 'RF':       return RandomForestRegressor(n_estimators=500, max_depth=8,
                                                        min_samples_leaf=20, n_jobs=-1,
                                                        random_state=SEED)
    if name == 'XGBoost':  return xgb.XGBRegressor(n_estimators=500, learning_rate=0.03,
                                                   max_depth=3, subsample=0.8,
                                                   colsample_bytree=0.8, reg_lambda=2,
                                                   random_state=SEED, n_jobs=-1)
    if name == 'LightGBM': return lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03,
                                                    num_leaves=15, min_child_samples=40,
                                                    subsample=0.8, colsample_bytree=0.8,
                                                    reg_lambda=2, random_state=SEED, verbose=-1)
    if name == 'MLP':      return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2,
                                               max_iter=800, random_state=SEED)
    if name == 'BurkeHybrid': return BurkeHybrid(i_dev, i_base)
    raise ValueError(name)


MODELS = ['Ridge', 'RF', 'XGBoost', 'LightGBM', 'MLP', 'BurkeHybrid']


def cv_scores(feats):
    """Every model, including the hybrid, sees ONLY `feats`."""
    idx = [FEATS.index(f) for f in feats]
    i_dev = feats.index('T_dev') if 'T_dev' in feats else None
    i_base = feats.index('T_base_adj') if 'T_base_adj' in feats else None
    Xs = X[:, idx]
    out, preds = {}, {}
    for name in MODELS:
        oof = np.full(len(y), np.nan)
        for trn, tst in folds:
            sc = StandardScaler().fit(Xs[trn])
            m = mk(name, i_dev, i_base)
            if name == 'BurkeHybrid':          # scale-free by construction
                m.fit(Xs[trn], y[trn]); oof[tst] = m.predict(Xs[tst])
            else:
                m.fit(sc.transform(Xs[trn]), y[trn])
                oof[tst] = m.predict(sc.transform(Xs[tst]))
        out[name] = float(1 - np.sum((y - oof) ** 2) / np.sum((y - y.mean()) ** 2))
        preds[name] = oof
    return out, preds


r2_full, oof = cv_scores(FEATS)
r2_now = cv_scores([f for f in FEATS if f not in CLIM_WEATHER])[0]
r2_noc = cv_scores([f for f in FEATS if f not in CLIM_ALL])[0]

ens = (oof['LightGBM'] + oof['BurkeHybrid'] + oof['RF']) / 3
r2_full['Ensemble'] = float(1 - np.sum((y - ens) ** 2) / np.sum((y - y.mean()) ** 2))

res = {}
for m in MODELS:
    res[m] = dict(R2_full=r2_full[m], R2_no_weather=r2_now[m], R2_no_climate=r2_noc[m],
                  dR2_weather=r2_full[m] - r2_now[m], dR2_climate=r2_full[m] - r2_noc[m])
res['Ensemble'] = dict(R2_full=r2_full['Ensemble'], R2_no_weather=float('nan'),
                       R2_no_climate=float('nan'), dR2_weather=float('nan'),
                       dR2_climate=float('nan'))

print('%-13s %9s %9s %9s %9s %9s' %
      ('model', 'R2_full', 'R2_noWx', 'R2_noClim', 'dR2_Wx', 'dR2_Clim'))
for m, v in res.items():
    print('%-13s %9.4f %9.4f %9.4f %9.4f %9.4f' %
          (m, v['R2_full'], v['R2_no_weather'], v['R2_no_climate'],
           v['dR2_weather'], v['dR2_climate']))

json.dump(res, open('out/cv.json', 'w'), indent=1)
np.savez('out/oof.npz', y=y, **oof)
print('\nsd(residual growth) = %.2f pp' % y.std())
