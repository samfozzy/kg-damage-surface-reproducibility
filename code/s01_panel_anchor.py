"""
Stage 1 - Panel construction, complete specification map, FWL residualization, anchor.
Paper 9: Theory-guided ML for the temperature-growth damage surface.

The specification map is a full crossing of
    exposure  in {area-averaged, population-adjusted}
    trends    in {none, country-linear, country-quadratic}
so that the marginal contribution of EACH design choice is identified.

Outputs: out/panel_final.csv, out/anchor.pkl, out/spec_table.json, out/exposure_gap.csv
"""
import numpy as np, pandas as pd, json, pickle
import statsmodels.formula.api as smf

SEED = 42
np.random.seed(SEED)

d = pd.read_csv('panel_burke2.csv').sort_values(['iso_code', 'year']).reset_index(drop=True)
d['t_trend'] = d.year - d.year.min()
d['t_trend2'] = d.t_trend ** 2
d['Tarea'] = d['Tlev']
d['Tarea2'] = d['Tarea'] ** 2
d['lgdppc_l1'] = d.groupby('iso_code')['lgdppc'].shift(1)
d['temp_anom_l1'] = d.groupby('iso_code')['temp_anom'].shift(1)

# ------------------------------------------------ climatology plausibility screen
# Country annual-mean temperature is a smooth function of |latitude| to first order.
# Regressing the 1951-80 climatology on a quadratic in |lat| and flagging large
# residuals catches merge and territorial-definition errors before they reach the
# estimates. Residuals beyond 4 SD are excluded and documented.
scr = d.groupby(['iso_code', 'country'])[['T_base', 'abslat']].first().dropna().reset_index()
Z = np.column_stack([np.ones(len(scr)), scr.abslat, scr.abslat ** 2])
bet = np.linalg.lstsq(Z, scr.T_base, rcond=None)[0]
scr['resid'] = scr.T_base - Z @ bet
scr['z'] = scr.resid / scr.resid.std()
DROP = sorted(scr.loc[scr.z.abs() > 4, 'iso_code'])
print('Climatology screen: residual SD = %.2f C; flagged at |z| > 4: %s' %
      (scr.resid.std(), DROP if DROP else 'none'))
print(scr.reindex(scr.z.abs().sort_values(ascending=False).index)
      [['country', 'abslat', 'T_base', 'resid', 'z']].head(6).round(2).to_string(index=False))
# DNK: the Berkeley Earth "Denmark" country series aggregates the Kingdom of Denmark
# including Greenland, giving a 1951-80 mean of -17.9 C against a Danish national
# mean near +8 C. The series is unusable as a national climatology and is dropped.
scr.round(3).to_csv('out/climatology_screen.csv', index=False)
d = d[~d.iso_code.isin(DROP)].reset_index(drop=True)

full = d.dropna(subset=['growth', 'Ta', 'Tarea']).reset_index(drop=True)
lagd = d.dropna(subset=['growth', 'Ta', 'lgdppc_l1', 'temp_anom_l1', 'abslat']).reset_index(drop=True)

print('FULL sample : %d obs, %d countries, %d-%d' %
      (len(full), full.iso_code.nunique(), full.year.min(), full.year.max()))
print('LAG  sample : %d obs, %d countries, %d-%d' %
      (len(lagd), lagd.iso_code.nunique(), lagd.year.min(), lagd.year.max()))
print()

FE = 'C(iso_code) + C(year)'
TRENDS = {
    'none':      FE,
    'linear':    FE + ' + C(iso_code):t_trend',
    'quadratic': FE + ' + C(iso_code):t_trend + C(iso_code):t_trend2',
}
EXPOSURE = {'area': 'Tarea', 'adjusted': 'Ta'}


def run(v, rhs, dat):
    m = smf.ols('growth ~ %s + %s2 + %s' % (v, v, rhs), data=dat).fit(
        cov_type='cluster', cov_kwds={'groups': dat.iso_code})
    b1, b2 = m.params[v], m.params[v + '2']
    p2 = m.pvalues[v + '2']
    concave_sig = (b2 < 0) and (p2 < 0.05)
    return dict(b1=float(b1), b2=float(b2), se_b2=float(m.bse[v + '2']),
                p_b2=float(p2), Topt=float(-b1 / (2 * b2)) if b2 != 0 else float('nan'),
                report_Topt=bool(concave_sig), n=int(len(dat)))


spec_rows = []
print('%-10s %-10s %-7s %11s %8s %8s' % ('exposure', 'trends', 'n', 'b2(T^2)', 'p', 'T*'))
print('-' * 60)
for ex_lab, v in EXPOSURE.items():
    for tr_lab, rhs in TRENDS.items():
        r = run(v, rhs, full)
        r.update(exposure=ex_lab, trends=tr_lab, sample='full')
        spec_rows.append(r)
        print('%-10s %-10s %-7d %+11.5f %8.3f %8s' %
              (ex_lab, tr_lab, r['n'], r['b2'], r['p_b2'],
               '%.2f' % r['Topt'] if r['report_Topt'] else 'n.s.'))

print()
for ex_lab, v in EXPOSURE.items():
    r = run(v, TRENDS['linear'], lagd)
    r.update(exposure=ex_lab, trends='linear', sample='lag')
    spec_rows.append(r)
    print('%-10s %-10s %-7d %+11.5f %8.3f %8s  [ML sample]' %
          (ex_lab, 'linear', r['n'], r['b2'], r['p_b2'],
           '%.2f' % r['Topt'] if r['report_Topt'] else 'n.s.'))

json.dump(spec_rows, open('out/spec_table.json', 'w'), indent=1)

gap = (lagd.groupby(['iso_code', 'country'])[['T_base', 'T_base_adj', 'abslat']].first()
       .assign(delta=lambda x: x.T_base_adj - x.T_base)
       .sort_values('delta', ascending=False))
n_adj = int((gap.delta.abs() > 1e-9).sum())
print('\nCity-centred adjustment applies to %d of %d panel countries; %d retain area baselines.'
      % (n_adj, len(gap), len(gap) - n_adj))
print('Largest city-vs-area baseline gaps (deg C):')
print(gap[gap.delta.abs() > 2][['T_base', 'T_base_adj', 'delta']].round(2).to_string())

# does the adjustment IMPROVE the climatology on the independent latitude screen?
Z2 = np.column_stack([np.ones(len(gap)), gap.abslat, gap.abslat ** 2])
for col in ['T_base', 'T_base_adj']:
    bb = np.linalg.lstsq(Z2, gap[col], rcond=None)[0]
    print('latitude-screen residual SD, %-11s = %.2f C' % (col, (gap[col] - Z2 @ bb).std()))
gap.round(3).to_csv('out/exposure_gap.csv')

d2 = lagd.copy()
FET = TRENDS['linear']
d2['g_res'] = smf.ols('growth ~ ' + FET, data=d2).fit().resid
d2['T_dev'] = smf.ols('Ta ~ ' + FET, data=d2).fit().resid
d2['T_dev_l1'] = smf.ols('temp_anom_l1 ~ ' + FET, data=d2).fit().resid
print('\nsd(g_res)=%.3f  sd(T_dev)=%.3f' % (d2.g_res.std(), d2.T_dev.std()))

mB = smf.ols('growth ~ Ta + Ta2 + ' + FET, data=d2).fit(
    cov_type='cluster', cov_kwds={'groups': d2.iso_code})
b1, b2 = mB.params['Ta'], mB.params['Ta2']
anchor = dict(b1=float(b1), b2=float(b2), Topt=float(-b1 / (2 * b2)),
              p_b2=float(mB.pvalues['Ta2']), se_b1=float(mB.bse['Ta']),
              se_b2=float(mB.bse['Ta2']), n=int(len(d2)),
              n_country=int(d2.iso_code.nunique()))
print('ANCHOR (adjusted, linear trends, lag sample): b1=%+.4f b2=%+.5f T*=%.2f p=%.4f' %
      (b1, b2, anchor['Topt'], anchor['p_b2']))

pickle.dump(anchor, open('out/anchor.pkl', 'wb'))
d2.to_csv('out/panel_final.csv', index=False)
print('saved out/panel_final.csv (%d x %d)' % d2.shape)
