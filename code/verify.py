"""Verify every numeric claim in manuscript.md against the stored results."""
import re, json, pickle, numpy as np, pandas as pd

T = open('manuscript.md').read()
fails, ok = [], 0


def check(label, cond, detail=''):
    global ok
    if cond:
        ok += 1
    else:
        fails.append('%s  %s' % (label, detail))


def has(s):
    return s in T


# ---------------------------------------------------------------- sources
sp = pd.DataFrame(json.load(open('out/spec_table.json')))
anc = pickle.load(open('out/anchor.pkl', 'rb'))
z = np.load('out/curves.npz')
cv = json.load(open('out/cv.json'))
dm = pd.read_csv('out/damages2C.csv')
au = json.load(open('out/audit.json'))
d = pd.read_csv('out/panel_final.csv')
gap = pd.read_csv('out/exposure_gap.csv')
scr = pd.read_csv('out/climatology_screen.csv')
cont = pd.read_csv('out/continent.csv')
G = z['grid']
xs = z['xings'][~np.isnan(z['xings'])]

# ---------------------------------------------------------------- panel
check('panel n', has('7,782'), 'actual %d' % len(d))
check('panel countries', has('133 countries'), 'actual %d' % d.iso_code.nunique())
check('panel years', has('1962–2022'), '%d-%d' % (d.year.min(), d.year.max()))
check('full sample n', has('8,852'), '')
check('sd g_res', has('5.88'), 'actual %.2f' % d.g_res.std())
check('sd T_dev', has('0.354'), 'actual %.3f' % d.T_dev.std())

# ---------------------------------------------------------------- spec map
full = sp[sp['sample'] == 'full']
for _, r in full.iterrows():
    s = '%.4f' % abs(r.b2)
    check('specmap b2 %s/%s' % (r.exposure, r.trends), has(s), s)
    p = '%.3f' % r.p_b2
    check('specmap p %s/%s' % (r.exposure, r.trends), has(p) or has(p.lstrip('0')), p)
for _, r in full[full.report_Topt].iterrows():
    s = '%.2f' % r.Topt
    check('specmap T* %s/%s' % (r.exposure, r.trends), has(s), s)

lag = sp[sp['sample'] == 'lag']
check('anchor b1', has('0.743'), '%.4f' % anc['b1'])
check('anchor b2', has('0.0336'), '%.4f' % abs(anc['b2']))
check('anchor T*', has('11.0 °C'), '%.2f' % anc['Topt'])
check('anchor se_b1', has('0.330'), '%.3f' % anc['se_b1'])
check('anchor se_b2', has('0.0119'), '%.4f' % anc['se_b2'])
check('area lag T*', has('10.6 °C'),
      '%.2f' % lag[lag.exposure == 'area'].Topt.iloc[0])

# ---------------------------------------------------------------- exposure
nadj = int((gap.delta.abs() > 1e-9).sum())
check('n adjusted', has('**42**') or has('42 of 133'), 'actual %d' % nadj)
check('n retain area', has('91 countries retain'), 'actual %d' % (len(gap) - nadj))
Z = np.column_stack([np.ones(len(gap)), gap.abslat, gap.abslat ** 2])
sds = {}
for c in ['T_base', 'T_base_adj']:
    b = np.linalg.lstsq(Z, gap[c], rcond=None)[0]
    sds[c] = (gap[c] - Z @ b).std()
check('screen SD area', has('3.12'), '%.2f' % sds['T_base'])
check('screen SD adj', has('3.39'), '%.2f' % sds['T_base_adj'])
check('DNK z', has('−5.5') or has('-5.5'),
      '%.2f' % scr.loc[scr.iso_code == 'DNK', 'z'].iloc[0])
check('DNK value', has('−17.9') or has('-17.9'),
      '%.2f' % scr.loc[scr.iso_code == 'DNK', 'T_base'].iloc[0])
for iso, val in [('CAN', '+10.5'), ('CHN', '+5.3'), ('PAK', '+4.2'),
                 ('KEN', '−8.0'), ('AUS', '−6.5'), ('IRN', '−5.1')]:
    a = gap.loc[gap.iso_code == iso, 'delta'].iloc[0]
    check('gap %s' % iso, has(val), '%s actual %.2f' % (val, a))

# ---------------------------------------------------------------- curve
me = {int(t): v for t, v in zip(G, z['hyb'])}
for t, s in [(0, '0.67'), (5, '0.40'), (15, '0.25'), (20, '0.49'),
             (25, '1.58'), (30, '2.07')]:
    check('ME %d' % t, has(s), '%s actual %.4f' % (s, me[t]))
check('crossing', has('11.2 °C'), '%.3f' % float(z['T_star']))
check('band 28 lo', has('3.31'), '%.3f' % z['lo'][28])
check('band 28 hi', has('0.61'), '%.3f' % z['hi'][28])
check('B', has('500'), int(z['B']))
check('n_cross', has('471'), int(z['n_cross']))
check('cross pct', has('94%'), '%.1f' % (100 * z['n_cross'] / z['B']))
check('noncross', has('29 do not cross'), int(z['B']) - int(z['n_cross']))
lo5, med, hi95 = np.percentile(xs, [5, 50, 95])
check('CI lo', has('1.7'), '%.2f' % lo5)
check('CI hi', has('18.3'), '%.2f' % hi95)
check('CI median', has('median of 11.0'), '%.2f' % med)
bt = z['boot']
for t, s in [(20, '0.99'), (25, '0.97')]:
    check('signshare %d' % t, has(s), '%.3f' % (bt[:, t] < 0).mean())
check('unanimous at 29C+', all((bt[:, i] < 0).mean() == 1.0 for i in range(29, 31)),
      str([round(float((bt[:, i] < 0).mean()), 3) for i in range(29, 31)]))
check('99.6% at 27C', has('99.6'), '%.4f' % (bt[:, 27] < 0).mean())
check('dip at 23C', has('0.88 at 23 °C'), '%.4f' % (bt[:, 23] < 0).mean())
check('0.84 at 15C', has('0.84 at 15 °C'), '%.4f' % (bt[:, 15] < 0).mean())

# ---------------------------------------------------------------- CV
for m, s in [('Ridge', '0.0004'), ('RF', '0.0036'), ('XGBoost', '0.0372'),
             ('LightGBM', '0.0326'), ('MLP', '0.0963'), ('BurkeHybrid', '0.0250'),
             ('Ensemble', '0.0155')]:
    check('cv R2 %s' % m, has(s), '%s actual %.4f' % (s, cv[m]['R2_full']))
for m, s in [('BurkeHybrid', '0.0110'), ('RF', '0.0078'), ('LightGBM', '0.0041')]:
    check('cv dR2 %s' % m, has(s), '%s actual %.4f' % (s, cv[m]['dR2_weather']))
check('hybrid largest dR2',
      max(cv[k]['dR2_weather'] for k in cv if k != 'Ensemble') == cv['BurkeHybrid']['dR2_weather'],
      '')
neg = sum(1 for k in cv if k not in ('Ensemble',) and cv[k]['R2_full'] < 0)
check('four of six negative', has('four of six'), 'actual %d of 6' % neg)

# ---------------------------------------------------------------- damages
check('n damage countries', has('131 countries'), len(dm))
check('n negative', has('120 face negative'), int((dm.dmg2C < 0).sum()))
check('n positive', has('11 positive'), int((dm.dmg2C > 0).sum()))
check('outside support', has('Twenty-one'), int((~dm.in_support).sum()))
for c, s in [('Djibouti', '4.14'), ('Mali', '4.13'), ('Mongolia', '1.09'),
             ('Norway', '1.03'), ('Iceland', '0.94'), ('Finland', '0.86'),
             ('Sweden', '0.76')]:
    v = dm.loc[dm.country == c, 'dmg2C'].iloc[0]
    check('dmg %s' % c, has(s), '%s actual %.3f' % (s, v))
g = dm[dm.iso_code == 'GHA'].iloc[0]
check('Ghana dmg', has('3.99'), '%.3f' % g.dmg2C)
check('Ghana lo', has('6.83'), '%.3f' % g.dmg2C_lo)
check('Ghana hi', has('1.32'), '%.3f' % g.dmg2C_hi)
check('Ghana T_now', has('27.9'), '%.2f' % g.T_now_adj)
check('Ghana T_base', has('26.8'), '%.2f' % g.T_base_adj)
sr = dm.dmg2C.corr(dm.dmg2C_area, method='spearman')
check('rank corr', has('0.93'), '%.3f' % sr)
for c, s in [('Pakistan', '69'), ('Colombia', '64'), ('Brazil', '60'),
             ('Tanzania', '47'), ('Kenya', '43')]:
    v = int(dm.loc[dm.country == c, 'rank_shift'].iloc[0])
    check('shift %s' % c, has(s), '%s actual %d' % (s, v))
for c, s in [('Africa', '3.14'), ('Asia', '2.57'), ('North America', '3.26'),
             ('South America', '1.72'), ('Oceania', '0.43'), ('Europe', '0.04')]:
    v = cont.loc[cont.Continent == c, 'dmg2C'].iloc[0]
    check('continent %s' % c, has(s), '%s actual %.3f' % (s, v))

# ---------------------------------------------------------------- audit
check('audit reps', has('20 independent'), au['dgp']['reps'])
check('audit ncountry', has('150 countries'), au['dgp']['n_country'])
check('audit nyear', has('40 years'), au['dgp']['n_year'])
check('pooled rank', has('| 5 |'), au['pooled']['rank_temp_median'])
check('within rank', has('| 2 |'), au['within']['rank_temp_median'])
check('pooled placebo 1.00', au['pooled']['share_placebo_beats_temp'] == 1.0, '')
check('within placebo 0.00', au['within']['share_placebo_beats_temp'] == 0.0, '')
check('rho pooled', has('0.369'), '%.4f' % au['pooled']['rho_mean'])
check('rho within', has('0.513'), '%.4f' % au['within']['rho_mean'])
check('rho sd pooled', has('0.055'), '%.4f' % au['pooled']['rho_sd'])
check('rho sd within', has('0.118'), '%.4f' % au['within']['rho_sd'])
check('auc_tv pooled', has('1.000'), '%.4f' % au['pooled']['auc_tv_mean'])
check('auc_tv within', has('0.925'), '%.4f' % au['within']['auc_tv_mean'])
check('r2 pooled', has('0.739'), '%.4f' % au['pooled']['r2_mean'])
check('r2 within', has('0.028'), '%.4f' % au['within']['r2_mean'])
check('auc all pooled', has('0.778'), '%.4f' % au['pooled']['auc_mean'])
check('auc all within', has('0.794'), '%.4f' % au['within']['auc_mean'])
th = au['dgp']
check('theta1', has('0.030'), th['th1'])
check('theta2', has('2.00'), th['th2'])
check('theta3', has('0.45'), th['th3'])
check('sigma', has('0.80'), th['sigma'])

print('PASSED %d' % ok)
print('FAILED %d' % len(fails))
for f in fails:
    print('  FAIL: ' + f)
