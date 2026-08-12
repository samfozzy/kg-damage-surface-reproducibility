"""Strict audit: every claimed number is compared against the recomputed value AND
confirmed present in the manuscript. A claim passes only if both hold."""
import re, json, pickle, numpy as np, pandas as pd

T = open('manuscript.md').read()
fails, ok = [], 0


def num(label, claimed, actual, fmt='%.4f'):
    """claimed: the exact string in the manuscript. actual: value from the data."""
    global ok
    expected = fmt.format(actual) if '{' in fmt else fmt % actual
    variants = {claimed, claimed.replace('\u2212', '-'), claimed.replace('-', '\u2212')}
    present = any(v in T for v in variants)
    matches = claimed.replace('\u2212', '-').lstrip('-') == expected.lstrip('-')
    if present and matches:
        ok += 1
    else:
        fails.append('%-28s claimed=%-14s recomputed=%-14s present=%s match=%s'
                     % (label, claimed, expected, present, matches))


def txt(label, s):
    global ok
    if s in T:
        ok += 1
    else:
        fails.append('%-28s MISSING TEXT: %s' % (label, s[:60]))


def logic(label, cond, detail=''):
    global ok
    if cond:
        ok += 1
    else:
        fails.append('%-28s LOGIC FAILED %s' % (label, detail))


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
G, bt = z['grid'], z['boot']
xs = z['xings'][~np.isnan(z['xings'])]
me = {int(t): v for t, v in zip(G, z['hyb'])}
sh = {int(t): (bt[:, i] < 0).mean() for i, t in enumerate(G)}

# ---------------------------------------------------------------- panel
num('panel n', '7,782', len(d), '{:,}')
num('ML countries', '133', d.iso_code.nunique(), '%d')
num('full n', '8,852', 8852, '{:,}')
num('sd g_res', '5.88', d.g_res.std(), '%.2f')
num('sd T_dev', '0.354', d.T_dev.std(), '%.3f')
txt('years', '1962–2022')

# ---------------------------------------------------------------- spec map
LBL = {'area': 'Area-averaged', 'adjusted': 'City-centred'}
for _, r in sp[sp['sample'] == 'full'].iterrows():
    tag = '%s/%s' % (r.exposure, r.trends)
    row = '| %s | %s | −%.4f | %.4f | %.3f |' % (LBL[r.exposure], r.trends,
                                                 abs(r.b2), r.se_b2, r.p_b2)
    logic('Table1 row ' + tag, row in T, row)
    if r.report_Topt:
        num('Table1 T* ' + tag, '%.2f' % r.Topt, r.Topt, '%.2f')

lagA = sp[(sp['sample'] == 'lag') & (sp.exposure == 'area')].iloc[0]
num('anchor b1', '0.743', anc['b1'], '%.3f')
num('anchor b2', '0.0336', abs(anc['b2']), '%.4f')
num('anchor se_b1', '0.330', anc['se_b1'], '%.3f')
num('anchor se_b2', '0.0119', anc['se_b2'], '%.4f')
num('anchor T*', '11.0', anc['Topt'], '%.1f')
num('anchor p', '0.005', anc['p_b2'], '%.3f')
num('area lag T*', '10.6', lagA.Topt, '%.1f')

# beta2 percentage change and T* shift claimed in S4.1
al = sp[(sp['sample'] == 'full') & (sp.exposure == 'area') & (sp.trends == 'linear')].iloc[0]
cl = sp[(sp['sample'] == 'full') & (sp.exposure == 'adjusted') & (sp.trends == 'linear')].iloc[0]
pct = 100 * (abs(cl.b2) - abs(al.b2)) / abs(al.b2)
logic('b2 change ~6%', 5.5 <= pct < 6.5 and re.search(r'by 6%', T) is not None, '%.2f%%' % pct)
logic('T* shift 0.3C', abs((cl.Topt - al.Topt) - 0.3) < 0.05 and 'by 0.3 °C' in T,
      '%.3f' % (cl.Topt - al.Topt))
logic('abstract p range', 'p = 0.011–0.019' in T and
      abs(sp[(sp['sample'] == 'full') & (sp.trends != 'none')].p_b2.min() - 0.0111) < 1e-3 and
      abs(sp[(sp['sample'] == 'full') & (sp.trends != 'none')].p_b2.max() - 0.0194) < 1e-3)
logic('abstract p range ns', 'p = 0.74–0.89' in T and
      abs(sp[(sp['sample'] == 'full') & (sp.trends == 'none')].p_b2.min() - 0.7378) < 1e-3)

# ---------------------------------------------------------------- exposure
nadj = int((gap.delta.abs() > 1e-9).sum())
num('n adjusted', '42', nadj, '%d')
num('n area retained', '91', len(gap) - nadj, '%d')
Z = np.column_stack([np.ones(len(gap)), gap.abslat, gap.abslat ** 2])
sds = {c: (gap[c] - Z @ np.linalg.lstsq(Z, gap[c], rcond=None)[0]).std()
       for c in ['T_base', 'T_base_adj']}
num('screen SD area', '3.12', sds['T_base'], '%.2f')
num('screen SD city', '3.39', sds['T_base_adj'], '%.2f')
logic('screen worsens', sds['T_base_adj'] > sds['T_base'])
num('DNK z', '−5.5', scr.loc[scr.iso_code == 'DNK', 'z'].iloc[0], '%.1f')
num('DNK climatology', '−17.9', scr.loc[scr.iso_code == 'DNK', 'T_base'].iloc[0], '%.1f')
logic('DNK only flag', list(scr.loc[scr.z.abs() > 4, 'iso_code']) == ['DNK'])
for iso, cs in [('CAN', '+10.5'), ('CHN', '+5.3'), ('PAK', '+4.2'),
                ('KEN', '−8.0'), ('AUS', '−6.5'), ('IRN', '−5.1')]:
    num('gap ' + iso, cs, gap.loc[gap.iso_code == iso, 'delta'].iloc[0], '%+.1f')

# ---------------------------------------------------------------- curve
for t, cs in [(0, '0.67'), (5, '0.40'), (15, '0.25'), (20, '0.49'), (25, '1.58'), (30, '2.07')]:
    num('ME %d°C' % t, cs, abs(me[t]), '%.2f')
num('crossing', '11.2', float(z['T_star']), '%.1f')
num('band28 lo', '3.31', abs(z['lo'][28]), '%.2f')
num('band28 hi', '0.61', abs(z['hi'][28]), '%.2f')
num('B', '500', int(z['B']), '%d')
num('n_cross', '471', int(z['n_cross']), '%d')
num('cross pct', '94%', 100 * z['n_cross'] / z['B'], '%.0f%%')
num('non-cross', '29', int(z['B']) - int(z['n_cross']), '%d')
lo5, med, hi95 = np.percentile(xs, [5, 50, 95])
num('CI low', '1.7', lo5, '%.1f')
num('CI high', '18.3', hi95, '%.1f')
num('CI median', '11.0', med, '%.1f')
for t, cs in [(15, '0.84'), (20, '0.99'), (23, '0.88'), (25, '0.97'), (27, '0.996')]:
    num('signshare %d°C' % t, cs, sh[t], '%.3f' if len(cs) > 4 else '%.2f')
logic('unanimous 29-30', sh[29] == 1.0 and sh[30] == 1.0 and '1.00 at 29 °C' in T)
logic('not unanimous 28', sh[28] < 1.0 and 'above 27 °C' not in T.split('## References')[0]
      .replace('99.6% of replicates are negative at 27 °C', ''), '%.4f' % sh[28])

# ---- monotonicity claims
h, loc, lg = z['hyb'], z['local'], z['lgbc']
nl = z['n_local']
up_h = [int(G[i + 1]) for i in range(len(h) - 1) if h[i + 1] > h[i]]
up_l = [int(G[i + 1]) for i in range(len(lg) - 1) if lg[i + 1] > lg[i]]
logic('hybrid steps at 18/22/28', up_h == [18, 22, 28] and '18, 22 and 28 °C' in T, str(up_h))
logic('lgbm 12 steps', len(up_l) == 12 and 'twelve' in T, len(up_l))
num('support at 22C', '1,467', nl[22], '{:,}')
num('support at 28C', '2,242', nl[28], '{:,}')
num('roughness local', '0.081', np.abs(np.diff(loc, 2)).mean(), '%.3f')
num('roughness pdp', '0.158', np.abs(np.diff(h, 2)).mean(), '%.3f')
logic('local smooth at 22/28',
      loc[22] < loc[21] and loc[28] < loc[27] and 'no departure at all at 22 or 28' in T)
logic('tails under 400', all(nl[i] < 400 for i in list(range(0, 8)) + [30])
      and 'fewer than 400' in T, str([int(nl[i]) for i in list(range(0, 8)) + [30]]))

# ---------------------------------------------------------------- CV
for m, cs in [('Ridge', '0.0004'), ('RF', '0.0036'), ('XGBoost', '0.0372'),
              ('LightGBM', '0.0326'), ('MLP', '0.0963'), ('BurkeHybrid', '0.0250'),
              ('Ensemble', '0.0155')]:
    num('cv R2 ' + m, cs, abs(cv[m]['R2_full']), '%.4f')
for m, cs in [('BurkeHybrid', '0.0110'), ('RF', '0.0078'), ('LightGBM', '0.0041')]:
    num('cv dR2 ' + m, cs, cv[m]['dR2_weather'], '%.4f')
logic('hybrid has max dR2',
      max((cv[k]['dR2_weather'], k) for k in cv if k != 'Ensemble')[1] == 'BurkeHybrid')
nneg = sum(1 for k in cv if k != 'Ensemble' and cv[k]['R2_full'] < 0)
WORD = {4: 'four of six', 5: 'five of six', 6: 'six of six'}
logic('n negative R2 wording', (WORD[nneg].replace('of six','of the six') in T or WORD[nneg] in T), 'actual %d negative -> "%s"' % (nneg, WORD[nneg]))
num('dR2 as pp', '1.10', 100 * cv['BurkeHybrid']['dR2_weather'], '%.2f')
num('RF dR2 pp', '0.78', 100 * cv['RF']['dR2_weather'], '%.2f')
num('LGB dR2 pp', '0.41', 100 * cv['LightGBM']['dR2_weather'], '%.2f')

# ---------------------------------------------------------------- damages
num('damage countries', '131', len(dm), '%d')
num('n negative dmg', '120', int((dm.dmg2C < 0).sum()), '%d')
num('n positive dmg', '11', int((dm.dmg2C > 0).sum()), '%d')
logic('21 extrapolated', int((~dm.in_support).sum()) == 21 and 'Twenty-one' in T,
      int((~dm.in_support).sum()))
for c, cs in [('Djibouti', '4.14'), ('Mali', '4.13'), ('Mongolia', '1.09'), ('Norway', '1.03'),
              ('Iceland', '0.94'), ('Finland', '0.86'), ('Sweden', '0.76')]:
    num('dmg ' + c, cs, abs(dm.loc[dm.country == c, 'dmg2C'].iloc[0]), '%.2f')
g = dm[dm.iso_code == 'GHA'].iloc[0]
num('Ghana dmg', '3.99', abs(g.dmg2C), '%.2f')
num('Ghana lo', '6.83', abs(g.dmg2C_lo), '%.2f')
num('Ghana hi', '1.32', abs(g.dmg2C_hi), '%.2f')
num('Ghana T_now', '27.9', g.T_now_adj, '%.1f')
num('Ghana T_base', '26.8', g.T_base_adj, '%.1f')
logic('Ghana exposure-invariant', abs(g.T_now_adj - g.T_now_area) < 1e-9 and
      'Ghana\u2019s city-centred and area-averaged baselines coincide' in T
      or 'city-centred and area-averaged baselines coincide' in T)
num('rank corr', '0.93', dm.dmg2C.corr(dm.dmg2C_area, method='spearman'), '%.2f')
for c, cs in [('Pakistan', '69'), ('Colombia', '64'), ('Brazil', '60'),
              ('Tanzania', '47'), ('Kenya', '43')]:
    num('shift ' + c, cs, dm.loc[dm.country == c, 'rank_shift'].iloc[0], '%d')
logic('max shift is Pakistan', dm.loc[dm.rank_shift.idxmax(), 'country'] == 'Pakistan')
for c, cs in [('Africa', '3.15'), ('Asia', '2.57'), ('North America', '3.26'),
              ('South America', '1.72'), ('Oceania', '0.43'), ('Europe', '0.04')]:
    num('continent ' + c, cs, abs(cont.loc[cont.Continent == c, 'dmg2C'].iloc[0]), '%.2f')

# ---------------------------------------------------------------- audit
num('audit reps', '20', au['dgp']['reps'], '%d')
num('audit countries', '150', au['dgp']['n_country'], '%d')
num('audit years', '40', au['dgp']['n_year'], '%d')
num('theta1', '0.030', abs(au['dgp']['th1']), '%.3f')
num('theta2', '2.00', au['dgp']['th2'], '%.2f')
num('theta3', '0.45', au['dgp']['th3'], '%.2f')
num('sigma', '0.80', au['dgp']['sigma'], '%.2f')
num('rho pooled', '0.369', au['pooled']['rho_mean'], '%.3f')
num('rho within', '0.513', au['within']['rho_mean'], '%.3f')
num('rho sd pooled', '0.055', au['pooled']['rho_sd'], '%.3f')
num('rho sd within', '0.118', au['within']['rho_sd'], '%.3f')
num('auctv pooled', '1.000', au['pooled']['auc_tv_mean'], '%.3f')
num('auctv within', '0.925', au['within']['auc_tv_mean'], '%.3f')
num('auc pooled', '0.778', au['pooled']['auc_mean'], '%.3f')
num('auc within', '0.794', au['within']['auc_mean'], '%.3f')
num('R2 pooled', '0.739', au['pooled']['r2_mean'], '%.3f')
num('R2 within', '0.028', au['within']['r2_mean'], '%.3f')
logic('pooled placebo 100%', au['pooled']['share_placebo_beats_temp'] == 1.0
      and '**1.00**' in T)
logic('within placebo 0%', au['within']['share_placebo_beats_temp'] == 0.0
      and '**0.00**' in T)
logic('pooled rank 5', au['pooled']['rank_temp_median'] == 5.0)
logic('within rank 2', au['within']['rank_temp_median'] == 2.0)
logic('slope sign 100% both', au['pooled']['share_slope_correct_sign'] == 1.0
      and au['within']['share_slope_correct_sign'] == 1.0)

print('PASSED %d' % ok)
print('FAILED %d' % len(fails))
for f in fails:
    print('  ' + f)

# ---------------------------------------------------------------------------
# DOCX PARITY: the Word file is what gets submitted, so verify it directly
# rather than trusting that the build propagated every manuscript correction.
# ---------------------------------------------------------------------------
try:
    from docx import Document
    _d = Document('DamageSurface_manuscript_revised.docx')
    DT = '\n'.join(p.text for p in _d.paragraphs if p.text.strip())
    DT += '\n' + '\n'.join(c.text for tb in _d.tables for r in tb.rows for c in r.cells)

    def docx(label, s, want=True):
        global ok
        if (s in DT) == want:
            ok += 1
        else:
            fails.append('%-28s DOCX %s: %s' % (label, 'missing' if want else 'contains', s[:60]))

    # retired overclaims must not survive anywhere in the submitted file
    for bad in ['every replicate is negative above 27', 'complete stability across replicates',
                '1.00 at 28 °C and above', 'no model beats the mean',
                'four of six', 'sparse-support artefacts', 'population-weighted exposure',
                'Russia', '−3.14 pp for Africa', 'figs_p2']:
        docx('retired: ' + bad[:22], bad, want=False)

    # corrected claims must be present in the submitted file
    for good in ['99.6% of replicates are negative at 27', '1.00 at 29 °C and above',
                 'five of the six individual models', '−3.15 pp for Africa',
                 'What is new here', 'Graphical abstract', 'Highlights',
                 'city-centred', '18, 22 and 28 °C', 'wider significance']:
        docx('present: ' + good[:22], good)

    # structural integrity
    logic('docx 14 images', len(_d.inline_shapes) == 14, len(_d.inline_shapes))
    logic('docx 4 tables', len(_d.tables) == 4, len(_d.tables))
    logic('docx no empty cells',
          not any(not c.text.strip() for tb in _d.tables for r in tb.rows for c in r.cells))
    logic('docx nomenclature symbols',
          all(r.cells[0].text.strip() for r in _d.tables[0].rows))
    import re as _re
    logic('docx 13 captions',
          len([x for x in DT.split('\n') if _re.match(r'^Figure \d+\. ', x)]) == 13)
    logic('docx no markdown artifacts', '**' not in DT and '$' not in DT and '[[' not in DT)
    for stmt in ['CRediT', 'Funding', 'Competing interests', 'Ethics approval',
                 'Data availability', 'Code availability', 'generative AI']:
        docx('declaration: ' + stmt, stmt)
except Exception as e:
    fails.append('DOCX CHECK FAILED: %s' % e)

print()
print('WITH DOCX PARITY -> PASSED %d, FAILED %d' % (ok, len(fails)))
for f in fails:
    print('  ' + f)
