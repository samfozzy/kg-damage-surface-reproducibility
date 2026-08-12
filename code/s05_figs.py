"""
Stage 5 - All manuscript figures, numbered in order of first citation.

F01 panel overview            (S3.1)     F08 grouped-CV honesty        (S4.3)
F02 framework                 (S3.4)     F09 +2C damages by country    (S4.4)
F03 exposure gap + screen     (S4.1)     F10 exposure sensitivity      (S4.4)
F04 specification map         (S4.1)     F11 Ghana panel               (S4.4)
F05 binned tercile evidence   (S4.1)     F12 continental incidence     (S4.4)
F06 damage surface + support  (S4.2)     F13 ground-truth audit        (S4.5)
F07 bootstrap T* + stability  (S4.2)
"""
import numpy as np, pandas as pd, json, pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
    'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})
C_HOT, C_COLD, C_MID, C_GH = '#c0392b', '#2471a3', '#7f8c8d', '#e67e22'
FD = 'figs/'


def save(fig, name):
    fig.savefig(FD + name + '.png')
    plt.close(fig)
    print('  ' + name)


d = pd.read_csv('out/panel_final.csv')
spec = pd.DataFrame(json.load(open('out/spec_table.json')))
gap = pd.read_csv('out/exposure_gap.csv')
scr = pd.read_csv('out/climatology_screen.csv')
z = np.load('out/curves.npz')
cv = json.load(open('out/cv.json'))
dm = pd.read_csv('out/damages2C.csv')
aud = json.load(open('out/audit.json'))
areps = pd.read_csv('out/audit_reps.csv')
aimp = json.load(open('out/audit_imp_rep0.json'))
anchor = pickle.load(open('out/anchor.pkl', 'rb'))
G = z['grid']

# ------------------------------------------------------------------ F01 panel
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
yr = d.groupby('year')
ax[0].plot(yr.growth.mean().index, yr.growth.mean().values, color=C_MID, lw=1.2)
ax[0].axhline(0, color='k', lw=.6)
ax[0].set_title('(a) Cross-country mean GDP per-capita growth')
ax[0].set_xlabel('Year'); ax[0].set_ylabel('Growth (pp)')
ax[1].plot(yr.temp_anom.mean().index, yr.temp_anom.mean().values, color=C_HOT, lw=1.2)
ax[1].axhline(0, color='k', lw=.6)
ax[1].set_title('(b) Mean temperature anomaly vs 1951-80')
ax[1].set_xlabel('Year'); ax[1].set_ylabel('$\\Delta T$ (°C)')
b = d.groupby(['iso_code']).T_base_adj.first()
ax[2].hist(b, bins=26, color=C_COLD, alpha=.8, edgecolor='w')
ax[2].axvline(b.median(), color='k', ls='--', lw=1)
ax[2].set_title('(c) Baseline climate across %d countries' % len(b))
ax[2].set_xlabel('Baseline climate (°C)'); ax[2].set_ylabel('Countries')
save(fig, 'F01_panel')

# ------------------------------------------------------------------ F02 framework
fig, ax = plt.subplots(figsize=(10.5, 3.4))
ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(0, 34)
boxes = [
    (2, 20, 20, 11, 'DATA\nFAOSTAT $\\Delta T$ (1961-2022)\nBerkeley 1951-80 climatology\nOWID / Maddison GDP pc', '#eaf2f8'),
    (2, 3, 20, 12, 'QUALITY SCREEN\nclimatology vs |lat|, |z| > 4\ncity- vs area-centred\nexposure contrasted', '#fdf2e9'),
    (27, 12, 19, 11, 'IDENTIFICATION\ncountry FE + year FE\n+ country trends\nFWL residualization', '#eaf2f8'),
    (51, 20, 21, 11, 'ECONOMETRIC ANCHOR\n$g=\\beta_1T+\\beta_2T^2+\\mu_i+\\pi_t+\\gamma_it$\nfull specification map', '#e8f8f5'),
    (51, 3, 21, 12, 'THEORY-GUIDED HYBRID\nquadratic backbone\n+ boosted residual branch\nmarginal-effect curve', '#e8f8f5'),
    (77, 12, 21, 14, 'HONESTY LAYER\ncountry-block bootstrap (B=500)\ngrouped out-of-sample $\\Delta R^2$\nground-truth SHAP audit\nsupport diagnostics', '#fdedec'),
]
for x, y0, w, h, t, c in boxes:
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle='round,pad=0.4',
                                fc=c, ec='#566573', lw=.8))
    ax.text(x + w / 2, y0 + h / 2, t, ha='center', va='center', fontsize=7.4)
for a, b_ in [((22, 25), (27, 20)), ((22, 9), (27, 15)), ((46, 19), (51, 25)),
              ((46, 16), (51, 9)), ((72, 25), (77, 21)), ((72, 9), (77, 17))]:
    ax.add_patch(FancyArrowPatch(a, b_, arrowstyle='-|>', mutation_scale=11,
                                 color='#566573', lw=.9))
save(fig, 'F02_framework')

# ------------------------------------------------------- F03 exposure gap + screen
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax[0].scatter(gap.T_base, gap.T_base_adj, s=16, color=C_MID, alpha=.7)
lim = [-8, 34]
ax[0].plot(lim, lim, 'k--', lw=.8)
big = gap[gap.delta.abs() > 2.5].sort_values('T_base_adj').reset_index(drop=True)
# simple vertical repulsion so labels never overplot
ly = big.T_base_adj.astype(float).values.copy()
lx = big.T_base.astype(float).values + 1.4
MINGAP = 2.5
for _ in range(400):
    order = np.argsort(ly)
    moved = False
    for a, b_ in zip(order[:-1], order[1:]):
        if abs(lx[a] - lx[b_]) < 7 and ly[b_] - ly[a] < MINGAP:
            sh = (MINGAP - (ly[b_] - ly[a])) / 2
            ly[a] -= sh; ly[b_] += sh; moved = True
    if not moved:
        break
for k, r in enumerate(big.itertuples()):
    col = C_HOT if r.delta > 0 else C_COLD
    ax[0].annotate(r.iso_code, (r.T_base, r.T_base_adj), xytext=(lx[k], ly[k]),
                   textcoords='data', fontsize=6.5, color=col, va='center', ha='left',
                   arrowprops=dict(arrowstyle='-', color=col, lw=.5, alpha=.6))
ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel('Area-averaged baseline (°C)')
ax[0].set_ylabel('Major-city-centred baseline (°C)')
ax[0].set_title('(a) Exposure measure: %d of %d countries adjusted'
                % ((gap.delta.abs() > 1e-9).sum(), len(gap)))
sc = scr.sort_values('z')
col = [C_HOT if abs(v) > 4 else C_MID for v in sc.z]
ax[1].barh(range(len(sc)), sc.z, color=col, height=.9)
ax[1].axvline(4, color='k', ls=':', lw=.8); ax[1].axvline(-4, color='k', ls=':', lw=.8)
dnk = sc.reset_index(drop=True)
i_dnk = int(dnk.index[dnk.iso_code == 'DNK'][0])
ax[1].text(dnk.z.iloc[i_dnk] + 0.35, i_dnk + 4, 'Denmark (excluded)', fontsize=7,
           va='bottom', ha='left', color=C_HOT)
nxt = sc[(sc.z.abs() > 2) & (sc.iso_code != 'DNK')].reindex(
    sc[(sc.z.abs() > 2) & (sc.iso_code != 'DNK')].z.abs().sort_values(ascending=False).index)
ax[1].text(-8.2, len(sc) * 0.80,
           'next largest residuals:\n' + '\n'.join(
               '%s  %+.1f' % (r.country, r.z) for r in nxt.head(4).itertuples()),
           fontsize=6.6, va='top', ha='left', color='#2c3e50')
ax[1].set_yticks([]); ax[1].set_xlim(-8.5, 5.5)
ax[1].set_xlabel('Standardised residual, climatology on quadratic in |latitude|')
ax[1].set_title('(b) Plausibility screen: Denmark flagged and excluded')
save(fig, 'F03_exposure')

# ------------------------------------------------------------- F04 specification map
fig, ax = plt.subplots(figsize=(7.6, 4.2))
sf = spec[spec['sample'] == 'full'].copy()
order = ['none', 'linear', 'quadratic']
sf['o'] = sf.trends.map({k: i for i, k in enumerate(order)})
sf = sf.sort_values('o')
w = 0.36
for k, (ex, col) in enumerate([('area', C_COLD), ('adjusted', C_HOT)]):
    s = sf[sf.exposure == ex]
    xp = s.o + (k - .5) * w
    ax.bar(xp, s.b2, w, yerr=1.645 * s.se_b2, color=col, capsize=3,
           label='%s exposure' % ex, edgecolor='w')
    for x_, r in zip(xp, s.itertuples()):
        txt = 'p = %.3f' % r.p_b2 + ('\n$T^*$ = %.1f °C' % r.Topt if r.report_Topt else '\nnot significant')
        inside = r.b2 < -0.02
        ax.text(x_, r.b2 / 2 if inside else 0.002, txt, ha='center',
                va='center' if inside else 'bottom', fontsize=7,
                color='w' if inside else '#2c3e50')
ax.axhline(0, color='k', lw=.8)
ax.set_xticks(range(3))
ax.set_xticklabels(['no country trends', 'country linear trends', 'country quadratic trends'])
ax.set_ylabel('$\\beta_2$, coefficient on $T^2$')
ax.set_title('Specification map: trend controls, not exposure weighting, decide identification')
ax.legend(frameon=False, loc='lower left')
ax.set_ylim(-0.070, 0.016)
save(fig, 'F04_specmap')

# ---------------------------------------------------------- F05 binned tercile
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), sharey=True)
q = d.T_base_adj.quantile([1 / 3, 2 / 3]).values
lab = ['Cold tercile', 'Middle tercile', 'Hot tercile']
for i, (m, ttl, c) in enumerate([(d.T_base_adj <= q[0], lab[0], C_COLD),
                                 ((d.T_base_adj > q[0]) & (d.T_base_adj <= q[1]), lab[1], C_MID),
                                 (d.T_base_adj > q[1], lab[2], C_HOT)]):
    s = d[m]
    bins = pd.qcut(s.T_dev, 12, duplicates='drop')
    gb = s.groupby(bins, observed=True).agg(x=('T_dev', 'mean'), y=('g_res', 'mean'),
                                            n=('g_res', 'size'))
    ax[i].scatter(gb.x, gb.y, s=18, color=c)
    b = np.polyfit(s.T_dev, s.g_res, 1)
    xs = np.linspace(s.T_dev.min(), s.T_dev.max(), 20)
    ax[i].plot(xs, np.polyval(b, xs), color=c, lw=1.4)
    ax[i].axhline(0, color='k', lw=.6)
    ax[i].set_title('%s\nslope %+.2f pp per °C' % (ttl, b[0]))
    ax[i].set_xlabel('Within-country temperature deviation (°C)')
ax[0].set_ylabel('Residual growth (pp)')
save(fig, 'F05_binned')

# ------------------------------------------------------- F06 damage surface
fig, ax = plt.subplots(2, 1, figsize=(7.6, 5.6), sharex=True,
                       gridspec_kw={'height_ratios': [3, 1]})
ax[0].fill_between(G, z['lo'], z['hi'], color=C_COLD, alpha=.16,
                   label='Hybrid 90%% country-block bootstrap band (B=%d)' % int(z['B']))
ax[0].plot(G, z['hyb'], color=C_COLD, lw=2.0, label='Burke-guided hybrid')
ax[0].plot(G, z['local'], color='#16a085', lw=1.3, ls=':',
           label='Hybrid, locally supported evaluation')
ax[0].plot(G, z['lgbc'], color='#27ae60', lw=1.1, ls='--', label='LightGBM (unguided)')
ax[0].plot(G, z['burke'], color=C_HOT, lw=1.3, ls='-.', label='Quadratic FE (econometric)')
ax[0].axhline(0, color='k', lw=.8)
ax[0].set_ylim(-3.6, 1.5)
ax[0].axvline(float(z['T_star']), color='k', ls=':', lw=.8)
ax[0].annotate('zero crossing\n%.1f °C' % float(z['T_star']),
               (float(z['T_star']) + .4, 1.35), fontsize=7.2, va='top', ha='left')
for iso, nm in [('GHA', 'Ghana'), ('USA', 'USA'), ('DEU', 'Germany')]:
    tb = d.loc[d.iso_code == iso, 'T_base_adj'].iloc[0]
    ax[0].axvline(tb, color=C_GH if iso == 'GHA' else '#bdc3c7', lw=.9,
                  ls='-' if iso == 'GHA' else ':')
    ax[0].text(tb - .25, -3.5, nm, fontsize=7, rotation=90, ha='right', va='bottom',
               color=C_GH if iso == 'GHA' else '#7f8c8d')
ax[0].set_ylabel('Marginal effect of +1 °C on growth (pp)')
ax[0].legend(frameon=False, loc='upper right', fontsize=7.2)
ax[0].set_title('The temperature-growth damage surface', pad=8)
ax[1].bar(G, z['n_local'], color=C_MID, width=.85, alpha=.75)
ax[1].set_ylabel('Obs. within\n2 °C')
ax[1].set_xlabel('Baseline climate (°C)')
ax[1].axhline(100, color=C_HOT, ls=':', lw=.9)
ax[1].text(29.5, 400, 'minimum support', fontsize=6.8, color=C_HOT, ha='right')
save(fig, 'F06_surface')

# -------------------------------------------------- F07 bootstrap T* + stability
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4))
xs = z['xings'][~np.isnan(z['xings'])]
ax[0].hist(xs, bins=np.arange(0, 31, 1.5), color=C_COLD, alpha=.85, edgecolor='w')
for v, c, l in [(np.percentile(xs, 5), 'k', '5th'), (np.percentile(xs, 95), 'k', '95th'),
                (float(z['T_star']), C_HOT, 'point est.')]:
    ax[0].axvline(v, color=c, ls='--' if c == 'k' else '-', lw=1.1)
ax[0].set_xlabel('Growth-optimal climate $T^*$ (°C)')
ax[0].set_ylabel('Bootstrap replicates')
ax[0].set_title('(a) $T^*$: point %.1f °C, 90%% interval [%.1f, %.1f] °C\n%d of %d replicates cross zero'
                % (float(z['T_star']), np.percentile(xs, 5), np.percentile(xs, 95),
                   int(z['n_cross']), int(z['B'])))
bt = z['boot']
share = np.array([(bt[:, i] < 0).mean() for i in range(len(G))])
ax[1].bar(G, share, color=[C_HOT if s > .9 else (C_COLD if s < .1 else C_MID) for s in share],
          width=.85)
ax[1].axhline(.9, color='k', ls=':', lw=.8)
ax[1].axhline(.1, color='k', ls=':', lw=.8)
ax[1].set_ylim(0, 1)
ax[1].set_xlabel('Baseline climate (°C)')
ax[1].set_ylabel('Share of replicates with ME < 0')
ax[1].set_title('(b) Sign stability: what the bootstrap does identify')
save(fig, 'F07_optimum')

# ------------------------------------------------------------------ F08 CV honesty
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
names = ['Ridge', 'RF', 'XGBoost', 'LightGBM', 'MLP', 'BurkeHybrid', 'Ensemble']
disp = ['Ridge', 'Random\nforest', 'XGBoost', 'LightGBM', 'MLP', 'Burke-guided\nhybrid', 'Ensemble']
r2 = [cv[n]['R2_full'] for n in names]
ax[0].bar(range(len(names)), r2, color=[C_COLD if v > 0 else C_HOT for v in r2])
ax[0].axhline(0, color='k', lw=.8)
ax[0].set_xticks(range(len(names)))
ax[0].set_xticklabels(disp, fontsize=6.4)
ax[0].set_ylabel('Grouped-CV $R^2$ (residual growth)')
nneg = sum(1 for v in r2 if v < 0)
ax[0].set_title('(a) Out-of-sample fit: %d of %d models fall below the mean'
                % (nneg, len(r2)))
ax[0].annotate('ridge: $R^2$ = %+.4f' % cv['Ridge']['R2_full'], (0, cv['Ridge']['R2_full']),
               xytext=(0.35, 0.012), textcoords='data', fontsize=6.8, color=C_COLD,
               arrowprops=dict(arrowstyle='-', color=C_COLD, lw=.6))
ax[0].set_ylim(-0.108, 0.022)

dr = [cv[n]['dR2_weather'] * 100 for n in names[:-1]]
CLIP = 1.6
plot = [max(min(v, CLIP), -CLIP) for v in dr]
ax[1].bar(range(len(dr)), plot, color=[C_COLD if v > 0 else C_HOT for v in dr])
ax[1].axhline(0, color='k', lw=.8)
ax[1].set_xticks(range(len(dr)))
ax[1].set_xticklabels(disp[:-1], fontsize=6.4)
ax[1].set_ylim(-CLIP * 1.25, CLIP * 1.1)
ax[1].set_ylabel('$\\Delta R^2$ from weather features (pp)')
for k, v in enumerate(dr):
    if abs(v) > CLIP:
        ax[1].annotate('%.1f\n(off scale)' % v, (k, -CLIP), xytext=(k, -CLIP * 1.18),
                       textcoords='data', ha='center', va='top', fontsize=6.6, color=C_HOT)
    else:
        ax[1].text(k, v + (0.07 if v >= 0 else -0.07), '%+.2f' % v, ha='center',
                   va='bottom' if v >= 0 else 'top', fontsize=6.8)
ax[1].set_title('(b) The theory backbone extracts the most climate signal')
save(fig, 'F08_cv')

# ------------------------------------------------------------- F09 +2C damages
fig, ax = plt.subplots(figsize=(10.5, 4.0))
s = dm.sort_values('dmg2C').reset_index(drop=True)
cols = [C_GH if i == 'GHA' else (C_HOT if v < 0 else C_COLD)
        for i, v in zip(s.iso_code, s.dmg2C)]
ax.bar(range(len(s)), s.dmg2C, color=cols, width=.85)
ax.axhline(0, color='k', lw=.8)
gi = s.index[s.iso_code == 'GHA'][0]
ax.annotate('Ghana %.2f pp\n[%.1f, %.1f]' % (s.dmg2C[gi], s.dmg2C_lo[gi], s.dmg2C_hi[gi]),
            (gi, s.dmg2C[gi]), xytext=(gi + 14, -3.2), fontsize=7.5, color=C_GH,
            arrowprops=dict(arrowstyle='->', color=C_GH, lw=.9))
for k in list(range(4)) + list(range(len(s) - 4, len(s))):
    ax.text(k, s.dmg2C[k] + (-.12 if s.dmg2C[k] < 0 else .08), s.iso_code[k],
            fontsize=6, rotation=90, ha='center',
            va='top' if s.dmg2C[k] < 0 else 'bottom')
ax.set_xlim(-2, len(s) + 1)
ax.set_xlabel('Countries, ordered by curve-integrated impact')
ax.set_ylabel('Growth impact of +2 °C (pp per year)')
ax.set_title('Curve-integrated impact of uniform +2 °C warming (%d countries; %d negative)'
             % (len(s), (s.dmg2C < 0).sum()))
save(fig, 'F09_damages')

# --------------------------------------------------- F10 exposure sensitivity
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax[0].scatter(dm.dmg2C_area, dm.dmg2C, s=18, color=C_MID, alpha=.7)
lim = [min(dm.dmg2C.min(), dm.dmg2C_area.min()) - .3, max(dm.dmg2C.max(), dm.dmg2C_area.max()) + .3]
ax[0].plot(lim, lim, 'k--', lw=.8)
for _, r in dm.nlargest(6, 'rank_shift').iterrows():
    ax[0].annotate(r.iso_code, (r.dmg2C_area, r.dmg2C), fontsize=7,
                   xytext=(4, 2), textcoords='offset points', color=C_HOT)
ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel('Impact under area-averaged exposure (pp)')
ax[0].set_ylabel('Impact under city-centred exposure (pp)')
ax[0].set_title('(a) Same curve, different exposure measure\nrank correlation %.2f'
                % dm.dmg2C.corr(dm.dmg2C_area, method='spearman'))
ss = dm.nlargest(12, 'rank_shift').sort_values('rank_shift')
ax[1].barh(range(len(ss)), ss.rank_shift, color=C_HOT, height=.75)
ax[1].set_yticks(range(len(ss))); ax[1].set_yticklabels(ss.country, fontsize=7)
ax[1].set_xlabel('Absolute shift in damage rank (places, of %d)' % len(dm))
ax[1].set_title('(b) Exposure weighting reorders incidence, not the curve')
save(fig, 'F10_exposure_sensitivity')

# ------------------------------------------------------------------ F11 Ghana
gh = d[d.iso_code == 'GHA']
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
ax[0].plot(gh.year, gh.Ta, color=C_HOT, lw=1.3)
ax[0].set_title('(a) Ghana annual temperature'); ax[0].set_xlabel('Year')
ax[0].set_ylabel('°C')
ax[1].bar(gh.year, gh.growth, color=[C_COLD if v > 0 else C_HOT for v in gh.growth])
ax[1].axhline(0, color='k', lw=.6)
ax[1].set_title('(b) Ghana GDP per-capita growth'); ax[1].set_xlabel('Year')
ax[1].set_ylabel('pp')
ax[2].fill_between(G, z['lo'], z['hi'], color=C_COLD, alpha=.15)
ax[2].plot(G, z['hyb'], color=C_COLD, lw=1.6)
tb = gh.T_base_adj.iloc[0]
ax[2].axvline(tb, color=C_GH, lw=1.2)
ax[2].axhline(0, color='k', lw=.6)
ax[2].fill_betweenx([-4, 2], tb, tb + 2, color=C_GH, alpha=.18)
ax[2].set_xlim(0, 30); ax[2].set_ylim(-4, 2)
ax[2].set_title('(c) Ghana on the damage surface\n(+2 °C integration band shaded)')
ax[2].set_xlabel('Baseline climate (°C)'); ax[2].set_ylabel('ME (pp per °C)')
save(fig, 'F11_ghana')

# ------------------------------------------------------------- F12 continental
cc = pd.read_csv('out/continent.csv')
cc = cc.sort_values('dmg2C')
fig, ax = plt.subplots(figsize=(7.0, 3.4))
ax.barh(range(len(cc)), cc.dmg2C, color=[C_HOT if v < -1 else C_MID for v in cc.dmg2C],
        height=.7)
ax.set_yticks(range(len(cc))); ax.set_yticklabels(cc.Continent)
ax.axvline(0, color='k', lw=.8)
for i, v in enumerate(cc.dmg2C):
    ax.text(v - .08, i, '%.2f' % v, va='center', ha='right', fontsize=7.5)
ax.set_xlabel('Mean curve-integrated impact of +2 °C (pp per year)')
ax.set_title('Continental incidence')
save(fig, 'F12_continent')

# -------------------------------------------------------- F13 ground-truth audit
FE = ['Tdev', 'Drought', 'CoastRisk', 'Heatwave', 'Wildfire', 'Lon', 'Area', 'Recycle']
TR = aud['dgp']['truth']
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
for k, arm in enumerate(['pooled', 'within']):
    imp = pd.Series(aimp[arm]).reindex(FE).sort_values(ascending=True)
    col = [{2: C_COLD, 1: C_MID, 0: C_HOT}[TR[f]] for f in imp.index]
    ax[k].barh(range(len(imp)), imp.values, color=col, height=.75)
    ax[k].set_yticks(range(len(imp))); ax[k].set_yticklabels(imp.index, fontsize=7.5)
    r = int(list(imp.index[::-1]).index('Tdev')) + 1
    ax[k].set_xlabel('mean |SHAP|')
    ax[k].set_title('(%s) %s panel\ntemperature driver at rank %d of 8'
                    % ('ab'[k], arm.capitalize(), r))
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in [C_COLD, C_MID, C_HOT]]
ax[0].legend(h, ['documented driver', 'partial driver', 'placebo'],
             frameon=False, loc='lower right', fontsize=7)
met = ['share_placebo_beats_temp', 'rho_mean', 'auc_tv_mean', 'r2_mean']
lbl = ['placebo\noutranks\ntrue driver', 'Spearman\n$\\rho$ vs\ntruth',
       'AUC,\ntime-varying\nfeatures', 'grouped-CV\n$R^2$']
xp = np.arange(len(met)); w = .36
ax[2].bar(xp - w / 2, [aud['pooled'][m] for m in met], w, color=C_HOT, label='pooled')
ax[2].bar(xp + w / 2, [aud['within'][m] for m in met], w, color=C_COLD, label='within')
ax[2].set_xticks(xp); ax[2].set_xticklabels(lbl, fontsize=6.4)
ax[2].set_ylabel('Value (mean of %d replications)' % aud['dgp']['reps'])
ax[2].legend(frameon=False, fontsize=7.5)
ax[2].set_title('(c) Audit metrics across replications')
ax[2].axhline(0, color='k', lw=.7)
save(fig, 'F13_audit')

print('\n13 figures written to figs/')
