"""Graphical abstract - four panels, one per headline finding."""
import numpy as np, pandas as pd, json, pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
C_HOT, C_COLD, C_MID, C_GH = '#c0392b', '#2471a3', '#7f8c8d', '#e67e22'

sp = pd.DataFrame(json.load(open('out/spec_table.json')))
z = np.load('out/curves.npz')
dm = pd.read_csv('out/damages2C.csv')
au = json.load(open('out/audit.json'))
cv = json.load(open('out/cv.json'))
G, bt = z['grid'], z['boot']

fig, ax = plt.subplots(1, 4, figsize=(15.2, 3.5))

# (1) specification map ---------------------------------------------------------
sf = sp[sp['sample'] == 'full'].copy()
sf['o'] = sf.trends.map({'none': 0, 'linear': 1, 'quadratic': 2})
w = .36
for k, (ex, col, lab) in enumerate([('area', C_COLD, 'area-averaged'),
                                    ('adjusted', C_HOT, 'city-centred')]):
    q = sf[sf.exposure == ex].sort_values('o')
    ax[0].bar(q.o + (k - .5) * w, q.b2, w, yerr=1.645 * q.se_b2, color=col,
              capsize=2.5, label=lab, edgecolor='w')
ax[0].axhline(0, color='k', lw=.8)
ax[0].set_xticks(range(3))
ax[0].set_xticklabels(['no\ntrends', 'linear\ntrends', 'quadratic\ntrends'], fontsize=7.5)
ax[0].set_ylabel('$\\beta_2$ (coefficient on $T^2$)')
ax[0].legend(frameon=False, fontsize=7, loc='lower left')
ax[0].set_ylim(-0.062, 0.014)
ax[0].text(0, 0.006, 'p = 0.74–0.89', ha='center', fontsize=7, color='#2c3e50')
ax[0].text(1.5, 0.006, 'p = 0.011–0.019', ha='center', fontsize=7, color='#2c3e50')
ax[0].set_title('1  Trend controls — not exposure —\ndecide identification',
                fontsize=9, loc='left')

# (2) damage surface ------------------------------------------------------------
ax[1].fill_between(G, z['lo'], z['hi'], color=C_COLD, alpha=.16)
ax[1].plot(G, z['hyb'], color=C_COLD, lw=2)
ax[1].axhline(0, color='k', lw=.8)
ax[1].axvline(float(z['T_star']), color='k', ls=':', lw=.9)
tb = dm.loc[dm.iso_code == 'GHA', 'T_base_adj'].iloc[0]
ax[1].axvline(tb, color=C_GH, lw=1.1)
ax[1].text(tb - .5, -3.4, 'Ghana', fontsize=7.5, rotation=90, ha='right',
           va='bottom', color=C_GH)
ax[1].set_xlim(0, 30); ax[1].set_ylim(-3.6, 1.5)
ax[1].set_xlabel('Baseline climate (°C)')
ax[1].set_ylabel('Marginal effect of +1 °C (pp)')
ax[1].text(0.6, -3.35, '$T^*$ = 11.2 °C\n90% CI [1.7, 18.3]', fontsize=7.3,
           va='bottom', color='#2c3e50')
ax[1].set_title('2  The optimum is not identified;\nthe sign in hot economies is',
                fontsize=9, loc='left')

# (3) fit vs faithfulness -------------------------------------------------------
lbls = ['grouped-CV\n$R^2$', 'placebo outranks\ntrue driver']
xp = np.arange(2); w2 = .36
pool = [au['pooled']['r2_mean'], au['pooled']['share_placebo_beats_temp']]
wth = [au['within']['r2_mean'], au['within']['share_placebo_beats_temp']]
ax[2].bar(xp - w2 / 2, pool, w2, color=C_HOT, label='pooled')
ax[2].bar(xp + w2 / 2, wth, w2, color=C_COLD, label='within-transformed')
for x_, v in zip(xp - w2 / 2, pool):
    ax[2].text(x_, v + .03, '%.2f' % v, ha='center', fontsize=7.5, color=C_HOT)
for x_, v in zip(xp + w2 / 2, wth):
    ax[2].text(x_, v + .03, '%.2f' % v, ha='center', fontsize=7.5, color=C_COLD)
ax[2].set_xticks(xp); ax[2].set_xticklabels(lbls, fontsize=7.5)
ax[2].set_ylim(0, 1.18)
ax[2].axhline(0, color='k', lw=.8)
ax[2].legend(frameon=False, fontsize=7, loc='upper center', ncol=1)
ax[2].set_title('3  The better-fitting model is\nthe unfaithful one', fontsize=9, loc='left')

# (4) incidence -----------------------------------------------------------------
ax[3].scatter(dm.dmg2C_area, dm.dmg2C, s=13, color=C_MID, alpha=.72)
lim = [dm.dmg2C.min() - .35, dm.dmg2C.max() + .35]
ax[3].plot(lim, lim, 'k--', lw=.8)
for _, r in dm.nlargest(4, 'rank_shift').iterrows():
    ax[3].annotate(r.iso_code, (r.dmg2C_area, r.dmg2C), fontsize=7, color=C_HOT,
                   xytext=(4, 2), textcoords='offset points')
ax[3].set_xlim(lim); ax[3].set_ylim(lim)
ax[3].set_xlabel('Impact, area-averaged (pp)')
ax[3].set_ylabel('Impact, city-centred (pp)')
ax[3].text(lim[0] + .2, lim[1] - .5, 'same curve,\nup to 69 rank places moved',
           fontsize=7.3, va='top', color='#2c3e50')
ax[3].set_title('4  Exposure weighting moves\nincidence, not the curve', fontsize=9, loc='left')

fig.suptitle('Theory-guided ML for the temperature–growth damage surface: '
             '133 countries, 1962–2022', fontsize=10.5, y=1.06, x=0.5)
fig.savefig('figs/GA_graphical_abstract.png')
print('graphical abstract written')
