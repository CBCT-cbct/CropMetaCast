"""Reproduce the article figure from the corresponding Source Data tables."""
import os
import sys
import zipfile
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_article'))
import figstyle as fs
import figicons as fi

fs.style()
FIG = 6
B, S, T = fs.SIZES
M = fs.sd(6, 'S61_model_counts')
CV = fs.sd(6, 'S62_interval_coverage')
PC = fs.sd(6, 'S63_blind_pooled_coverage')
F = fs.sd(6, 'S64_flagleaf_internal_vs_blind')
T1 = fs.sd(6, 'S65_T1_transfer')
S99 = fs.sd(2, 'S99_heldout_all_tests_summary')
INK = '#2E2E2E'
NOMINAL = 0.90      # nominal coverage of the 90% prediction intervals (definition of the interval, reference line only)
RELEASE_ZIP = os.environ.get('PLANTMPA_RELEASE_ZIP', '')
H_MM = 168
fig = fs.newfig(H_MM)

fl = S99[S99.test.str.startswith('rice_flagleaf')]
assert fl.n_heldout_lines.nunique() == 1
N_UNSEEN = fs.rec(FIG, 'b', 'unseen flag-leaf lines', int(fl.n_heldout_lines.iloc[0]), 'S99_heldout_all_tests_summary', 'n_heldout_lines',
                  sel={'test': list(fl.test)}, how='unique', wb='SourceData_Figure2.xlsx')

# =====================================================================================  a: model counts
axa = fs.A(fig, 34.0, 17.0, 62.0, 44.0)
BAR_H = 0.54       # bar height (row pitch 1.0): leaves room for the bold no-signal count between rows
rowsA = [('Rice210', 'Rice210', 'rice'), ('HZAU_leaf', 'HZAU leaf', 'rice'), ('HZAU_grain', 'HZAU grain', 'rice'),
         ('IPK_canola', 'IPK', 'canola'), ('RIPR_leaf', 'RIPR', 'canola')]
FAM_ORDER = ['LIN-GT', 'LIN-G', 'ENET', 'WK', 'KRR']
tot = {}
for ds, lab, c in rowsA:
    gg = M[(M.dataset == ds) & (M.family != 'G-only fallback')]
    tot[ds] = fs.rec(FIG, 'a', f'{lab}: models', int(gg.n_models.sum()), 'S61_model_counts', 'n_models',
                     sel={'dataset': ds, 'family': list(gg.family)}, how='sum')
fbn = fs.rec(FIG, 'a', 'Rice210 G-only fallbacks', int(M[M.family == 'G-only fallback'].n_models.iloc[0]), 'S61_model_counts', 'n_models',
             sel={'family': 'G-only fallback'})
XMAX = float(np.ceil(max(max(tot.values()), fbn) * 1.14 / 50) * 50)
AXW = 62.0
for i, (ds, lab, c) in enumerate(rowsA):
    y = len(rowsA) - i; left = 0
    gg = M[(M.dataset == ds) & (M.family != 'G-only fallback')].set_index('family')
    for f in FAM_ORDER:
        if f not in gg.index:
            continue
        n = fs.rec(FIG, 'a', f'{lab} {f}: models with signal', int(gg.loc[f, 'n_with_signal']), 'S61_model_counts', 'n_with_signal',
                   sel={'dataset': ds, 'family': f})
        if n:
            axa.barh(y, n, left=left, color=fs.FAMILY[f], edgecolor=fs.FAMILY_EDGE[f], lw=1.0, height=BAR_H, zorder=2)
            if n / XMAX * AXW >= 6.0:
                if fs.contrast_with_black(fs.FAMILY[f]) >= 4.5:      # black count directly on the fill, no label box
                    axa.text(left + n / 2, y, str(n), ha='center', va='center', fontsize=T, zorder=4)
                else:                                                 # fill too dark for black text: count above its segment
                    axa.text(left + n / 2, y + BAR_H / 2 + 0.03, str(n), ha='center', va='bottom', fontsize=T, zorder=4)
        left += n
    nsig = fs.rec(FIG, 'a', f'{lab}: models without predictive signal', int(gg.n_no_signal.sum()), 'S61_model_counts', 'n_no_signal',
                  sel={'dataset': ds, 'family': list(gg.index)}, how='sum')
    if nsig:
        axa.barh(y, nsig, left=left, color=fs.ALARM, edgecolor=fs.edge(fs.ALARM, 18), lw=1.0, height=BAR_H, zorder=2)
        axa.text(left + nsig / 2, y + BAR_H / 2 + 0.03, str(nsig), ha='center', va='bottom', fontsize=T, fontweight='bold', zorder=4)
        left += nsig
    assert left == tot[ds], (ds, left, tot[ds])
    axa.text(left + XMAX * 0.012, y, f'{tot[ds]:,}', ha='left', va='center', fontsize=T)
axa.barh(0, fbn, color='white', edgecolor=fs.LAYER_EDGE['G'], hatch='//////', lw=1.0, height=BAR_H, zorder=2)
axa.text(fbn + XMAX * 0.012, 0, f'{fbn:,}', ha='left', va='center', fontsize=T)
axa.set_yticks([len(rowsA) - i for i in range(len(rowsA))] + [0])
axa.set_yticklabels([r[1] for r in rowsA] + ['Rice210 G-only\nbackup models'], linespacing=1.0)
axa.set_xlim(0, XMAX); axa.set_ylim(-0.6, len(rowsA) + 0.6); axa.set_xlabel('Number of per-metabolite models')
for c in ('rice', 'canola'):                      # crop groups, labelled as in Fig. 2
    ys_ = [len(rowsA) - k for k, r_ in enumerate(rowsA) if r_[2] == c]
    axa.add_patch(Rectangle((-21.0 / AXW, min(ys_) - BAR_H / 2), 1.4 / AXW, max(ys_) - min(ys_) + BAR_H, transform=axa.get_yaxis_transform(),
                            fc=fs.CROP[c], ec=fs.CROP_EDGE[c], lw=1.0, clip_on=False))
    axa.text(-23.2 / AXW, (min(ys_) + max(ys_)) / 2, fs.CROP_LAB[c], transform=axa.get_yaxis_transform(), rotation=90, ha='center',
             va='center', fontsize=T, fontweight='bold')
fs.tidy(axa, 'x')
items = [(fs.FAMILY_LAB[f].replace(' (sparse linear)', '').replace(' (linear G and T kernels)', '').replace(' (RBF)', ''),
          fs.FAMILY[f], fs.FAMILY_EDGE[f]) for f in FAM_ORDER]
items += [('No predictive ability', fs.ALARM, fs.edge(fs.ALARM, 18)), ('G-only backup model', 'white', fs.LAYER_EDGE['G'], '//////')]
fs.box_legend(axa, items, loc='lower left', ncol=3, bbox=(-0.5, 1.0), handlelength=1.3, handleheight=0.9, columnspacing=0.8,
              labelspacing=0.3, handletextpad=0.35)
fs.letter(fig, 0.0, 3.0, 'a')

# =====================================================================================  b: interval coverage
axb = fs.A(fig, 114.0, 17.0, 64.0, 44.0)
cats = [('Rice210', 'Rice210', 'rice'), ('HZAU_leaf', 'HZAU leaf', 'rice'), ('HZAU_grain', 'HZAU grain', 'rice'), ('IPK_canola', 'IPK', 'canola'),
        ('RIPR_leaf', 'RIPR', 'canola'), ('Flagleaf_WW', 'WW', 'rice'), ('Flagleaf_WL', 'WL', 'rice'), ('Flagleaf_response', 'Response', 'rice')]
xp = [0, 1.1, 2.2, 3.3, 4.4, 6.0, 7.0, 8.1]
for x, (k, lab, c) in zip(xp, cats):
    v = fs.rec(FIG, 'b', f'{lab}: coverage per metabolite', CV[CV.set == k].coverage.values, 'S62_interval_coverage', 'coverage',
               sel={'set': k}, how='array')
    axb.scatter(x + np.array([fs.jitter(k, i) for i in range(len(v))]), v, s=fs.MS['dense'], color=fs.CROP_EDGE[c],
                alpha=0.5, lw=0, rasterized=True, zorder=2)          # one point style for every set
    md = fs.rec(FIG, 'b', f'{lab}: median coverage', float(np.median(v)), 'S62_interval_coverage', 'coverage', sel={'set': k}, how='median')
    axb.plot([x - 0.38, x + 0.38], [md, md], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
axb.axhline(NOMINAL, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axb.text(-0.65, NOMINAL + 0.014, 'nominal', fontsize=T, ha='left', va='bottom')
axb.set_xticks(xp); axb.set_xticklabels([c[1].replace(' ', '\n') for c in cats], linespacing=1.0)
axb.set_ylim(0.62, 1.03); axb.set_xlim(-0.7, 8.9)
axb.set_ylabel('Coverage of nominal 90% intervals\n(dots: per metabolite; bars: median)')
axb.text(2.2, 1.05, 'Same lines', ha='center', va='bottom', fontsize=S, fontweight='bold')
axb.text(7.0, 1.05, f'{N_UNSEEN} held-out lines\n(rice flag leaf)', ha='center', va='bottom', fontsize=S, fontweight='bold', linespacing=1.0)
for x, k in zip(xp[5:], ['Flagleaf_WW', 'Flagleaf_WL', 'Flagleaf_WLminusWW']):
    e = fs.rec(FIG, 'b', f'{k}: pooled coverage', float(PC[PC.population == k].estimate.iloc[0]), 'S63_blind_pooled_coverage', 'estimate',
               sel={'population': k}, text=format(float(PC[PC.population == k].estimate.iloc[0]), '.3f'), fmt='.3f')
    axb.text(x, 0.645, format(e, '.3f'), ha='center', va='bottom', fontsize=T)
axb.text(5.2, 0.645, 'pooled', ha='right', va='bottom', fontsize=T)
axb.axvline(5.2, color=fs.GRID, lw=1.0, zorder=0)
fs.tidy(axb, 'y')
axb.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=fs.CROP_EDGE[c], alpha=0.5, mew=0, ms=3.2, label=fs.CROP_LAB[c])
                    for c in ('rice', 'canola')], loc='lower left', ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.3)
fs.letter(fig, 99.0, 3.0, 'b')

# =====================================================================================  c: development-set vs held-out R2
for k, (tr_, pop, ttl) in enumerate([('WW', 'Flagleaf_WW', 'Well-watered'), ('WL', 'Flagleaf_WL', 'Water-limited'),
                                       ('DELTA', 'Flagleaf_WLminusWW', 'Response (WL − WW)')]):
    ax = fs.A(fig, 22.0 + k * 54.0, 84.0, 34.0, 32.0)
    g = F[F.trait == tr_]
    xi = fs.rec(FIG, 'c', f'{tr_}: development-set R2', g.internal_R2_selected.values, 'S64_flagleaf_internal_vs_blind', 'internal_R2_selected',
                sel={'trait': tr_}, how='array')
    yb = fs.rec(FIG, 'c', f'{tr_}: held-out R2', g.blind_R2.values, 'S64_flagleaf_internal_vs_blind', 'blind_R2', sel={'trait': tr_}, how='array')
    ax.scatter(xi, yb, s=fs.MS['dense'] + 3, color=fs.CROP_EDGE['rice'], alpha=0.7, lw=0, zorder=3)
    lo = min(xi.min(), yb.min()) - 0.02; hi = max(xi.max(), yb.max()) + 0.02
    ax.plot([lo, hi], [lo, hi], color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.text(0.97, 0.03, 'dashed: 1:1', transform=ax.transAxes, ha='right', va='bottom', fontsize=T)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    t = T1[(T1.population == pop) & (T1.statistic.str.startswith('spearman'))].iloc[0]
    d = T1[(T1.population == pop) & (T1.statistic.str.startswith('median(blind'))].iloc[0]
    rho = fs.rec(FIG, 'c', f'{pop}: Spearman rho', float(t.estimate), 'S65_T1_transfer', 'estimate', sel={'population': pop, 'statistic': t.statistic},
                 text=format(float(t.estimate), '.2f'), fmt='.2f')
    sh = fs.rec(FIG, 'c', f'{pop}: median shift', float(d.estimate), 'S65_T1_transfer', 'estimate', sel={'population': pop, 'statistic': d.statistic},
                text=fs.fmt_num(float(d.estimate), '+.3f'), fmt='+.3f')
    ax.text(0.05, 0.95, f'ρ = {rho:.2f}\nmedian shift {fs.fmt_num(sh, "+.3f")}', transform=ax.transAxes, va='top', fontsize=T)
    ax.set_title(ttl, fontsize=S, loc='left', pad=2)
    ax.set_xlabel('Development-set R²\n(cross-validated)')
    if k == 0:
        ax.set_ylabel(f'R² on {N_UNSEEN} held-out lines')
    fs.tidy(ax, None)
fs.letter(fig, 0.0, 77.0, 'c')

# =====================================================================================  d: CropMetaCast workflow
N_CARDS = None
if os.path.exists(RELEASE_ZIP):
    with zipfile.ZipFile(RELEASE_ZIP) as z:
        mi = pd.read_csv(z.open([n for n in z.namelist() if n.endswith('registry/model_index.csv')][0]))
    N_CARDS = fs.rec(FIG, 'd', 'model cards in the release', int(len(mi)), 'registry/model_index.csv', 'model_id', how='count', wb='release')
    N_INT = fs.rec(FIG, 'd', 'models with 90% prediction intervals', int(mi.interval_q90.notna().sum()), 'registry/model_index.csv',
                   'interval_q90', how='notna_count', wb='release')
else:
    mi = fs.sd(14, 'model_index_v10')
    N_CARDS = len(mi)
    N_INT = int(mi.interval_q90.notna().sum())
ax = fs.canvas(fig, 0, 134.0, 180, 30.0)
# every box is fitted to its own text (same padding on both sides); the whole strip is centred on the page
PAD = 2.6
IN_ITEMS = (('G', 'Genotypes (VCF, table or reads)', 22.0), ('T', 'Transcriptome (matrix or reads)', 8.0))
OUT_ITEMS = ('Predicted level', '90% prediction interval', 'Accuracy (r, R²)', 'Input checks')
MID_LINES = []  # Fig. 6 reports the model counts in the legend.
w_in = {lab: PAD + 6.0 + 3.0 + fs.text_mm(ax, word, S)[0] + PAD for lab, word, _ in IN_ITEMS}
w_out = [fs.text_mm(ax, t, S)[0] + 2 * PAD for t in OUT_ITEMS]
w_mid_txt = max([fs.text_mm(ax, 'Per-metabolite model', S, weight='bold')[0]] + [fs.text_mm(ax, t, S)[0] for t in MID_LINES])
W_MID = 4.0 + 8.0 + 4.0 + w_mid_txt + 4.0
GAP_IN, GAP_OUT, STUB = 14.0, 9.0, 3.0
x_in = (180.0 - (max(w_in.values()) + GAP_IN + W_MID + GAP_OUT + STUB + max(w_out))) / 2
x_mid = x_in + max(w_in.values()) + GAP_IN
x_br = x_mid + W_MID + GAP_OUT
for lab, word, y in IN_ITEMS:
    fs.rbox(ax, x_in, y - 5.0, w_in[lab], 10.0, fc=fs.BAND, ec='none', lw=0, r=1.4, z=1)
    ax.add_patch(Rectangle((x_in + PAD, y - 3.0), 6.0, 6.0, fc=fs.LAYER[lab], ec=fs.LAYER_EDGE[lab], lw=1.0, zorder=3))
    ax.text(x_in + PAD + 3.0, y, lab, fontsize=S, fontweight='bold', ha='center', va='center', zorder=4)
    ax.text(x_in + PAD + 9.0, y, word, fontsize=S, ha='left', va='center', zorder=4)
    fs.arrow(ax, x_in + w_in[lab] + 0.6, y, x_mid - 0.6, 15.0 + (y - 15.0) * 0.3, lw=1.0, ms=6)
fs.rbox(ax, x_mid, 2.0, W_MID, 26.0, fc='white', ec=INK, lw=1.0, r=1.4, z=2)
fi.icon_card(ax, x_mid + 4.0, 9.0, 8.0, 9.0)
xt = x_mid + 16.0 + w_mid_txt / 2
ax.text(xt, 20.0, 'Per-metabolite model', fontsize=S, fontweight='bold', ha='center', va='center', zorder=3)
for t, yy in zip(MID_LINES, (12.2, 8.6)):
    ax.text(xt, yy, t, fontsize=S, ha='center', va='center', zorder=3)
fs.arrow(ax, x_mid + W_MID + 0.6, 15.0, x_br - 0.6, 15.0, lw=1.0, ms=6)
ax.plot([x_br, x_br], [3.0, 27.0], color='#6E6E6E', lw=1.0, zorder=2)
for yy, t, w in zip((27.0, 19.0, 11.0, 3.0), OUT_ITEMS, w_out):
    ax.plot([x_br, x_br + STUB], [yy, yy], color='#6E6E6E', lw=1.0, zorder=2)
    fs.rbox(ax, x_br + STUB, yy - 3.0, w, 6.0, fc=fs.BAND, ec='none', lw=0, r=1.0, z=1)
    ax.text(x_br + STUB + PAD, yy, t, fontsize=S, ha='left', va='center', zorder=3)
fs.letter(fig, 0.0, 130.0, 'd')
GEOM_D = dict(x_in=round(x_in, 2), w_in={k: round(v, 2) for k, v in w_in.items()}, x_mid=round(x_mid, 2), w_mid=round(W_MID, 2), x_out=round(x_br + STUB, 2),
              w_out=[round(w, 2) for w in w_out], strip_left=round(x_in, 2), strip_right=round(x_br + STUB + max(w_out), 2))


if __name__ == '__main__':
    fs.apply_line_floor(fig, fs.LINE_FLOOR)
    fs.check_fig(fig, 'Figure6')
    fs.save(fig, 'Figure6', outdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'))
