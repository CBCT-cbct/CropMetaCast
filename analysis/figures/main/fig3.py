import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_article'))
import figstyle as fs

fs.style()
FIG = 3
B, S, T = fs.SIZES
C = fs.sd(3, 'S21_66_comparisons')
O = fs.sd(3, 'S22_inner_optimism_R2')
M50 = fs.sd(3, 'S23_maize_50_tests')
LC = fs.sd(3, 'S70_learning_curves')
FX = fs.sd(3, 'S70b_best_flexible_all_lines')
WB3 = 'SourceData_Figure3.xlsx'
H_MM = 144
fig = fs.newfig(H_MM)

# =====================================================================================  a: dot matrix
FAM = ['ENET', 'KRR', 'RF', 'GBM', 'MLP', 'STACK']
FAM_HDR = {'ENET': 'Elastic\nnet', 'KRR': 'Kernel\nridge', 'RF': 'Random\nforest', 'GBM': 'Gradient\nboosting',
           'MLP': 'Neural\nnetwork', 'STACK': 'Stacked\nensemble'}
UNITS = [('maize', 'CUBIC_leaf', 'CUBIC leaf', ['G', 'T', 'GT']),
         ('rice', 'Rice210', 'Rice210', ['G', 'T', 'GT']), ('rice', 'HZAU_leaf', 'HZAU leaf', ['G']), ('rice', 'HZAU_grain', 'HZAU grain', ['G']),
         ('canola', 'IPK_canola', 'IPK', ['G', 'T', 'GT'])]
assert [fs.FAMILY_FORM[f] for f in FAM] == ['linear'] + ['nonlinear'] * 5
DRMAX = float(C.dr.abs().max())              # largest |delta r| in the table: the largest dot
D_MAX_MM = 4.8                               # dot diameter for DRMAX
S_MAX = (D_MAX_MM / 25.4 * 72) ** 2          # scatter size (pt^2); area proportional to |delta r|
S_MIN = 9.0                                  # floor so that |delta r| near 0 stays visible with a 1-pt edge
N_UNITS = fs.rec(FIG, 'a', 'number of units (dataset x layer)', int(len(C.groupby(['dataset', 'layer']))),
                 'S21_66_comparisons', 'dataset|layer', how='nunique_pairs')


def dot_size(v):
    return max(S_MAX * abs(v) / DRMAX, S_MIN)


W_A, H_A = 112.0, 76.0
axa = fs.canvas(fig, 0.0, 6.0, W_A, H_A)
X_GRID, CW = 27.0, 11.6
RH, GAP = 4.3, 1.3
Y_HDR = H_A - 3.6
axa.add_patch(Rectangle((X_GRID, Y_HDR), CW * 6, 3.4, fc='#E9E7E1', ec='none', zorder=1))
axa.text(X_GRID + CW * 3, Y_HDR + 1.7, 'Each alternative model minus the linear reference (ridge or GBLUP)', ha='center', va='center',
         fontsize=T, fontweight='bold', zorder=2)
# functional-form band: linear (sparse) | non-linear
for grp, j0, j1, lab in (('linear', 0, 1, 'Linear'), ('nonlinear', 1, 6, 'Non-linear')):
    axa.add_patch(Rectangle((X_GRID + j0 * CW + 0.15, Y_HDR - 3.3), (j1 - j0) * CW - 0.3, 3.0, fc=fs.GROUP[grp],
                            ec=fs.GROUP_EDGE[grp], lw=1.0, zorder=1))
    axa.text(X_GRID + (j0 + j1) / 2 * CW, Y_HDR - 1.8, lab, ha='center', va='center', fontsize=T, fontweight='bold', zorder=2)
for j, f in enumerate(FAM):
    axa.add_patch(Rectangle((X_GRID + j * CW + 0.15, Y_HDR - 9.9), CW - 0.3, 6.2, fc=fs.BAND, ec='none', zorder=1))
    axa.text(X_GRID + (j + 0.5) * CW, Y_HDR - 6.8, FAM_HDR[f], ha='center', va='center', fontsize=T, fontweight='bold',
             linespacing=1.05, zorder=2)
y = Y_HDR - 9.9 - 0.6
rowpos = {}; crop_span = {}; ds_span = {}
last_crop = None
for crop, ds, dlab, lays in UNITS:
    if last_crop is not None and crop != last_crop:
        y -= GAP
    y0_ds = y
    for l in lays:
        rowpos[(ds, l)] = y - RH / 2
        y -= RH
    ds_span[ds] = (y, y0_ds, dlab, crop)
    crop_span.setdefault(crop, [y0_ds, y])
    crop_span[crop][1] = y
    last_crop = crop
Y_BOTTOM = y
for k, ((ds, l), yc) in enumerate(rowpos.items()):
    axa.add_patch(Rectangle((X_GRID, yc - RH / 2), CW * 6, RH, fc='#F7F7F7' if k % 2 == 0 else '#EEEEEE', ec='none', zorder=0.5))
    axa.text(X_GRID - 1.2, yc, fs.LAYER_LAB[l], ha='right', va='center', fontsize=T, zorder=2)
for j in range(1, 6):
    axa.plot([X_GRID + j * CW] * 2, [Y_BOTTOM, Y_HDR - 9.9 - 0.6], color='white', lw=1.0, zorder=0.6)
for ds, (yb, yt, dlab, crop) in ds_span.items():
    axa.text(5.6, (yb + yt) / 2, dlab, ha='left', va='center', fontsize=T, zorder=2)
for crop, (yt, yb) in crop_span.items():
    axa.add_patch(Rectangle((0.3, yb), 4.2, yt - yb, fc=fs.CROP_TINT[crop], ec='none', zorder=1))
    axa.add_patch(Rectangle((0.3, yb), 0.9, yt - yb, fc=fs.CROP[crop], ec='none', zorder=1.1))
    axa.text(2.85, (yt + yb) / 2, fs.CROP_LAB[crop], ha='center', va='center', rotation=90, fontsize=T, fontweight='bold', zorder=2)
for _, r in C.iterrows():
    sel = {'dataset': r.dataset, 'layer': r.layer, 'family': r.family}
    dr = fs.rec(FIG, 'a', f'{r.dataset} {r.layer} {r.family}: median delta r', r.dr, 'S21_66_comparisons', 'dr', sel=sel)
    cls = fs.rec(FIG, 'a', f'{r.dataset} {r.layer} {r.family}: verdict (r)', r.cls_r, 'S21_66_comparisons', 'cls_r', sel=sel)
    yc = rowpos[(r.dataset, r.layer)]; xc = X_GRID + (FAM.index(r.family) + 0.5) * CW
    axa.scatter([xc], [yc], s=dot_size(dr), fc=fs.VERDICT[cls], ec=fs.VERDICT_EDGE[cls], lw=1.0, zorder=4)
CL_ORDER = ['linear_better', 'no_clear', 'nonlinear_better']
yb0 = Y_BOTTOM - 2.6
COUNT_STEP = 3.4
# Separate each three-outcome, two-metric block on the model column boundaries.
for j in range(1, len(FAM)):
    axa.plot([X_GRID + j * CW] * 2, [yb0 - COUNT_STEP - 1.25, yb0 + 1.25],
             color='#BDBDBD', lw=1.0, solid_capstyle='butt')
COUNT_ROWS = [('cls_r', 'r'), ('cls_R2', 'R²')]
counts = {(f, col): C.loc[C.family == f, col].value_counts() for f in FAM for col, _ in COUNT_ROWS}
# Centre the middle pair in the space left by the two outer pairs. Keep both rows aligned.
offsets = {}
for f in FAM:
    two_digits = max(counts[f, col].get(CL_ORDER[0], 0) for col, _ in COUNT_ROWS) >= 10
    offsets[f] = (1.20, 5.57, 8.77) if two_digits else (1.32, 4.97, 8.62)
for m, (col, lab) in enumerate(COUNT_ROWS):
    yy = yb0 - m * COUNT_STEP
    axa.text(X_GRID - 1.2, yy, lab, ha='right', va='center', fontsize=T)
    for j, f in enumerate(FAM):
        g = counts[f, col]
        for q, cls in enumerate(CL_ORDER):
            n = fs.rec(FIG, 'a', f'{f}: count {cls} ({lab})', int(g.get(cls, 0)), 'S21_66_comparisons', col,
                       sel={'family': f, col: cls}, how='count')
            xq = X_GRID + j * CW + offsets[f][q]
            axa.scatter([xq], [yy], s=6.25, fc=fs.VERDICT[cls], ec=fs.VERDICT_EDGE[cls], lw=1.0, zorder=4)
            axa.text(xq + 0.94, yy, str(n), ha='left', va='center', fontsize=T, zorder=5)
axa.text(5.6, yb0 - COUNT_STEP / 2, f'Outcome counts\n({N_UNITS} combinations)', ha='left', va='center', fontsize=T, linespacing=1.05)
XL = X_GRID + 6 * CW + 3.2
axa.text(XL, Y_HDR + 1.7, '|median Δr|', ha='left', va='center', fontsize=T, fontweight='bold')
for k, v in enumerate([0.30, 0.20, 0.10, 0.05, 0.01]):     # size key (scale reference, like axis ticks)
    yy = Y_HDR - 3.8 - k * 4.7
    axa.scatter([XL + 2.4], [yy], s=dot_size(v), fc=fs.VERDICT['no clear change'], ec=fs.VERDICT_EDGE['no clear change'], lw=1.0, zorder=4)
    axa.text(XL + 5.4, yy, f'{v:.2f}', ha='left', va='center', fontsize=T)
axa.text(XL, Y_HDR - 28.2, 'Outcome under r', ha='left', va='center', fontsize=T, fontweight='bold')
for k, (cls, lab) in enumerate([('linear_better', 'linear\nbetter'), ('no_clear', 'no clear\ndifference'), ('nonlinear_better', 'alternative\nbetter')]):
    yy = Y_HDR - 33.0 - k * 5.4
    axa.scatter([XL + 2.4], [yy], s=dot_size(0.10), fc=fs.VERDICT[cls], ec=fs.VERDICT_EDGE[cls], lw=1.0, zorder=4)
    axa.text(XL + 5.4, yy, lab, ha='left', va='center', fontsize=T, linespacing=1.0)
fs.letter(fig, 0.0, 3.0, 'a')

# =====================================================================================  b: training-size curves
axb = fs.A(fig, 129.0, 21.0, 49.0, 42.0)
DSB = {'CUBIC_kernel': 'CUBIC kernel', 'CUBIC_leaf': 'CUBIC leaf', 'Rice210': 'Rice210', 'HZAU_leaf': 'HZAU leaf', 'IPK': 'IPK'}
xmax_all = 0
for ds in DSB:
    ts = 'all' if ds.startswith('CUBIC') else 'r30p_panel'
    for lay, ls, mk in (('G', '-', 'o'), ('T', (0, (3, 1.6)), 's')):
        sel = {'row_type': 'curve', 'split': 'random', 'dataset': ds, 'layer': lay, 'target_set': ts}
        g = fs.select(LC, sel).sort_values('n_train')
        if len(g) == 0:
            continue
        xs = fs.rec(FIG, 'b', f'{ds} {lay}: training lines', g.n_train.values, 'S70_learning_curves', 'n_train', sel=sel,
                    how='sorted_by:n_train', wb=WB3)
        ys = fs.rec(FIG, 'b', f'{ds} {lay}: median r', g.median_r.values, 'S70_learning_curves', 'median_r', sel=sel,
                    how='sorted_by:n_train', wb=WB3)
        col = fs.DS_COL[ds]
        axb.plot(xs, ys, ls=ls, marker=mk, ms=4.0, lw=1.2, color=col, mfc=col, mec=fs.DS_EDGE[ds], mew=1.0, zorder=3)
        f = FX[(FX.dataset == ds) & (FX.layer == lay)]
        if len(f):
            yd = fs.rec(FIG, 'b', f'{ds} {lay}: best alternative family, all lines', f.diamond_median_r.iloc[0],
                        'S70b_best_flexible_all_lines', 'diamond_median_r', sel={'dataset': ds, 'layer': lay}, wb=WB3)
            axb.scatter([xs.max() * 1.06], [yd], marker='D', s=20, fc='white', ec=fs.DS_EDGE[ds], lw=1.0, zorder=5)
axb.set_xscale('log'); axb.set_xticks([50, 100, 200, 400, 800]); axb.set_xticklabels(['50', '100', '200', '400', '800'])
axb.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axb.set_xlabel('Training lines (log scale)'); axb.set_ylabel('Median prediction accuracy (r)')
axb.set_ylim(0.15, 0.65); axb.set_xlim(32, 1450)
fs.tidy(axb, 'y')
hd = {d: plt.Line2D([], [], color=fs.DS_COL[d], lw=1.6, label=lab) for d, lab in DSB.items()}
hg = plt.Line2D([], [], color='#555555', marker='o', ms=3.6, lw=1.0, mfc='#BDBDBD', mec='#555555', label='G, linear')
ht = plt.Line2D([], [], color='#555555', marker='s', ms=3.6, lw=1.0, ls=(0, (3, 1.6)), mfc='#BDBDBD', mec='#555555', label='T, linear')
hf = plt.Line2D([], [], color='#555555', marker='D', ms=3.8, lw=0, mfc='white', mec='#555555', label='best alternative, all lines')
axb.legend(handles=[hg, hd['CUBIC_kernel'], hd['HZAU_leaf'], ht, hd['CUBIC_leaf'], hd['IPK'], hf, hd['Rice210']],
           loc='lower left', bbox_to_anchor=(-0.36, 1.01), ncol=3, handlelength=1.5, handletextpad=0.35, labelspacing=0.22, columnspacing=0.5)
fs.letter(fig, 117.0, 3.0, 'b')

# =====================================================================================  c: CUBIC leaf T, median r by family
Y2 = 88.0
axc = fs.A(fig, 24.0, Y2, 26.0, 41.0)
FL = {'ENET': 'Elastic net', 'RF': 'Random forest', 'GBM': 'Gradient boosting', 'KRR': 'Kernel ridge', 'MLP': 'Neural network',
      'STACK': 'Stacked ensemble', 'LIN': 'Linear (ridge / GBLUP)'}
cl = C[(C.dataset == 'CUBIC_leaf') & (C.layer == 'T')].set_index('family')
lin = fs.rec(FIG, 'c', 'LIN: median r', float(cl.medr_LIN.iloc[0]), 'S21_66_comparisons', 'medr_LIN',
             sel={'dataset': 'CUBIC_leaf', 'layer': 'T', 'family': cl.index[0]}, text=format(float(cl.medr_LIN.iloc[0]), '.3f'), fmt='.3f')
FAMC = ['ENET', 'RF', 'GBM', 'KRR', 'MLP', 'STACK']
fams = ['LIN'] + FAMC
vals = [lin] + [fs.rec(FIG, 'c', f'{f}: median r', float(cl.loc[f, 'medr_fam']), 'S21_66_comparisons', 'medr_fam',
                       sel={'dataset': 'CUBIC_leaf', 'layer': 'T', 'family': f}, text=format(float(cl.loc[f, 'medr_fam']), '.3f'), fmt='.3f')
                for f in FAMC]
order = np.argsort(vals)
for k, i in enumerate(order):
    f = fams[i]; v = vals[i]; grp = fs.FAMILY_FORM[f]
    axc.plot([0.2, v], [k, k], color=fs.GROUP_EDGE[grp], lw=1.0, zorder=1)
    axc.scatter([v], [k], s=fs.MS['summary'], color=fs.GROUP[grp], ec=fs.GROUP_EDGE[grp], lw=1.0, zorder=3)
    axc.text(0.478, k, format(v, '.3f'), va='center', ha='left', fontsize=T)
    if f != 'LIN':
        txt = fs.fmt_num(float(cl.loc[f, 'dr']), '+.3f')
        fs.rec(FIG, 'c', f'{f}: median delta r', float(cl.loc[f, 'dr']), 'S21_66_comparisons', 'dr',
               sel={'dataset': 'CUBIC_leaf', 'layer': 'T', 'family': f}, text=txt, fmt='+.3f')
        axc.text(0.575, k, txt, va='center', ha='left', fontsize=T)
axc.set_yticks(range(len(fams))); axc.set_yticklabels([FL[fams[i]] for i in order])
axc.set_xlim(0.2, 0.47); axc.axvline(lin, color=fs.REF, lw=1.0, ls=(0, (1, 1.5)), zorder=0)
axc.set_xticks([0.2, 0.3, 0.4])
n_leaf = fs.rec(FIG, 'c', 'metabolites (CUBIC leaf T)', int(cl.n.iloc[0]), 'S21_66_comparisons', 'n',
                sel={'dataset': 'CUBIC_leaf', 'layer': 'T', 'family': cl.index[0]})
axc.set_xlabel(f'Median r, {n_leaf} leaf metabolites\n(CUBIC leaf, T)')
axc.text(0.478, len(fams) - 0.3, 'median\nr', fontsize=T, ha='left', va='bottom', linespacing=1.0)
axc.text(0.575, len(fams) - 0.3, 'median\nΔr', fontsize=T, ha='left', va='bottom', linespacing=1.0)
axc.set_ylim(-0.6, len(fams) + 0.2)
hs = [plt.Line2D([], [], marker='o', ls='', mfc=fs.GROUP[g], mec=fs.GROUP_EDGE[g], mew=1.0, ms=5, label=l)
      for g, l in (('linear', 'linear'), ('nonlinear', 'non-linear'))]
href = plt.Line2D([], [], color=fs.REF, lw=1.0, ls=(0, (1, 1.5)), label='linear reference (median r)')
axc.legend(handles=[hs[0], href, hs[1]], loc='lower left', bbox_to_anchor=(-0.62, 1.08), ncol=2, handletextpad=0.3,
           columnspacing=0.8, handlelength=1.4)
fs.letter(fig, 0.0, Y2 - 7.0, 'c')

# =====================================================================================  d: maize 50 primary tests
MEDIAN_COLOR = '#2E2E2E'


def median_legend(ax, loc):
    key = plt.Line2D([], [], ls='none', marker='|', ms=8.0, mew=fs.LW['median'], color=MEDIAN_COLOR, label='median')
    return ax.legend(handles=[key], loc=loc, handlelength=0.4, handletextpad=0.20, borderaxespad=0.3)


axd1 = fs.A(fig, 104.0, Y2 + 0.5, 28.0, 7.0)
VORD = ['worse', 'no clear change', 'improved']
N50 = fs.rec(FIG, 'd', 'number of tests', int(len(M50)), 'S23_maize_50_tests', 'test_index', how='count')
for j, (col, lab) in enumerate([('verdict', 'R²'), ('verdict_r', 'r')]):
    g = M50[col].value_counts(); left = 0
    for kk in VORD:
        n = fs.rec(FIG, 'd', f'{lab}: count {kk}', int(g.get(kk, 0)), 'S23_maize_50_tests', col, sel={col: kk}, how='count')
        if n:
            axd1.barh(j, n, left=left, color=fs.VERDICT[kk], edgecolor=fs.VERDICT_EDGE[kk], lw=1.0, height=0.72)
            axd1.text(left + n / 2, j, str(n), ha='center', va='center', fontsize=T)
        left += n
axd1.set_yticks([0, 1]); axd1.set_yticklabels(['R²', 'r']); axd1.set_xlim(0, N50); axd1.set_ylim(-0.55, 1.55)
axd1.tick_params(axis='x', labelbottom=False, length=0)
axd1.spines['bottom'].set_visible(False)
hs = [mpl.patches.Patch(fc=fs.VERDICT[k], ec=fs.VERDICT_EDGE[k], lw=1.0, label=l) for k, l in [('worse', 'arm A worse'),
                                                                                             ('no clear change', 'no clear change')]]
axd1.legend(handles=hs, loc='lower left', bbox_to_anchor=(-0.58, 1.0), ncol=2, handlelength=1.0, columnspacing=0.8)
axd2 = fs.A(fig, 104.0, Y2 + 11.0, 28.0, 30.0)
FN = {'F12a': 'Leaf G+T', 'F12b': 'Leaf G', 'F12c': 'Kernel G', 'F12d': 'Kernel G, label and\nfeature variants'}
for i, fm in enumerate(['F12a', 'F12b', 'F12c', 'F12d'][::-1]):
    g = M50[M50.family == fm]
    for _, r in g.iterrows():
        sel = {'test_index': r.test_index}
        dr = fs.rec(FIG, 'd', f'test {r.test_index}: delta r', r.dr, 'S23_maize_50_tests', 'dr', sel=sel)
        vr = fs.rec(FIG, 'd', f'test {r.test_index}: verdict (r)', r.verdict_r, 'S23_maize_50_tests', 'verdict_r', sel=sel)
        axd2.scatter(dr, i + fs.jitter(r.test_index, fm, w=0.18), s=fs.MS['point'], fc=fs.VERDICT[vr], ec=fs.VERDICT_EDGE[vr], lw=1.0, zorder=3)
    med = fs.rec(FIG, 'd', f'{fm}: median delta r', float(g.dr.median()), 'S23_maize_50_tests', 'dr', sel={'family': fm}, how='median')
    axd2.plot([med] * 2, [i - 0.33, i + 0.33], color=MEDIAN_COLOR, lw=fs.LW['median'], zorder=4)
axd2.axvline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
labs = []
for f in ['F12a', 'F12b', 'F12c', 'F12d'][::-1]:
    n = fs.rec(FIG, 'd', f'{f}: number of tests', int((M50.family == f).sum()), 'S23_maize_50_tests', 'test_index', sel={'family': f}, how='count')
    labs.append(FN[f] + f' ({n})')
axd2.set_yticks(range(4)); axd2.set_yticklabels(labs)
axd2.set_xlabel('Δr (arm A − arm B)'); axd2.set_ylim(-0.6, 3.6); axd2.margins(x=0.06)
median_legend(axd2, 'upper right')
fs.tidy(axd2, 'x')
fs.letter(fig, 78.0, Y2 - 7.0, 'd')

# =====================================================================================  e: inner-loop optimism
axe = fs.A(fig, 150.0, Y2 + 4.0, 28.0, 37.0)
FAM2 = ['LIN', 'ENET', 'KRR', 'RF', 'GBM', 'MLP']
UC = {'CUBIC_leaf': 'maize', 'Rice210': 'rice', 'HZAU_leaf': 'rice', 'HZAU_grain': 'rice', 'IPK_canola': 'canola'}
for i, fam in enumerate(FAM2[::-1]):
    g = O[O.family == fam]
    for _, r in g.iterrows():
        u, l = r.unit.rsplit('_', 1)
        v = fs.rec(FIG, 'e', f'{r.unit} {fam}: optimism R2', r.optimism_R2, 'S22_inner_optimism_R2', 'optimism_R2',
                   sel={'unit': r.unit, 'family': fam})
        axe.scatter(v, i + fs.jitter(r.unit, fam, w=0.18), s=fs.MS['point'], color=fs.CROP[UC[u]], marker=fs.LAYER_MK[l],
                    ec=fs.CROP_EDGE[UC[u]], lw=1.0, zorder=3)
    med = fs.rec(FIG, 'e', f'{fam}: median optimism', float(g.optimism_R2.median()), 'S22_inner_optimism_R2', 'optimism_R2',
                 sel={'family': fam}, how='median')
    axe.plot([med] * 2, [i - 0.33, i + 0.33], color=MEDIAN_COLOR, lw=fs.LW['median'], zorder=4)
axe.axvline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axe.set_yticks(range(len(FAM2))); axe.set_yticklabels([FL[f].replace(' (ridge / GBLUP)', '') for f in FAM2[::-1]])
axe.set_xlabel('Optimism of the inner\ncross-validation in R²\n(inner score − outer R²)'); axe.set_ylim(-0.6, len(FAM2) + 0.3)
axe.text(0.98, 0.985, 'over-optimistic →', transform=axe.transAxes, ha='right', va='top', fontsize=T)
mleg = median_legend(axe, 'upper right')
# Match the inset above the first row in d and clear the optimism annotation.
mleg.set_bbox_to_anchor((1.0, 0.93))
axe.add_artist(mleg)
fs.tidy(axe, 'x')
hc = [plt.Line2D([], [], marker='o', ls='', color=fs.CROP[c], mec=fs.CROP_EDGE[c], mew=1.0, ms=4.4, label=fs.CROP_LAB[c])
      for c in ['maize', 'rice', 'canola']]
hl = [plt.Line2D([], [], marker=fs.LAYER_MK[l], ls='', color='white', mec='#555555', mew=1.0, ms=4.4, label=fs.LAYER_LAB[l])
      for l in ['G', 'T', 'GT']]
hs = [h for pair in zip(hc, hl) for h in pair]
axe.legend(handles=hs, loc='lower right', bbox_to_anchor=(1.03, 1.0), ncol=3, handletextpad=0.05, columnspacing=0.6, labelspacing=0.15)
fs.letter(fig, 133.0, Y2 - 7.0, 'e')


if __name__ == '__main__':
    fs.apply_line_floor(fig, fs.LINE_FLOOR)
    fs.check_fig(fig, 'Figure3')
    fs.save(fig, 'Figure3', outdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'))
