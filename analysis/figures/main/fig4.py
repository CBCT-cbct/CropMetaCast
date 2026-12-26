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

fs.style(font_mode='arial')
FIG = 4
B, S, T = fs.SIZES
G = fs.sd(4, 'S31b_rice_gain_r_and_R2')
S31 = fs.sd(4, 'S31_gain_by_class')
D = fs.sd(4, 'S33_class_contrasts_bootstrap')
TRX = fs.sd(4, 'S34_IPK_TR_minus_TG')
S35 = fs.sd(4, 'S35_TR_minus_TG_summary')
INK = '#2E2E2E'
CK = {'primary': 'primary', 'other specialised': 'other specialised', 'flavonoid': 'flavonoid', 'secondary': 'flavonoid'}
H_MM = 132
fig = fs.newfig(H_MM)


def dense(ax, x, y, cls, **kw):
    """many points: darker class colour, no outline (a 1-pt outline would swamp 1-mm points)"""
    ax.scatter(x, y, s=fs.MS['dense'] + 3, color=fs.CLASS_EDGE[cls], alpha=0.75, lw=0, zorder=3, **kw)


# =====================================================================================  a: gain by group
axa = fs.A(fig, 18.0, 13.0, 80.0, 46.0)
cats = [('Rice210', 'S31b_rice_gain_r_and_R2', {'grp': 'primary'}, 0.0, 'primary', 'Primary'),
        ('Rice210', 'S31b_rice_gain_r_and_R2', {'grp': 'other specialised'}, 1.0, 'other specialised', 'Other\nspecialised'),
        ('Rice210', 'S31b_rice_gain_r_and_R2', {'grp': 'flavonoid'}, 2.0, 'flavonoid', 'Flavonoids'),
        ('IPK', 'S31_gain_by_class', {'dataset': 'IPK', 'class3': 'primary'}, 3.5, 'primary', 'Primary'),
        ('IPK', 'S31_gain_by_class', {'dataset': 'IPK', 'class3': 'secondary'}, 4.5, 'flavonoid', 'Phenyl-\npropanoids')]
ticks = []
for ds, sheet, sel, xp, cls, lab in cats:
    src = G if sheet.startswith('S31b') else S31
    g = fs.select(src, sel)
    v = fs.rec(FIG, 'a', f'{ds} {lab.replace(chr(10), " ")}: gain per metabolite', g.gain_GT_minus_G.values, sheet, 'gain_GT_minus_G',
               sel=sel, how='array')
    dense(axa, xp + np.array([fs.jitter(ds, t, w=0.3) for t in g.target_id]), v, cls)
    med = fs.rec(FIG, 'a', f'{ds} {lab.replace(chr(10), " ")}: median gain', float(np.median(v)), sheet, 'gain_GT_minus_G', sel=sel, how='median')
    axa.plot([xp - 0.38, xp + 0.38], [med, med], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
    n = fs.rec(FIG, 'a', f'{ds} {lab.replace(chr(10), " ")}: n', int(len(g)), sheet, 'gain_GT_minus_G', sel=sel, how='count')
    ticks.append((xp, f'{lab}\n(n = {n})'))
axa.axhline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axa.set_xticks([t[0] for t in ticks]); axa.set_xticklabels([t[1] for t in ticks], linespacing=1.05)
axa.tick_params(axis='x', length=0, pad=3)
axa.set_ylabel('Gain in r from adding T\n(G+T − G, per metabolite)')
axa.set_xlim(-0.6, 5.1); axa.set_ylim(-0.3, 0.8)
fs.tidy(axa, 'y')
for crop, lab, (x0, x1) in (('rice', 'Rice (Rice210)', (-0.5, 2.5)), ('canola', 'Canola (IPK)', (3.0, 5.0))):
    fs.band(axa, x0, x1, lab, fs.CROP_TINT[crop], y=1.02, h=0.085)
    axa.plot([x0, x1], [1.02, 1.02], transform=axa.get_xaxis_transform(), color=fs.CROP[crop], lw=1.4, clip_on=False, zorder=3,
             solid_capstyle='butt')
fs.letter(fig, 0.0, 6.0, 'a')

# =====================================================================================  b: group contrasts
axb = fs.A(fig, 134.0, 13.0, 44.0, 46.0)
rows = [('Rice210', 'primary - flavonoid', 'Primary − flavonoids', 'rice'),
        ('Rice210', 'primary - other specialised', 'Primary − other specialised', 'rice'),
        ('Rice210', 'other specialised - flavonoid', 'Other specialised − flavonoids', 'rice'),
        ('IPK', 'primary - phenylpropanoid', 'Primary − phenylpropanoids', 'canola')]
yl = []
for i, (ds, ct, lab, crop) in enumerate(rows):
    y = len(rows) - 1 - i
    for met, dy in (('r', 0.17), ('R2', -0.17)):
        sel = {'dataset': ds, 'contrast': ct, 'metric': met}
        r = fs.select(D, sel).iloc[0]
        d_, lo, hi = (fs.rec(FIG, 'b', f'{ds} {ct} {met}: {k}', float(r[k]), 'S33_class_contrasts_bootstrap', k, sel=sel) for k in ('diff', 'lo', 'hi'))
        axb.plot([lo, hi], [y + dy, y + dy], color=fs.CROP_EDGE[crop], lw=1.2, solid_capstyle='butt', zorder=2)
        if met == 'r':
            axb.scatter([d_], [y + dy], s=fs.MS['summary'], fc=fs.CROP[crop], ec=fs.CROP_EDGE[crop], lw=1.0, zorder=3)
        else:
            axb.scatter([d_], [y + dy], s=fs.MS['summary'], fc='white', ec=fs.CROP_EDGE[crop], lw=1.0, zorder=3)
    yl.append((y, f'{lab}\n({fs.DS_LAB.get(ds, ds)})'))
axb.axvline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axb.set_yticks([p[0] for p in yl]); axb.set_yticklabels([p[1] for p in yl], linespacing=1.05)
axb.set_ylim(-0.6, len(rows) - 0.4); axb.set_xlim(-0.12, 0.34)
axb.set_xlabel('Difference in median gain\n(95% bootstrap interval)')
fs.tidy(axb, 'x')
hs = [plt.Line2D([], [], marker='o', ls='', mfc='#BDBDBD', mec='#555555', mew=1.0, ms=5.4, label='r'),
      plt.Line2D([], [], marker='o', ls='', mfc='white', mec='#555555', mew=1.0, ms=5.4, label='R²')]
axb.legend(handles=hs, loc='lower right', bbox_to_anchor=(1.02, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8)
fs.letter(fig, 100.0, 6.0, 'b')

# =====================================================================================  c: Rice210 classes
axc = fs.A(fig, 37.0, 82.0, 52.0, 37.0)
LAB = {'amino_acid': 'Amino acids', 'lipid': 'Lipids', 'nucleotide': 'Nucleotides', 'organic_acid': 'Organic acids', 'sugar': 'Sugars',
       'amine': 'Phenolamides', 'flavonoid': 'Flavonoids', 'phenolic': 'Phenolics', 'terpene': 'Terpenoids'}
med = G.groupby('class_label').gain_GT_minus_G.median().sort_values()
order = list(med.index)
ylab = []
for i, cl in enumerate(order):
    g = G[G.class_label == cl]
    cls = CK[g.grp.iloc[0]]
    v = fs.rec(FIG, 'c', f'{cl}: gain per metabolite', g.gain_GT_minus_G.values, 'S31b_rice_gain_r_and_R2', 'gain_GT_minus_G',
               sel={'class_label': cl}, how='array')
    dense(axc, v, i + np.array([fs.jitter(cl, t, w=0.25) for t in g.target_id]), cls)     # same point style in every row
    m = fs.rec(FIG, 'c', f'{cl}: median gain', float(med[cl]), 'S31b_rice_gain_r_and_R2', 'gain_GT_minus_G', sel={'class_label': cl}, how='median')
    axc.plot([m, m], [i - 0.38, i + 0.38], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
    n = fs.rec(FIG, 'c', f'{cl}: n', int(len(g)), 'S31b_rice_gain_r_and_R2', 'gain_GT_minus_G', sel={'class_label': cl}, how='count')
    ylab.append(f'{LAB[cl]} ({n})')
axc.set_yticks(range(len(order))); axc.set_yticklabels(ylab)
pm = fs.rec(FIG, 'c', 'primary median', float(G[G.class3 == 'primary'].gain_GT_minus_G.median()), 'S31b_rice_gain_r_and_R2',
            'gain_GT_minus_G', sel={'class3': 'primary'}, how='median')
sm = fs.rec(FIG, 'c', 'all specialised median', float(G[G.class3 == 'secondary'].gain_GT_minus_G.median()), 'S31b_rice_gain_r_and_R2',
            'gain_GT_minus_G', sel={'class3': 'secondary'}, how='median')
axc.axvline(pm, color=fs.CLASS_EDGE['primary'], lw=1.0, ls=(0, (3, 2)), zorder=0)
axc.axvline(sm, color=fs.CLASS_EDGE['other specialised'], lw=1.0, ls=(0, (3, 2)), zorder=0)
axc.text(pm + 0.01, 1.02, 'primary median', transform=axc.get_xaxis_transform(), fontsize=T, va='bottom', ha='left')
axc.text(sm - 0.01, 1.02, 'all specialised median', transform=axc.get_xaxis_transform(), fontsize=T, va='bottom', ha='right')
axc.set_xlabel('Gain in r from adding T (G+T − G), Rice210'); axc.set_ylim(-0.6, len(order) - 0.4)
fs.tidy(axc, 'x')
fs.letter(fig, 0.0, 69.0, 'c')

# =====================================================================================  d: T_R minus T_G
axd = fs.A(fig, 134.0, 76.0, 44.0, 37.0)
rowsd = [('IPK', 'primary', 'Canola primary', 'canola', 'primary'), ('IPK', 'specialised', 'Canola specialised', 'canola', 'secondary'),
         ('Rice210', 'amino acids', 'Rice amino acids', 'rice', None), ('Rice210', 'lipids', 'Rice lipids', 'rice', None),
         ('Rice210', 'flavonoids', 'Rice flavonoids', 'rice', None)][::-1]
ylab = []
for yy, (ds, grp, lab, crop, c3) in enumerate(rowsd):
    sel = {'dataset': ds, 'group': grp}
    srow = fs.select(S35, sel).iloc[0]
    if c3 is not None:
        g = TRX[TRX.class3 == c3]
        v = fs.rec(FIG, 'd', f'{lab}: per compound', g.TR_minus_TG.values, 'S34_IPK_TR_minus_TG', 'TR_minus_TG', sel={'class3': c3}, how='array')
        axd.scatter(v, yy + np.array([fs.jitter(grp, c, w=0.25) for c in g.compound]), s=fs.MS['dense'] + 3, color=fs.CROP_EDGE[crop],
                    alpha=0.6, lw=0, zorder=2)
    if not np.isnan(srow.lo):
        lo = fs.rec(FIG, 'd', f'{lab}: lo', float(srow.lo), 'S35_TR_minus_TG_summary', 'lo', sel=sel)
        hi = fs.rec(FIG, 'd', f'{lab}: hi', float(srow.hi), 'S35_TR_minus_TG_summary', 'hi', sel=sel)
        axd.plot([lo, hi], [yy, yy], color=fs.CROP_EDGE[crop], lw=1.2, zorder=3, solid_capstyle='butt')
    m = fs.rec(FIG, 'd', f'{lab}: median', float(srow.median_TR_minus_TG), 'S35_TR_minus_TG_summary', 'median_TR_minus_TG', sel=sel)
    axd.scatter([m], [yy], s=fs.MS['summary_large'], marker='D', color=fs.CROP[crop], ec=fs.CROP_EDGE[crop], lw=1.0, zorder=4)
    n = fs.rec(FIG, 'd', f'{lab}: n', int(srow.n), 'S35_TR_minus_TG_summary', 'n', sel=sel)
    ylab.append(f'{lab} ({n})')
axd.axvline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axd.set_yticks(range(len(rowsd))); axd.set_yticklabels(ylab)
axd.set_ylim(-0.6, len(rowsd) - 0.4)
axd.set_xlabel('Median r(T$_R$) − r(T$_G$)\n(positive: the genotype-independent\npart of T informs more)')
axd.legend(handles=[plt.Line2D([], [], marker='o', ls='', color=fs.CROP_EDGE['canola'], alpha=0.6, mew=0, ms=3.2, label='each compound (IPK)'),
                    plt.Line2D([], [], marker='D', ls='', mfc='#BDBDBD', mec='#555555', mew=1.0, ms=5.0, label='group median'),
                    plt.Line2D([], [], color='#555555', lw=1.2, label='95% interval')],
           loc='lower right', bbox_to_anchor=(1.02, 1.0), ncol=3, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.2)
fs.tidy(axd, 'x')
fs.letter(fig, 100.0, 69.0, 'd')

hs = [plt.Line2D([], [], marker='o', ls='', color=fs.CLASS_EDGE[k], alpha=0.75, mew=0, ms=3.6, label=l)
      for k, l in (('primary', 'Primary'), ('other specialised', 'Other specialised'), ('flavonoid', 'Flavonoids / phenylpropanoids'))]
hs.append(plt.Line2D([], [], color=INK, lw=1.8, label='median (a, c)'))
fig.legend(handles=hs, loc='lower left', bbox_to_anchor=(0.02, 1 - 76.0 / H_MM), ncol=4, handletextpad=0.2, columnspacing=1.2)


if __name__ == '__main__':
    fs.apply_line_floor(fig, fs.LINE_FLOOR)
    fs.check_fig(fig, 'Figure4')
    os.environ["FIG_PNG_DPI"] = "300"
    fs.save(fig, 'Figure4', outdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'))
