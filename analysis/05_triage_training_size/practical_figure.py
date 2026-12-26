# -*- coding: utf-8 -*-
"""practical_figure.py -- two-panel figure from pv_out/practical_triage.csv and pv_out/practical_training_size_curves.csv.
Uses apply_figure_style and panel_letter from figure_style.py (same folder)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figure_style import apply_figure_style, panel_letter
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
apply_figure_style(sizes=(7.5, 6.5, 6))
TRI = pd.read_csv('pv_out/practical_triage.csv'); LCS = pd.read_csv('pv_out/practical_training_size_curves.csv')
GROUPS = [('Held-out lines', [('Flagleaf_WW', 'Rice flag leaf, well-watered'), ('Flagleaf_WL', 'Rice flag leaf, water-limited'), ('Flagleaf_WLminusWW', 'Rice flag leaf, response')]),
          ('Independent populations', [('Matsuda175', 'Rice, Matsuda 2015'), ('Katz_GM', 'Arabidopsis, Katz 2021'), ('G282_tip', 'Maize Goodman, leaf tip'),
                                       ('G282_base', 'Maize Goodman, leaf base'), ('G282_kernel_GM', 'Maize Goodman, kernel')]),
          ('Training datasets', [('CUBIC_leaf', 'Maize CUBIC leaf'), ('CUBIC_kernel', 'Maize CUBIC kernel'), ('WiDiv', 'Maize WiDiv leaf'), ('AMP_kernel', 'Maize AMP kernel'),
                                 ('Rice210', 'Rice RIL (Rice210) leaf'), ('HZAU_leaf', 'Rice HZAU leaf'), ('HZAU_grain', 'Rice HZAU grain'), ('IPK', 'Canola IPK seedling')])]
e = TRI[(TRI.block == 'enrichment') & (TRI.r_threshold == 0.3) & (TRI.selection == 'top25%')].set_index('dataset')
fig = plt.figure(figsize=(7.09, 4.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], left=0.225, right=0.985, top=0.80, bottom=0.11, wspace=0.26)
ax = fig.add_subplot(gs[0]); bx = fig.add_subplot(gs[1])
C_TOP, C_ALL, C_BOT = '#1a1a1a', '#777777', '#a8a8a8'
y = 0; yt, yl, heads = [], [], []
for gname, items in GROUPS:
    heads.append((y - 0.75, gname)); y += 0.25
    for ds, lab in items:
        r = e.loc[ds]
        ax.plot([r.share_bottom_half, r.share_selected], [y, y], color='#d0d0d0', lw=1.2, zorder=1, solid_capstyle='round')
        ax.scatter(r.share_bottom_half, y, s=20, facecolor='white', edgecolor=C_BOT, lw=1.0, zorder=3)
        ax.scatter(r.share_all, y, s=38, marker='|', color=C_ALL, lw=1.3, zorder=4)
        ax.scatter(r.share_selected, y, s=22, color=C_TOP, zorder=5)
        yt.append(y); yl.append('%s (%s)' % (lab, ('%.1fk' % (r.n_metabolites / 1000) if r.n_metabolites >= 1000 else '%d' % r.n_metabolites)))
        y += 1
    y += 0.9
ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(y - 1.4, -1.3)
for yy, gname in heads:
    ax.text(-0.02, yy, gname, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=6.5, fontweight='bold', color='#333333')
ax.set_xlim(-0.04, 1.04); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(['0', '25', '50', '75', '100'])
ax.set_xlabel('Metabolites predicted with r ≥ 0.3 (%)')
ax.tick_params(axis='y', length=0)
h = [Line2D([], [], marker='o', ls='', color=C_TOP, ms=4.5, label='top 25% by expectation'),
     Line2D([], [], marker='|', ls='', color=C_ALL, ms=7, mew=1.3, label='all metabolites'),
     Line2D([], [], marker='o', ls='', mfc='white', mec=C_BOT, ms=4.5, label='bottom half')]
ax.legend(handles=h, loc='lower left', bbox_to_anchor=(-0.66, 1.02), ncol=3, fontsize=6.5, handletextpad=0.2, columnspacing=1.0, borderaxespad=0)
fig.text(0.035, 0.955, 'Ranking by the expectation enriches for predictable\nmetabolites in 15 of 16 datasets', ha='left', va='top', fontsize=7.5)
panel_letter(ax, 'a', dx=-0.705, dy=1.19)

cur = LCS[(LCS.row_type == 'curve') & (LCS.split == 'random') & LCS.source.str.startswith('new')]
SER = [('CUBIC_kernel', 'G', 'all', 'Maize CUBIC kernel', '#8c564b'), ('CUBIC_leaf', 'G', 'all', 'Maize CUBIC leaf', '#2a9d8f'), ('CUBIC_leaf', 'T', 'all', None, '#2a9d8f'),
       ('Rice210', 'G', 'model panel', 'Rice RIL (Rice210) leaf', '#e08a00'), ('Rice210', 'T', 'model panel', None, '#e08a00'),
       ('HZAU_leaf', 'G', 'model panel', 'Rice HZAU leaf', '#7b5ea7'), ('IPK', 'G', 'model panel', 'Canola IPK seedling', '#1b6ca8'), ('IPK', 'T', 'model panel', None, '#1b6ca8')]
fl = LCS[(LCS.row_type == 'gain_flexible') & (LCS.target_set == 'model panel')].set_index(['dataset', 'layer'])
db = LCS[(LCS.row_type == 'gain_doubling') & (LCS.split == 'random') & LCS.source.str.startswith('new') & (LCS.frac == 1.0)].set_index(['dataset', 'layer', 'target_set'])
dbl, flx = [], []
for ds, layer, tset, lab, col in SER:
    d = cur[(cur.dataset == ds) & (cur.layer == layer) & (cur.target_set == tset)].sort_values('frac')
    bx.plot(d.n_train, d.median_r, color=col, lw=1.3, ls='-' if layer == 'G' else (0, (3, 1.5)), marker='o' if layer == 'G' else 's', ms=3.2, zorder=3)
    dbl.append(db.loc[(ds, layer, tset)].gain_diff_of_medians)
    if (ds, layer) in fl.index:
        g = float(fl.loc[(ds, layer)].gain_diff_of_medians); flx.append(g)
        bx.scatter(d.n_train.iloc[-1] * 1.09, d.median_r.iloc[-1] + g, marker='D', s=17, facecolor='white', edgecolor=col, lw=0.9, zorder=4)
bx.set_xscale('log'); bx.set_xticks([50, 100, 200, 400, 800]); bx.set_xticklabels(['50', '100', '200', '400', '800']); bx.minorticks_off()
bx.set_xlim(36, 1400); bx.set_ylim(0.12, 0.74)
bx.set_xlabel('Training lines'); bx.set_ylabel('Median prediction accuracy (r)')
hd = [Line2D([], [], color=c, lw=1.6, label=l) for _, _, _, l, c in SER if l]
hs = [Line2D([], [], color='#444444', lw=1.2, marker='o', ms=3.2, label='genotype, linear'), Line2D([], [], color='#444444', lw=1.2, ls=(0, (3, 1.5)), marker='s', ms=3.2, label='transcriptome, linear'),
      Line2D([], [], marker='D', ls='', mfc='white', mec='#444444', ms=4, label='best flexible model, all lines')]
l1 = bx.legend(handles=hd, loc='lower right', bbox_to_anchor=(1.0, 0.0), fontsize=6.5, handlelength=1.2, labelspacing=0.25, borderaxespad=0.2)
bx.add_artist(l1)
bx.legend(handles=hs, loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=1, fontsize=6.5, handlelength=2.2, labelspacing=0.25, borderaxespad=0.2)
fig.text(0.603, 0.955, ('Doubling the lines adds %.2f to %.2f to median r;\nthe best flexible model adds %.3f to +%.3f' % (min(dbl), max(dbl), min(flx), max(flx))).replace('-', '\u2212'), ha='left', va='top', fontsize=7.5)
panel_letter(bx, 'b', dx=-0.235, dy=1.19)
fig.savefig('pv_out/practical_figure.png', dpi=300); fig.savefig('pv_out/practical_figure.pdf')
