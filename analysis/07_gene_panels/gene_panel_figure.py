"""gene_panel_figure.py -- accuracy retained versus panel size (one small panel per dataset; selected versus random)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figure_style import apply_figure_style
import sys, numpy as np, pandas as pd, matplotlib as mpl
import matplotlib.pyplot as plt
SRC, DEST = sys.argv[1], sys.argv[2]
apply_figure_style(sizes=(7, 6.5, 6))
S = pd.read_csv(f'{SRC}/gene_panels_summary.csv')
DS = [('CUBIC_leaf', 'Maize CUBIC leaf'), ('WiDiv', 'Maize WiDiv'), ('Rice210', 'Rice Rice210'), ('IPK', 'Canola IPK'), ('Canola_RIPR', 'Canola RIPR leaf')]
SP = [('random', 'Random split'), ('genetic', 'Relatedness-based split')]
SER = [('permet', 'Selected, one panel per metabolite', '#0072B2', 'o', 0.93), ('shared', 'Selected, one shared panel', '#E69F00', 's', 1.0),
       ('random', 'Random genes (mean of 20 draws)', '#8C8C8C', 'D', 1.075)]
fig = plt.figure(figsize=(7.09, 3.75))
gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.22, 1], left=0.075, right=0.995, top=0.80, bottom=0.115, wspace=0.07, hspace=0.16)
axes = {}
for i, (sp, splab) in enumerate(SP):
    for j, (ds, dlab) in enumerate(DS):
        col = j if j < 4 else 5
        ax = fig.add_subplot(gs[i, col]); axes[i, j] = ax
        g = S[(S.dataset == ds) & (S.split == sp)]
        ax.axhline(1.0, color='#444444', lw=0.7, ls='--', zorder=1)
        ax.axhline(0.9, color='#444444', lw=0.6, ls=':', zorder=1)
        for pn, lab, colr, mk, off in SER:
            gg = g[g.panel == pn].sort_values('k')
            x = gg.k.to_numpy() * off
            ax.errorbar(x, gg.ratio_r, yerr=[gg.ratio_r - gg.ratio_r_ci_lo, gg.ratio_r_ci_hi - gg.ratio_r], color=colr, marker=mk, ms=2.6,
                        lw=1.0 if pn != 'random' else 0.8, elinewidth=0.6, capsize=0, label=lab, zorder=3 if pn != 'random' else 2)
        ax.set_xscale('log'); ax.set_xlim(17, 3000)
        ax.set_xticks([25, 100, 500, 2000]); ax.set_xticklabels(['25', '100', '500', '2k'] if i == 1 else [])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        if j < 4:
            ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])
            if j > 0: ax.set_yticklabels([])
        else:
            ax.set_ylim(0, 3.3); ax.set_yticks([0, 1, 2, 3])
        if i == 0:
            n = int(g.n_metabolites.iloc[0])
            ax.set_title(f'{dlab}\n{n} metabolites', loc='left')
        if j == 0:
            ax.text(0.04, 0.05, splab, transform=ax.transAxes, ha='left', va='bottom', fontsize=6.5, color='#333333')
fig.supylabel('Median accuracy r relative to the full transcriptome', x=0.008, fontsize=7)
fig.supxlabel('Genes in the panel', y=0.012, fontsize=7)
h, l = axes[0, 0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h += [Line2D([], [], color='#444444', lw=0.7, ls='--'), Line2D([], [], color='#444444', lw=0.6, ls=':')]
l += ['Full transcriptome (ratio 1.0)', '90% of the full transcriptome']
fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.07, 1.0), ncol=3, frameon=False, fontsize=6.5, handlelength=1.8, columnspacing=1.4)
fig.savefig(f'{DEST}/gene_panels_retention.png', dpi=300)
fig.savefig(f'{DEST}/gene_panels_retention.pdf')
