import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 10
SM = sl.sd(N, 'S71_small_panels_summary')
H_MM = 97
fig = fs.newfig(H_MM)
DS = [('CUBIC_leaf', 'Maize CUBIC leaf', 'maize'), ('WiDiv', 'Maize WiDiv', 'maize'), ('Rice210', 'Rice Rice210', 'rice'),
      ('IPK', 'Canola IPK', 'canola'), ('Canola_RIPR', 'Canola RIPR leaf', 'canola')]
SP = [('random', 'Random split'), ('genetic', 'Relatedness-based split')]
SER = [('permet', 0.93), ('shared', 1.0), ('random', 1.075)]
XS = [18.0, 49.0, 80.0, 111.0, 146.0]; W, Hh = 28.0, 30.0; YS = [21.0, 56.0]
for i, (sp, splab) in enumerate(SP):
    for j, (ds, dlab, crop) in enumerate(DS):
        ax = fs.A(fig, XS[j], YS[i], W, Hh)
        sl.ref_h(ax, 1.0); ax.axhline(0.9, color=fs.REF, lw=1.0, ls=(0, (1, 1.6)), zorder=1.2)
        for pn, off in SER:
            sel = {'dataset': ds, 'split': sp, 'panel': pn}
            g = fs.select(SM, sel).sort_values('k')
            k = sl.rec(N, 'ab'[i], f'{ds} {sp} {pn}: genes', g.k.values.astype(float), 'S71_small_panels_summary', 'k', sel=sel, how='sorted_by:k')
            v = sl.rec(N, 'ab'[i], f'{ds} {sp} {pn}: ratio r', g.ratio_r.values, 'S71_small_panels_summary', 'ratio_r', sel=sel, how='sorted_by:k')
            lo = sl.rec(N, 'ab'[i], f'{ds} {sp} {pn}: ratio 2.5%', g.ratio_r_ci_lo.values, 'S71_small_panels_summary', 'ratio_r_ci_lo', sel=sel, how='sorted_by:k')
            hi = sl.rec(N, 'ab'[i], f'{ds} {sp} {pn}: ratio 97.5%', g.ratio_r_ci_hi.values, 'S71_small_panels_summary', 'ratio_r_ci_hi', sel=sel, how='sorted_by:k')
            x = k * off; ec = sl.PANELTYPE_EDGE[pn]
            ax.vlines(x, lo, hi, color=ec, lw=1.0, zorder=2 if pn != 'random' else 1.5)
            ax.plot(x, v, color=ec, lw=1.2, zorder=3 if pn != 'random' else 2)
            ax.scatter(x, v, s=11, marker=sl.PANELTYPE_MK[pn], fc=sl.PANELTYPE[pn], ec=ec, lw=1.0, zorder=4 if pn != 'random' else 3)
        ax.set_xscale('log'); ax.set_xlim(17, 3000); ax.set_xticks([25, 100, 500, 2000])
        ax.set_xticklabels(['25', '100', '500', '2,000'] if i == 1 else []); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        if j < 4:
            ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])
            if j > 0:
                ax.set_yticklabels([])
        else:
            ax.set_ylim(0, 3.3); ax.set_yticks([0, 1, 2, 3])
        fs.tidy(ax, 'y')
        if i == 0:
            nm = sl.rec(N, 'a', f'{ds}: metabolites', int(fs.select(SM, {'dataset': ds}).n_metabolites.iloc[0]), 'S71_small_panels_summary',
                        'n_metabolites', sel={'dataset': ds}, how='unique', text=f'{int(fs.select(SM, {"dataset": ds}).n_metabolites.iloc[0])} metabolites',
                        fmt='.0f')
            sl.crop_band(ax, 0.0, 1.0, crop, text=dlab, y=1.13, h=0.13, axes_coords=True)
            ax.text(0.5, 1.03, f'{nm} metabolites', transform=ax.transAxes, ha='center', va='bottom', fontsize=T)
        if j == 0:
            ax.text(0.04, 0.05, splab, transform=ax.transAxes, ha='left', va='bottom', fontsize=S, fontweight='bold')
fig.text(5.0 / 180, 1 - (YS[0] + YS[1] + Hh) / 2 / H_MM, 'Median r relative to the full transcriptome', rotation=90, ha='center', va='center', fontsize=B)
fig.text((XS[0] + XS[-1] + W) / 2 / 180, 1 - (YS[1] + Hh + 8.5) / H_MM, 'Genes in the panel (log scale)', ha='center', va='center', fontsize=B)
hs = [plt.Line2D([], [], color=sl.PANELTYPE_EDGE[p], marker=sl.PANELTYPE_MK[p], mfc=sl.PANELTYPE[p], mec=sl.PANELTYPE_EDGE[p], ms=3.8, lw=1.2,
                 label=sl.PANELTYPE_LAB[p]) for p, _ in SER]
hs += [plt.Line2D([], [], color=fs.REF, lw=1.0, ls=(0, (3, 2)), label='full transcriptome (ratio 1)'),
       plt.Line2D([], [], color=fs.REF, lw=1.0, ls=(0, (1, 1.6)), label='90% of the full transcriptome')]
fig.legend(handles=hs, loc='upper left', bbox_to_anchor=(XS[0] / 180, 1 - 1.0 / H_MM), ncol=3, handlelength=1.8,
           columnspacing=1.4, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.3)
fs.letter(fig, 0.0, YS[0] - 1.0, 'a'); fs.letter(fig, 0.0, YS[1] - 1.0, 'b')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure10')
