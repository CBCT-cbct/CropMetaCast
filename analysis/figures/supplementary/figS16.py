import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 16
CT = sl.sd(N, 'S97_canola_subgenome_contras'); SV = sl.sd(N, 'S98_canola_subgenome_varianc')
H_MM = 66
fig = fs.newfig(H_MM)
ROWS = [('IPK', 'G_reml', 'G: A + C kernels, REML weight'), ('IPK', 'G_cv', 'G: A + C kernels, inner-CV weight'), ('IPK', 'T_sep', 'T: A + C gene kernels'),
        ('RIPR', 'G_reml', 'G: A + C kernels, REML weight'), ('RIPR', 'G_cv', 'G: A + C kernels, inner-CV weight'), ('RIPR', 'T_sep', 'T: A + C gene kernels'),
        ('RIPR', 'T_sum', 'T: homoeolog pairs summed')]

# =====================================================================================  a
ax = fs.A(fig, 62.0, 12.0, 58.0, 44.0)
yl = []
for i, (ds, mo, lb) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    for sch, dy, key in (('random', 0.16, 'random'), ('genetic', -0.16, 'relatedness')):
        sel = {'dataset': ds, 'model': mo, 'scheme': sch}; r = fs.select(CT, sel).iloc[0]
        e = sl.rec(N, 'a', f'{ds} {mo} {sch}: median delta r', float(r.median_delta), 'S97_canola_subgenome_contras', 'median_delta', sel=sel)
        lo = sl.rec(N, 'a', f'{ds} {mo} {sch}: 2.5%', float(r.ci_lo), 'S97_canola_subgenome_contras', 'ci_lo', sel=sel)
        hi = sl.rec(N, 'a', f'{ds} {mo} {sch}: 97.5%', float(r.ci_hi), 'S97_canola_subgenome_contras', 'ci_hi', sel=sel)
        sl.forest(ax, y + dy, e, lo, hi, fs.SPLIT[key], fs.SPLIT_EDGE[key], s=22)
    nm = sl.rec(N, 'a', f'{ds}: metabolites (label)', int(fs.select(CT, {'dataset': ds}).n_metabolites.iloc[0]), 'S97_canola_subgenome_contras',
                'n_metabolites', sel={'dataset': ds}, how='unique')
    lab = f'{ds} ({nm}), {lb}'
    sl.rec(N, 'a', f'{ds} {mo}: row label', nm, 'S97_canola_subgenome_contras', 'n_metabolites', sel={'dataset': ds}, how='unique', text=lab, fmt='.0f')
    yl.append(lab)
sl.ref_v(ax, 0)
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels(yl[::-1]); ax.tick_params(axis='y', length=0); ax.set_ylim(-0.7, len(ROWS) - 0.3)
ax.set_xlabel('Median per-metabolite Δ Pearson r vs one kernel'); fs.tidy(ax, 'x')
sl.legend_points(ax, [('random split', fs.SPLIT['random'], fs.SPLIT_EDGE['random'], 'o'),
                      ('relatedness-based split', fs.SPLIT['relatedness'], fs.SPLIT_EDGE['relatedness'], 'o')],
                 loc='lower left', bbox_to_anchor=(-0.75, 1.0), ncol=2, columnspacing=1.0)
fs.letter(fig, 0.0, 4.0, 'a')

# =====================================================================================  b
ax2 = fs.A(fig, 142.0, 12.0, 35.0, 44.0)
for k, ds in enumerate(('IPK', 'RIPR')):
    sel = {'dataset': ds}; g = fs.select(SV, sel); g = g[g.h2 >= 0.05]
    v = sl.rec(N, 'b', f'{ds}: A share (h2 >= 0.05)', g.shareA.values, 'S98_canola_subgenome_varianc', 'shareA', sel=sel, how='array_where_ge:h2:0.05')
    xj = k + np.array([fs.jitter('S15b', ds, t_, w=0.22) for t_ in g.target])
    ax2.scatter(xj, v, s=10, fc=fs.CROP['canola'], ec=fs.CROP_EDGE['canola'], lw=1.0, zorder=3)
    md = sl.rec(N, 'b', f'{ds}: median A share', float(np.median(v)), 'S98_canola_subgenome_varianc', 'shareA', sel=sel, how='median_where_ge:h2:0.05')
    ax2.plot([k - 0.33, k + 0.33], [md, md], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
    w0 = sl.rec(N, 'b', f'{ds}: share expected from marker numbers', float(np.median(fs.select(SV, sel).shareA_markers)), 'S98_canola_subgenome_varianc',
                'shareA_markers', sel=sel, how='median', text=f'{float(np.median(fs.select(SV, sel).shareA_markers)):.2f}', fmt='.2f')
    ax2.plot([k - 0.42, k + 0.42], [w0, w0], color=fs.REF, lw=1.2, ls=(0, (3, 2)), zorder=4.5)
    ax2.text(k + 0.44, w0, f'{w0:.2f}', ha='left', va='center', fontsize=T)
    sl.rec(N, 'b', f'{ds}: metabolites with h2 >= 0.05', int(len(g)), 'S98_canola_subgenome_varianc', 'shareA', sel=sel, how='count_where_ge:h2:0.05',
           text=f'{ds}\n(n = {len(g)})', fmt='.0f')
ax2.set_xticks([0, 1]); ax2.set_xticklabels([f'{ds}\n(n = {int(((SV.dataset == ds) & (SV.h2 >= 0.05)).sum())})' for ds in ('IPK', 'RIPR')], linespacing=1.0)
ax2.set_xlim(-0.6, 1.75); ax2.set_ylim(-0.04, 1.06); ax2.set_ylabel('A-subgenome share of\ngenomic variance'); fs.tidy(ax2, 'y')
hs = [plt.Line2D([], [], color=INK, lw=1.8, label='median'), plt.Line2D([], [], color=fs.REF, lw=1.2, ls=(0, (3, 2)), label='marker share')]
ax2.legend(handles=hs, loc='lower left', bbox_to_anchor=(-0.05, 1.0), ncol=2, handlelength=1.6, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
fs.letter(fig, 126.0, 4.0, 'b')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure16')
