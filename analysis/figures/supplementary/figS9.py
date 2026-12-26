import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 9
LC = sl.sd(N, 'S78_IPK_learning_curve'); IP = sl.sd(N, 'S79_IPK_random_vs_relatednes')
H_MM = 62
fig = fs.newfig(H_MM)
x = np.arange(len(LC)); xl = [str(int(n)) for n in LC.n[:-1]] + ['all']
sl.rec(N, 'a', 'training lines (tick labels except the last)', LC.n.values[:-1].astype(float), 'S78_IPK_learning_curve', 'n', how='array_head_but_last',
       note='last row = all lines, labelled "all"')

# =====================================================================================  a
axa = fs.A(fig, 15.0, 10.0, 58.0, 38.0)
for lay, mk, ls in (('G', 'o', '-'), ('T', 's', '-'), ('GT', 'D', (0, (3, 1.6)))):
    yv = sl.rec(N, 'a', f'{lay}: mean of median R2', LC['mean_median_R2_' + lay].values, 'S78_IPK_learning_curve', 'mean_median_R2_' + lay, how='array')
    if lay != 'GT':
        lo = sl.rec(N, 'a', f'{lay}: range low', LC[f'range_median_R2_{lay}_lo'].values, 'S78_IPK_learning_curve', f'range_median_R2_{lay}_lo', how='array')
        hi = sl.rec(N, 'a', f'{lay}: range high', LC[f'range_median_R2_{lay}_hi'].values, 'S78_IPK_learning_curve', f'range_median_R2_{lay}_hi', how='array')
        axa.fill_between(x, lo, hi, color=fs.LAYER[lay], alpha=0.45, lw=0, zorder=1)
    axa.plot(x, yv, ls=ls, color=fs.LAYER_EDGE[lay], lw=1.2, zorder=3)
    axa.scatter(x, yv, s=14, marker=mk, fc=fs.LAYER[lay], ec=fs.LAYER_EDGE[lay], lw=1.0, zorder=4)
axa.set_xticks(x); axa.set_xticklabels(xl); axa.set_xlabel('Training lines (IPK, 5-fold)'); axa.set_ylabel('Median R² over metabolites')
fs.tidy(axa, 'y')
sl.legend_points(axa, [(fs.LAYER_LAB[l], fs.LAYER[l], fs.LAYER_EDGE[l], m) for l, m in (('G', 'o'), ('T', 's'), ('GT', 'D'))], loc='upper left',
                 labelspacing=0.3)
fs.letter(fig, 0.0, 4.0, 'a')

# =====================================================================================  b
axb = fs.A(fig, 92.0, 10.0, 34.0, 38.0)
for k, lay in enumerate(['G', 'T', 'GT']):
    for sch, off, key in (('random', 0.17, 'random'), ('genetic', -0.17, 'relatedness')):
        sel = {'scheme': sch, 'layer': lay}; r = fs.select(IP, sel).iloc[0]
        e = sl.rec(N, 'b', f'{lay} {sch}: median R2', float(r.median_R2), 'S79_IPK_random_vs_relatednes', 'median_R2', sel=sel)
        lo = sl.rec(N, 'b', f'{lay} {sch}: 2.5%', float(r.ci_lo), 'S79_IPK_random_vs_relatednes', 'ci_lo', sel=sel)
        hi = sl.rec(N, 'b', f'{lay} {sch}: 97.5%', float(r.ci_hi), 'S79_IPK_random_vs_relatednes', 'ci_hi', sel=sel)
        sl.forest(axb, 2 - k + off, e, lo, hi, fs.SPLIT[key], fs.SPLIT_EDGE[key], s=26)
axb.set_yticks([2, 1, 0]); axb.set_yticklabels([fs.LAYER_LAB[l] for l in ['G', 'T', 'GT']]); axb.tick_params(axis='y', length=0)
axb.set_ylim(-0.6, 2.6); axb.set_xlim(-0.02, 0.3); axb.set_xlabel('Median R² (IPK)'); fs.tidy(axb, 'x')
sl.legend_points(axb, [('random split', fs.SPLIT['random'], fs.SPLIT_EDGE['random'], 'o'),
                       ('relatedness-based split', fs.SPLIT['relatedness'], fs.SPLIT_EDGE['relatedness'], 'o')],
                 loc='lower left', bbox_to_anchor=(-0.25, 1.0), ncol=2, columnspacing=0.8)
fs.letter(fig, 80.0, 4.0, 'b')

# =====================================================================================  c
axc = fs.A(fig, 145.0, 10.0, 32.0, 38.0)
p = sl.rec(N, 'c', 'T - G', LC.T_minus_G_point.values, 'S78_IPK_learning_curve', 'T_minus_G_point', how='array')
lo = sl.rec(N, 'c', 'T - G 2.5%', LC.T_minus_G_ci_lo.values, 'S78_IPK_learning_curve', 'T_minus_G_ci_lo', how='array')
hi = sl.rec(N, 'c', 'T - G 97.5%', LC.T_minus_G_ci_hi.values, 'S78_IPK_learning_curve', 'T_minus_G_ci_hi', how='array')
axc.fill_between(x, lo, hi, color=fs.LAYER['T'], alpha=0.45, lw=0, zorder=1)
axc.plot(x, p, color=fs.LAYER_EDGE['T'], lw=1.2, zorder=3)
axc.scatter(x, p, s=14, marker='s', fc=fs.LAYER['T'], ec=fs.LAYER_EDGE['T'], lw=1.0, zorder=4)
sl.ref_h(axc, 0)
axc.set_xticks(x); axc.set_xticklabels(xl, rotation=0); axc.set_xlabel('Training lines'); axc.set_ylabel('Median R²: T − G')
fs.tidy(axc, 'y')
fs.letter(fig, 131.0, 4.0, 'c')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure9')
