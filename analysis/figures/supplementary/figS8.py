import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK
import pandas as pd

N = 8
H2U = sl.sd(N, 'S110_h2_uniform_estimator'); SH = sl.sd(N, 'S75_T_heritable_share'); TD = sl.sd(N, 'S76_TR_minus_TG')
TM = sl.sd(N, 'S77_tissue_matching_gain_r.c'); T1 = sl.sd(N, 'S101_dataset_gain_vs_h2'); RB = sl.sd(N, 'S102_within_dataset_rho')
PM = sl.sd(N, 'S103_per_metabolite'); GH = sl.sd(N, 'S104_gene_h2_summary')
H_MM = 170
fig = fs.newfig(H_MM)
ROWS7 = [('CUBIC leaf', 'CUBIC leaf', 'CUBIC_leaf'), ('WiDiv', 'WiDiv', 'WiDiv'), ('AMP', 'AMP kernel', 'AMP_kernel'),
         ('Sweet corn', 'Sweet corn kernel', None), ('Rice210', 'Rice210', 'Rice210'), ('IPK', 'IPK', None), ('RIPR', 'RIPR', 'Canola_RIPR')]
DC = {'CUBIC leaf': 'maize', 'WiDiv': 'maize', 'AMP': 'maize', 'Sweet corn': 'maize', 'Rice210': 'rice', 'IPK': 'canola', 'RIPR': 'canola'}
Y7 = {k: len(ROWS7) - 1 - i for i, (k, _, _) in enumerate(ROWS7)}
YT, HT = 8.0, 36.0

# =====================================================================================  a: expression h2 (one estimator)
a1 = fs.A(fig, 25.0, YT, 30.0, HT)
for k, lab, _ in ROWS7:
    sel = {'dataset': k}; r = fs.select(H2U, sel).iloc[0]; c = DC[k]
    md = sl.rec(N, 'a', f'{k}: median h2', float(r.median_expression_h2), 'S110_h2_uniform_estimator', 'median_expression_h2', sel=sel)
    q1 = sl.rec(N, 'a', f'{k}: h2 q25', float(r.expression_h2_q25), 'S110_h2_uniform_estimator', 'expression_h2_q25', sel=sel)
    q3 = sl.rec(N, 'a', f'{k}: h2 q75', float(r.expression_h2_q75), 'S110_h2_uniform_estimator', 'expression_h2_q75', sel=sel)
    sl.forest(a1, Y7[k], md, q1, q3, fs.CROP[c], fs.CROP_EDGE[c])
a1.set_yticks([Y7[k] for k, _, _ in ROWS7]); a1.set_yticklabels([lab for _, lab, _ in ROWS7]); a1.set_ylim(-0.6, 6.6); a1.set_xlim(0, 1.05)
sl.crop_marks(a1, [Y7[k] for k, _, _ in ROWS7], [DC[k] for k, _, _ in ROWS7], 30.0)
a1.set_xlabel('Expression h²: median and\nquartiles across genes'); fs.tidy(a1, 'x')
fs.letter(fig, 0.0, 3.0, 'a')


def dotpanel(ax, df, keycol, panel, sheet, xl, ref, xlim=None):
    for k, lab, key in ROWS7:
        if key is None:
            continue
        sel = {keycol: key}; r = fs.select(df, sel).iloc[0]; c = DC[k]
        e = sl.rec(N, panel, f'{key}: estimate', float(r.estimate), sheet, 'estimate', sel=sel)
        lo = sl.rec(N, panel, f'{key}: 2.5%', float(r.ci_low), sheet, 'ci_low', sel=sel)
        hi = sl.rec(N, panel, f'{key}: 97.5%', float(r.ci_high), sheet, 'ci_high', sel=sel)
        sl.forest(ax, Y7[k], e, lo, hi, fs.CROP[c], fs.CROP_EDGE[c])
    sl.ref_v(ax, ref); ax.set_ylim(-0.6, 6.6); ax.set_yticks(range(7)); ax.set_yticklabels([]); ax.tick_params(axis='y', length=0)
    ax.set_xlabel(xl); fs.tidy(ax, 'x')
    if xlim:
        ax.set_xlim(*xlim)


b1 = fs.A(fig, 62.0, YT, 25.0, HT); dotpanel(b1, SH, 'dataset', 'b', 'S75_T_heritable_share', 'Heritable share of T\naccuracy (R²(T) ≥ 0.05)', 1.0)
fs.letter(fig, 58.0, 3.0, 'b')
c1 = fs.A(fig, 95.0, YT, 25.0, HT); dotpanel(c1, TD, 'dataset', 'c', 'S76_TR_minus_TG', 'Median R²(T$_R$) − R²(T$_G$)', 0.0)
fs.letter(fig, 91.0, 3.0, 'c')

# =====================================================================================  d: tissue matching (CUBIC)
d1 = fs.A(fig, 150.0, YT, 27.0, HT)
for gi, (grp, _) in enumerate((('same_tissue', ''), ('other_tissue', ''))):
    for ci, (cn, mk, open_) in enumerate((('T − G', 'o', False), ('G+T − G', 'D', True))):
        sel = {'tissue_group': grp, 'contrast': cn}; r = fs.select(TM, sel).iloc[0]
        y = 1 - gi + (0.17 if ci == 0 else -0.17)
        e = sl.rec(N, 'd', f'{grp} {cn}: median gain', float(r.median_gain_r), 'S77_tissue_matching_gain_r.c', 'median_gain_r', sel=sel)
        lo = sl.rec(N, 'd', f'{grp} {cn}: 2.5%', float(r.ci_lo), 'S77_tissue_matching_gain_r.c', 'ci_lo', sel=sel)
        hi = sl.rec(N, 'd', f'{grp} {cn}: 97.5%', float(r.ci_hi), 'S77_tissue_matching_gain_r.c', 'ci_hi', sel=sel)
        sl.forest(d1, y, e, lo, hi, fs.CROP['maize'], fs.CROP_EDGE['maize'], marker=mk, open_=open_, s=24)
sl.ref_v(d1, 0)
d1.set_yticks([1, 0]); d1.set_yticklabels(['Leaf T,\nleaf metabolites', 'Leaf T,\nkernel metabolites'], linespacing=1.0)
d1.tick_params(axis='y', length=0); d1.set_ylim(-0.6, 1.6); d1.set_xlabel('Median gain in r\n(CUBIC leaf lines)'); fs.tidy(d1, 'x')
sl.legend_points(d1, [('T − G', fs.CROP['maize'], fs.CROP_EDGE['maize'], 'o'), ('G+T − G', 'white', fs.CROP_EDGE['maize'], 'D')],
                 loc='lower left', bbox_to_anchor=(-0.05, 1.0), ncol=2, columnspacing=0.8)
fs.letter(fig, 124.0, 3.0, 'd')

# =====================================================================================  e: dataset gain vs expression h2
YM = 64.0
e1 = fs.A(fig, 16.0, YM, 72.0, 40.0)
OFF = {'CUBIC leaf': (0, -27, 'center'), 'WiDiv': (5, 1, 'left'), 'IPK': (5, 1, 'left'), 'Rice210': (-2, -15, 'center'),
       'RIPR': (-5, 1, 'right'), 'AMP': (5, -3, 'left'), 'Sweet corn': (5, 2, 'left')}
for _, r in T1.iterrows():
    d = r.dataset; sel = {'dataset': d}; c = DC[d]
    xh = sl.rec(N, 'e', f'{d}: median expression h2', float(fs.select(H2U, sel).median_expression_h2.iloc[0]), 'S110_h2_uniform_estimator',
                'median_expression_h2', sel=sel)
    gy = sl.rec(N, 'e', f'{d}: median gain', float(r.median_gain_GT_minus_G), 'S101_dataset_gain_vs_h2', 'median_gain_GT_minus_G', sel=sel)
    lo = sl.rec(N, 'e', f'{d}: gain 2.5%', float(r.gain_ci_lo), 'S101_dataset_gain_vs_h2', 'gain_ci_lo', sel=sel)
    hi = sl.rec(N, 'e', f'{d}: gain 97.5%', float(r.gain_ci_hi), 'S101_dataset_gain_vs_h2', 'gain_ci_hi', sel=sel)
    m = sl.rec(N, 'e', f'{d}: tissue and stage match', int(r.tissue_stage_match), 'S101_dataset_gain_vs_h2', 'tissue_stage_match', sel=sel)
    e1.plot([xh, xh], [lo, hi], color=fs.CROP_EDGE[c], lw=1.2, zorder=2)
    e1.scatter([xh], [gy], s=fs.MS['summary_large'], fc=fs.CROP[c] if m == 1 else 'white', ec=fs.CROP_EDGE[c], lw=1.0, zorder=3)
    dx, dy, ha = OFF[d]
    e1.annotate(d, (xh, gy), xytext=(dx, dy), textcoords='offset points', fontsize=T, ha=ha, va='center')
sl.ref_h(e1, 0); e1.set_xlim(0.1, 1.05); e1.set_ylim(-0.06, 0.16)
e1.set_xlabel('Median expression h² of all expressed genes'); e1.set_ylabel('Median gain in r (G+T − G)'); fs.tidy(e1, None)
sl.legend_points(e1, [('T from the metabolite tissue and stage', '#BDBDBD', '#555555', 'o'), ('T from another stage', 'white', '#555555', 'o')],
                 loc='upper right', labelspacing=0.3)
fs.letter(fig, 0.0, YM - 5.0, 'e')

# =====================================================================================  f: within-dataset rho
f1 = fs.A(fig, 124.0, YM, 53.0, 40.0)
ORD7 = ['CUBIC leaf', 'WiDiv', 'AMP', 'Sweet corn', 'Rice210', 'IPK', 'RIPR']
yy = np.arange(len(ORD7))[::-1]
for y, d in zip(yy, ORD7):
    sel = {'dataset': d}; r = fs.select(RB, sel).iloc[0]; c = DC[d]
    e = sl.rec(N, 'f', f'{d}: rho', float(r.spearman_rho), 'S102_within_dataset_rho', 'spearman_rho', sel=sel)
    lo = sl.rec(N, 'f', f'{d}: rho 2.5%', float(r.rho_ci_lo), 'S102_within_dataset_rho', 'rho_ci_lo', sel=sel)
    hi = sl.rec(N, 'f', f'{d}: rho 97.5%', float(r.rho_ci_hi), 'S102_within_dataset_rho', 'rho_ci_hi', sel=sel)
    pr = sl.rec(N, 'f', f'{d}: partial rho', float(r.partial_rho_given_h2M_rG), 'S102_within_dataset_rho', 'partial_rho_given_h2M_rG', sel=sel)
    sl.rec(N, 'f', f'{d}: metabolites (label)', int(r.n_metabolites), 'S102_within_dataset_rho', 'n_metabolites', sel=sel, text=f'{d} ({int(r.n_metabolites)})',
           fmt='.0f')
    sl.forest(f1, y, e, lo, hi, fs.CROP[c], fs.CROP_EDGE[c], s=24)
    f1.scatter([pr], [y], marker='D', s=20, fc='white', ec=fs.CROP_EDGE[c], lw=1.0, zorder=4)
sl.ref_v(f1, 0)
f1.set_yticks(yy); f1.set_yticklabels([f'{d} ({int(fs.select(RB, {"dataset": d}).n_metabolites.iloc[0])})' for d in ORD7]); f1.tick_params(axis='y', length=0)
f1.set_ylim(-0.6, len(ORD7) - 0.4); f1.set_xlim(-1, 1); f1.set_xlabel('Spearman ρ: gain against h² of the top-50 genes'); fs.tidy(f1, 'x')
sl.legend_points(f1, [('ρ (95% bootstrap interval)', '#BDBDBD', '#555555', 'o'), ('partial ρ given metabolite h² and r(G)', 'white', '#555555', 'D')],
                 loc='lower left', bbox_to_anchor=(-0.42, 1.0), ncol=2, columnspacing=0.8)
fs.letter(fig, 96.0, YM - 5.0, 'f')

# =====================================================================================  g: per-metabolite gain vs h2 of top-50 genes
YB = 127.0
g1 = fs.A(fig, 16.0, YB, 72.0, 33.0)
for key, d in (('Rice210', 'Rice210'), ('IPK', 'IPK'), ('CUBIC_leaf', 'CUBIC leaf')):
    sel = {'dataset': key}; g = fs.select(PM, sel); c = DC[d]
    x = sl.rec(N, 'g', f'{key}: h2 of top-50 genes', g.h2_top50.values, 'S103_per_metabolite', 'h2_top50', sel=sel, how='array')
    y = sl.rec(N, 'g', f'{key}: gain', g.gain.values, 'S103_per_metabolite', 'gain', sel=sel, how='array')
    sl.dense(g1, x, y, fs.CROP_EDGE[c], s=4, alpha=0.3)
    q = pd.qcut(g.h2_top50, 5); b = g.groupby(q, observed=True).agg(x=('h2_top50', 'median'), y=('gain', 'median'))
    bx = sl.rec(N, 'g', f'{key}: quintile medians of h2', b.x.values, 'S103_per_metabolite', 'h2_top50|h2_top50', sel=sel, how='qcut5_median')
    by = sl.rec(N, 'g', f'{key}: quintile medians of gain', b.y.values, 'S103_per_metabolite', 'h2_top50|gain', sel=sel, how='qcut5_median')
    g1.plot(bx, by, '-', color=fs.CROP_EDGE[c], lw=1.4, zorder=4)
    g1.scatter(bx, by, s=22, marker='s', fc=fs.CROP[c], ec=fs.CROP_EDGE[c], lw=1.0, zorder=5)
sl.ref_h(g1, 0); g1.set_ylim(-0.25, 0.62); g1.margins(x=0.04)
g1.set_xlabel('Expression h² of the metabolite’s top-50 genes'); g1.set_ylabel('Gain in r (G+T − G)'); fs.tidy(g1, None)
items = []
for key, d in (('Rice210', 'Rice210'), ('IPK', 'IPK'), ('CUBIC_leaf', 'CUBIC leaf')):
    n_ = sl.rec(N, 'g', f'{key}: metabolites (legend)', int((PM.dataset == key).sum()), 'S103_per_metabolite', 'gain', sel={'dataset': key},
                how='count', text=f'{d} ({int((PM.dataset == key).sum())} metabolites)', fmt='.0f')
    items.append((f'{d} ({n_} metabolites)', fs.CROP[DC[d]], fs.CROP_EDGE[DC[d]], 's'))
sl.legend_points(g1, items + [('quintile medians (squares)', '#BDBDBD', '#555555', 's')], loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=2,
                 labelspacing=0.25, columnspacing=0.8)
fs.letter(fig, 0.0, YB - 9.0, 'g')

# =====================================================================================  h: share of genes h2 > 0.9 and < 0.5
h1 = fs.A(fig, 136.0, YB, 41.0, 33.0)
HR = [('CUBIC leaf', 'all expressed genes', 'CUBIC leaf'), ('WiDiv', 'all expressed genes', 'WiDiv'), ('AMP', 'all expressed genes', 'AMP kernel'),
      ('Sweet corn', 'all expressed genes', 'Sweet corn kernel'), ('Rice210', 'all expressed genes', 'Rice210'), ('IPK', 'all expressed genes', 'IPK'),
      ('RIPR', 'all expressed genes', 'RIPR, all genes'), ('RIPR', 'GSL core-structure genes', 'RIPR, core GSL genes'),
      ('RIPR', 'aliphatic GSL-specific genes', 'RIPR, aliphatic GSL genes'), ('RIPR', 'indolic GSL-specific genes', 'RIPR, indolic GSL genes')]
yy = np.arange(len(HR))[::-1]
for y, (d, gs, lab) in zip(yy, HR):
    sel = {'dataset': d, 'gene_set': gs}; r = fs.select(GH, sel).iloc[0]; c = DC[d]
    hi_ = sl.rec(N, 'h', f'{lab}: share h2 > 0.9', float(r.share_h2_gt_0p9), 'S104_gene_h2_summary', 'share_h2_gt_0p9', sel=sel)
    lo_ = sl.rec(N, 'h', f'{lab}: share h2 < 0.5', float(r.share_h2_lt_0p5), 'S104_gene_h2_summary', 'share_h2_lt_0p5', sel=sel)
    h1.plot([lo_, hi_], [y, y], color=fs.CROP_EDGE[c], lw=1.0, alpha=0.5, zorder=1)
    h1.scatter([hi_], [y], s=24, fc=fs.CROP[c], ec=fs.CROP_EDGE[c], lw=1.0, zorder=3)
    h1.scatter([lo_], [y], s=22, marker='s', fc='white', ec=fs.CROP_EDGE[c], lw=1.0, zorder=3)
h1.set_yticks(yy); h1.set_yticklabels([r[2] for r in HR]); h1.tick_params(axis='y', length=0)
h1.set_ylim(-0.6, len(HR) - 0.4); h1.set_xlim(-0.03, 1.05); h1.set_xlabel('Share of genes'); fs.tidy(h1, 'x')
sl.legend_points(h1, [('h² > 0.9', '#BDBDBD', '#555555', 'o'), ('h² < 0.5', 'white', '#555555', 's')], loc='lower left',
                 bbox_to_anchor=(-0.05, 1.0), ncol=2, columnspacing=0.8)
fs.letter(fig, 96.0, YB - 9.0, 'h')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure8')
