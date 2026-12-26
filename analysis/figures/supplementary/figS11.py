import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 11
JR = sl.sd(N, 'S80_rice_KEGG_pathway_vs_ran'); CM = sl.sd(N, 'S81_class_matched_associatio'); KW = sl.sd(N, 'S82_two_kernel_weights')
H_MM = 66
fig = fs.newfig(H_MM)

# =====================================================================================  a
axa = fs.A(fig, 16.0, 9.0, 30.0, 44.0)
for hit in (False, True):
    sel = {'exceeds_random_q95': hit}; g = fs.select(JR, sel)
    v = sl.rec(N, 'a', f'Delta (above q95 = {hit})', g.Delta_c.values, 'S80_rice_KEGG_pathway_vs_ran', 'Delta_c', sel=sel, how='array')
    xj = np.array([fs.jitter('S11a', c_, w=0.26) for c_ in g.compound_id])
    axa.scatter(xj, v, s=16, fc=fs.CROP['rice'] if hit else 'white', ec=fs.CROP_EDGE['rice'], lw=1.0, zorder=3 if hit else 2)
md = float(np.median(JR.Delta_c)); n = len(JR)
t1 = f'Rice210, {n} KEGG compounds'; t2 = f'median {sl.fmt(md, ".4f")}'
sl.rec(N, 'a', 'median Delta', md, 'S80_rice_KEGG_pathway_vs_ran', 'Delta_c', how='median', text=t2, fmt='.4f')
sl.rec(N, 'a', 'compounds', n, 'S80_rice_KEGG_pathway_vs_ran', 'Delta_c', how='count', text=t1, fmt='.0f')
nh = sl.rec(N, 'a', 'compounds above the random 95th percentile', int(JR.exceeds_random_q95.astype(bool).sum()), 'S80_rice_KEGG_pathway_vs_ran',
            'exceeds_random_q95', how='count_true')
axa.plot([-0.4, 0.4], [md, md], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
sl.ref_h(axa, 0); axa.set_xlim(-0.6, 0.6); axa.set_xticks([])
axa.set_ylabel('Pathway R² − median random R²'); axa.set_xlabel(f'{t1}\n{t2}', fontsize=T)
fs.tidy(axa, 'y')
sl.legend_points(axa, [('above random 95th percentile', fs.CROP['rice'], fs.CROP_EDGE['rice'], 'o'),
                       ('within random range', 'white', fs.CROP_EDGE['rice'], 'o')], loc='lower left', bbox_to_anchor=(-0.35, 1.0), labelspacing=0.25)
fs.letter(fig, 0.0, 3.0, 'a')

# =====================================================================================  b
axb = fs.A(fig, 88.0, 9.0, 38.0, 44.0)
GR = [('rice_Rice210_leaf', 'Rice210 leaf', 'rice'), ('maize_CUBIC_leaf_order_adjusted', 'CUBIC leaf, order-adjusted', 'maize')]
y = 0; yt, yl = [], []
for an, lab, crop in GR:
    sel = {'analysis': an}; g = fs.select(CM, sel)
    db = sl.rec(N, 'b', f'{an}: D_bal', float(g.D_bal.iloc[0]), 'S81_class_matched_associatio', 'D_bal', sel=sel, how='unique',
                text=f'{lab} (D_bal = {sl.fmt(float(g.D_bal.iloc[0]), ".4f")})', fmt='.4f')
    sl.row_band(axb, y, f'{lab} ($D_{{bal}}$ = {sl.fmt(db, ".4f")})', crop=crop, x0_mm=36.0, ax_w_mm=38.0); y -= 1
    for _, r in g.iterrows():
        s2 = {'analysis': an, 'cls': r.cls}
        v = sl.rec(N, 'b', f'{an} {r.cls}: matched - other', float(r.diag_minus_row), 'S81_class_matched_associatio', 'diag_minus_row', sel=s2)
        nn = sl.rec(N, 'b', f'{an} {r.cls}: metabolites', int(r.n), 'S81_class_matched_associatio', 'n', sel=s2,
                    text=f"{r.cls.replace('_', ' ')} (n = {int(r.n)})", fmt='.0f')
        axb.barh(y, v, height=0.62, color=fs.CROP[crop], ec=fs.CROP_EDGE[crop], lw=1.0, zorder=2)
        yt.append(y); yl.append(f"{r.cls.replace('_', ' ')} (n = {nn})"); y -= 1
sl.ref_v(axb, 0)
axb.set_yticks(yt); axb.set_yticklabels(yl); axb.tick_params(axis='y', length=0); axb.set_ylim(y + 0.5, 0.5)
axb.set_xlabel('Matched − other-class signal (ΔR²),\ncompound-specific pathway sets'); fs.tidy(axb, 'x')
axb.spines['left'].set_visible(False)
fs.letter(fig, 50.0, 3.0, 'b')

# =====================================================================================  c
axc = fs.A(fig, 150.0, 9.0, 27.0, 44.0)
for i, (st, crop) in enumerate((('Rice210', 'rice'), ('CUBIC leaf', 'maize'))):
    sel = {'set': st}; g = fs.select(KW, sel)
    w = sl.rec(N, 'c', f'{st}: mean weight of the pathway kernel', g.w_mean.values, 'S82_two_kernel_weights', 'w_mean', sel=sel, how='array')
    xj = i + np.array([fs.jitter('S11c', st, t_, w=0.22) for t_ in g.target])
    axc.scatter(xj, w, s=14, fc=fs.CROP[crop], ec=fs.CROP_EDGE[crop], lw=1.0, zorder=3)
    m_ = sl.rec(N, 'c', f'{st}: median', float(np.median(w)), 'S82_two_kernel_weights', 'w_mean', sel=sel, how='median')
    axc.plot([i - 0.32, i + 0.32], [m_, m_], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
    sl.rec(N, 'c', f'{st}: compounds', int(len(g)), 'S82_two_kernel_weights', 'w_mean', sel=sel, how='count', text=f'{st}\n({len(g)})', fmt='.0f')
axc.set_xticks([0, 1]); axc.set_xticklabels([f'Rice210\n({int((KW.set == "Rice210").sum())})', f'CUBIC leaf\n({int((KW.set == "CUBIC leaf").sum())})'],
                                            linespacing=1.0)
axc.set_xlim(-0.6, 1.6); axc.set_ylim(-0.03, 0.7); axc.set_ylabel('Mean weight of the\npathway kernel'); fs.tidy(axc, 'y')
fs.letter(fig, 134.0, 3.0, 'c')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure11')
