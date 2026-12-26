import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 13
H5 = sl.sd(N, 'S86_large_locus_vs_accuracy.'); CS = sl.sd(N, 'S87_locus_concentration'); ME = sl.sd(N, 'S88_rice210_mediation')
LD = sl.sd(N, 'S106_LD_decay'); PX = sl.sd(N, 'S107_proximity'); MX = sl.sd(N, 'S108_matrix')
H_MM = 170
fig = fs.newfig(H_MM)
Y1, H1 = 8.0, 34.0

# =====================================================================================  a
LAB = {'CUBIC_leaf': ('CUBIC leaf', 'maize'), 'CUBIC_kernel': ('CUBIC kernel', 'maize'), 'Rice210': ('Rice210', 'rice'),
       'AMP_kernel': ('AMP kernel', 'maize'), 'HZAU_leaf': ('HZAU leaf', 'rice'), 'HZAU_grain': ('HZAU grain', 'rice'), 'IPK_canola': ('IPK', 'canola')}
ax1 = fs.A(fig, 22.0, Y1, 32.0, H1)
ys = []
for i, r in enumerate(H5.itertuples()):
    y = len(H5) - 1 - i; sel = {'dataset': r.dataset}; lab, c = LAB[r.dataset]
    e = sl.rec(N, 'a', f'{r.dataset}: partial rho', float(r.H5a_partial_rho), 'S86_large_locus_vs_accuracy.', 'H5a_partial_rho', sel=sel)
    lo = sl.rec(N, 'a', f'{r.dataset}: 2.5%', float(r.H5a_ci_lo), 'S86_large_locus_vs_accuracy.', 'H5a_ci_lo', sel=sel)
    hi = sl.rec(N, 'a', f'{r.dataset}: 97.5%', float(r.H5a_ci_hi), 'S86_large_locus_vs_accuracy.', 'H5a_ci_hi', sel=sel)
    sl.forest(ax1, y, e, lo, hi, fs.CROP[c], fs.CROP_EDGE[c], s=26); ys.append(y)
sl.ref_v(ax1, 0)
ax1.set_yticks(ys); ax1.set_yticklabels([LAB[d][0] for d in H5.dataset]); ax1.set_ylim(-0.6, len(H5) - 0.4)
sl.crop_marks(ax1, ys, [LAB[d][1] for d in H5.dataset], 32.0)
ax1.set_xlabel('Partial ρ: largest-locus share\nvs R²$_G$, given h²'); fs.tidy(ax1, 'x')
fs.letter(fig, 0.0, 3.0, 'a')

# =====================================================================================  b
CL = {'HZAU_leaf': ('HZAU leaf', 'rice'), 'HZAU_grain': ('HZAU grain', 'rice'), 'Rice210_G': ('Rice210', 'rice'),
      'CUBIC_leaf_maize_G': ('CUBIC leaf', 'maize'), 'CUBIC_kernel_maize_G': ('CUBIC kernel', 'maize'), 'IPK_canola_G': ('IPK', 'canola')}
ax2 = fs.A(fig, 82.0, Y1, 34.0, H1)
for i, r in enumerate(CS.itertuples()):
    y = len(CS) - 1 - i; sel = {'dataset': r.dataset}; lab, c = CL[r.dataset]
    vals = []
    for col, mk in (('top1_share_median', 'o'), ('top5_share_median', 's'), ('top10_share_median', 'D')):
        v = sl.rec(N, 'b', f'{r.dataset}: {col}', float(getattr(r, col)), 'S87_locus_concentration', col, sel=sel); vals.append(v)
        ax2.scatter([v], [y], s=22, marker=mk, fc=fs.CROP[c], ec=fs.CROP_EDGE[c], lw=1.0, zorder=3)
    ax2.plot([vals[0], vals[2]], [y, y], color=fs.CROP_EDGE[c], lw=1.0, alpha=0.5, zorder=1)
ax2.set_yticks(range(len(CS))); ax2.set_yticklabels([CL[d][0] for d in CS.dataset][::-1]); ax2.tick_params(axis='y', length=0)
ax2.set_ylim(-0.6, len(CS) - 0.4); ax2.set_xlabel('Median share of the genomic signal'); fs.tidy(ax2, 'x')
sl.legend_points(ax2, [('top 1', '#BDBDBD', '#555555', 'o'), ('top 5', '#BDBDBD', '#555555', 's'), ('top 10', '#BDBDBD', '#555555', 'D')],
                 loc='lower left', bbox_to_anchor=(-0.05, 1.0), ncol=3, columnspacing=0.8)
fs.letter(fig, 60.0, 3.0, 'b')

# =====================================================================================  c: Rice210 mediation (published bin map; 10 records)
ax3 = fs.A(fig, 140.0, Y1, 37.0, H1)
recs = sorted(ME.record.unique())
nrec = sl.rec(N, 'c', 'trait-locus records', len(recs), 'S88_rice210_mediation', 'record', how='nunique',
              text=f'Trait–locus record ({len(recs)} metabolites)', fmt='.0f')
nmet = sl.rec(N, 'c', 'metabolites', int(ME.mcode.nunique()), 'S88_rice210_mediation', 'mcode', how='nunique',
              text=f'Trait–locus record ({int(ME.mcode.nunique())} metabolites)', fmt='.0f')
for i, rc in enumerate(recs):
    for sg in (False, True):
        sel = {'record': rc, 'sig': sg}; g = fs.select(ME, sel)
        if len(g) == 0:
            continue
        v = sl.rec(N, 'c', f'record {rc} (indirect effect excludes 0 = {sg}): proportion mediated', g.proportion_mediated.values,
                   'S88_rice210_mediation', 'proportion_mediated', sel=sel, how='array')
        xj = i + np.array([fs.jitter('S13c', rc, p_, k_, w=0.24) for p_, k_ in zip(g.probe, range(len(g)))])
        if sg:
            ax3.scatter(xj, v, s=16, fc=fs.CROP['rice'], ec=fs.CROP_EDGE['rice'], lw=1.0, zorder=5)
        else:
            sl.dense(ax3, xj, v, fs.CROP_EDGE['rice'], s=5, alpha=0.45)
    md = sl.rec(N, 'c', f'record {rc}: median', float(np.median(fs.select(ME, {'record': rc}).proportion_mediated)), 'S88_rice210_mediation',
                'proportion_mediated', sel={'record': rc}, how='median')
    ax3.plot([i - 0.34, i + 0.34], [md, md], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
sl.ref_h(ax3, 0)
ax3.set_xticks(range(len(recs))); ax3.set_xticklabels([str(int(r_)) for r_ in recs]); ax3.set_xlim(-0.6, len(recs) - 0.4)
ax3.set_xlabel(f'Trait–locus record ({nmet} metabolites)'); ax3.set_ylabel('Proportion mediated'); fs.tidy(ax3, 'y')
nsig = sl.rec(N, 'c', 'pairs whose indirect-effect interval excludes 0', int(ME.sig.astype(bool).sum()), 'S88_rice210_mediation', 'sig',
              how='count_true', text=f'indirect effect ≠ 0 ({int(ME.sig.astype(bool).sum())} of {len(ME)} pairs)', fmt='.0f')
npair = sl.rec(N, 'c', 'locus-probe pairs', int(len(ME)), 'S88_rice210_mediation', 'proportion_mediated', how='count',
               text=f'indirect effect ≠ 0 ({nsig} of {len(ME)} pairs)', fmt='.0f')
sl.legend_points(ax3, [(f'indirect effect ≠ 0 ({nsig} of {npair} pairs)', fs.CROP['rice'], fs.CROP_EDGE['rice'], 'o')], loc='lower left',
                 bbox_to_anchor=(-0.05, 1.0))
fs.letter(fig, 122.0, 3.0, 'c')

# =====================================================================================  d: LD decay
Y2, H2 = 62.0, 37.0
ax4 = fs.A(fig, 16.0, Y2, 52.0, H2)
STY = [('HZAU indica (299)', 'HZAU indica', sl.RICE_SUB['indica'], sl.RICE_SUB_EDGE['indica'], '-', 'o'),
       ('HZAU japonica (156)', 'HZAU japonica', sl.RICE_SUB['japonica'], sl.RICE_SUB_EDGE['japonica'], '-', 'o'),
       ('CUBIC 1428 (grid SNPs)', 'Maize CUBIC', fs.CROP['maize'], fs.CROP_EDGE['maize'], '-', 'o'),
       ('Rice210 RIL (bins; Yu et al. 2011 bin map, IRGSP-1.0)', 'Rice210 RIL (bins)', sl.RICE_SUB['Rice210'], sl.RICE_SUB_EDGE['Rice210'], (0, (3, 1.6)), 's')]
hs = []
for key, lab, fc, ec, ls, mk in STY:
    sel = {'dataset': key}; g = fs.select(LD, sel).sort_values('d_mid_kb')
    x = sl.rec(N, 'd', f'{lab}: distance', g.d_mid_kb.values, 'S106_LD_decay', 'd_mid_kb', sel=sel, how='sorted_by:d_mid_kb')
    y = sl.rec(N, 'd', f'{lab}: mean r2', g.mean_r2.values, 'S106_LD_decay', 'mean_r2', sel=sel, how='sorted_by:d_mid_kb')
    ax4.plot(x, y, ls=ls, color=ec, lw=1.2, zorder=2)
    ax4.scatter(x, y, s=12, marker=mk, fc=fc, ec=ec, lw=1.0, zorder=3)
    hs.append(plt.Line2D([], [], color=ec, ls=ls, lw=1.2, marker=mk, mfc=fc, mec=ec, ms=3.4, label=lab))
ax4.axvline(200, color=fs.REF, lw=1.0, ls=(0, (1, 1.6)), zorder=1.2)
hs.append(plt.Line2D([], [], color=fs.REF, lw=1.0, ls=(0, (1, 1.6)), label='200-kb window'))
ax4.set_xscale('log'); ax4.set_xlim(2, 30000); ax4.set_ylim(0, 1.12); ax4.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax4.set_xticks([10, 100, 1000, 10000]); ax4.set_xticklabels(['10', '100', '1,000', '10,000']); ax4.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax4.set_xlabel('Distance between markers (kb)'); ax4.set_ylabel('Mean r² between marker pairs'); fs.tidy(ax4, 'y')
ax4.legend(handles=hs, loc='upper left', bbox_to_anchor=(0.0, 1.03), handlelength=2.0, labelspacing=0.2, handletextpad=0.4, borderaxespad=0.0)
fs.letter(fig, 0.0, Y2 - 5.0, 'd')

# =====================================================================================  e: locus-enzyme proximity
ax5 = fs.A(fig, 124.0, Y2, 38.0, H2)
n = len(PX); yy = np.arange(n)[::-1]; labs = []
for y, (_, r) in zip(yy, PX.iterrows()):
    sel = {'row_label': r.row_label}
    q1 = sl.rec(N, 'e', f'{r.row_label}: null 2.5%', float(r.null_q025), 'S107_proximity', 'null_q025', sel=sel)
    q2 = sl.rec(N, 'e', f'{r.row_label}: null 97.5%', float(r.null_q975), 'S107_proximity', 'null_q975', sel=sel)
    nm = sl.rec(N, 'e', f'{r.row_label}: null mean', float(r.null_mean), 'S107_proximity', 'null_mean', sel=sel)
    ob = sl.rec(N, 'e', f'{r.row_label}: observed share', float(r.obs_cluster_hit), 'S107_proximity', 'obs_cluster_hit', sel=sel)
    pv = sl.rec(N, 'e', f'{r.row_label}: p (genome shift)', float(r.p_cluster_shift), 'S107_proximity', 'p_cluster_shift', sel=sel)
    t = f'{int(r.n_cluster_hit)}/{int(r.n_clusters)}'
    sl.rec(N, 'e', f'{r.row_label}: hits', int(r.n_cluster_hit), 'S107_proximity', 'n_cluster_hit', sel=sel, text=t, fmt='.0f')
    sl.rec(N, 'e', f'{r.row_label}: locus clusters', int(r.n_clusters), 'S107_proximity', 'n_clusters', sel=sel, text=t, fmt='.0f')
    ax5.plot([q1, q2], [y, y], color='#E3E3E3', lw=4.0, solid_capstyle='butt', zorder=1)
    ax5.plot([nm, nm], [y - 0.3, y + 0.3], color='#6E6E6E', lw=1.0, zorder=2)
    sig = pv < 0.05
    ax5.scatter([ob], [y], s=24, fc=fs.CROP['rice'] if sig else 'white', ec=fs.CROP_EDGE['rice'], lw=1.0, zorder=3)
    ax5.text(1.04, y, t, transform=ax5.get_yaxis_transform(), ha='left', va='center', fontsize=T)
    labs.append(r.row_label + (' (1 Mb)' if int(r.window_kb) == 1000 else ''))
ax5.set_yticks(yy); ax5.set_yticklabels(labs); ax5.tick_params(axis='y', length=0)
ax5.set_ylim(-0.6, n - 0.4); ax5.set_xlim(-0.02, 1.0)
ax5.set_xlabel('Share of locus clusters with the\ncompound’s own enzyme nearby'); fs.tidy(ax5, 'x')
ax5.text(1.04, n - 0.3, 'hits', transform=ax5.get_yaxis_transform(), ha='left', va='bottom', fontsize=T, fontweight='bold')
hs = [plt.Line2D([], [], marker='o', ls='', mfc=fs.CROP['rice'], mec=fs.CROP_EDGE['rice'], mew=1.0, ms=4.6, label='observed, P < 0.05'),
      plt.Line2D([], [], marker='o', ls='', mfc='white', mec=fs.CROP_EDGE['rice'], mew=1.0, ms=4.6, label='observed, P ≥ 0.05'),
      plt.Line2D([], [], color='#E3E3E3', lw=4.0, label='genome-shift null (95% range; tick, mean)')]
ax5.legend(handles=hs, loc='lower left', bbox_to_anchor=(-1.25, 1.06), ncol=3, handletextpad=0.4, columnspacing=1.0, labelspacing=0.25,
           handlelength=1.5, borderaxespad=0.2)
fs.letter(fig, 74.0, Y2 - 5.0, 'e')

# =====================================================================================  f: conditions matrix
Y3 = 116.0
axm = fs.canvas(fig, 0.0, Y3, 180.0, 53.0)
ROWS = list(dict.fromkeys(MX.row)); COLS = list(dict.fromkeys(MX.column))
HDR = {'Signal assigned to genes': 'Signal assigned to genes', 'Segregating large-effect enzyme alleles': 'Segregating large-effect\nenzyme alleles',
       'Named, pathway-mapped metabolites': 'Named, pathway-mapped\nmetabolites',
       'Enzyme concentration of the signal (fourth rule)': 'Enzyme concentration of\nthe signal (fourth pattern)'}
X0, CW, GX, RH, GY = 31.0, 36.0, 1.0, 4.8, 0.35
PADX = 1.2


def wrap(txt, width_mm, size=T):
    words, lines, cur = txt.split(), [], ''
    for w in words:
        t = (cur + ' ' + w).strip()
        if fs.text_mm(axm, t, size)[0] <= width_mm or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    lines.append(cur)
    return '\n'.join(lines)


top = 53.0 - 11.0
for j, cn in enumerate(COLS):
    axm.text(X0 + j * (CW + GX) + CW / 2, top + 0.8, HDR[cn], ha='center', va='bottom', fontsize=S, fontweight='bold', linespacing=1.0)
for i, rn in enumerate(ROWS):
    y = top - (i + 1) * (RH + GY)
    axm.text(X0 - 1.5, y + RH / 2, rn, ha='right', va='center', fontsize=S)
    for j, cn in enumerate(COLS):
        sel = {'row': rn, 'column': cn}; r = fs.select(MX, sel).iloc[0]
        cat = sl.rec(N, 'f', f'{rn} | {cn}: category', r.category, 'S108_matrix', 'category', sel=sel)
        txt = wrap(sl.display(str(r.cell_text)), CW - 2 * PADX)      # wording of v1.3f: supplib.DISPLAY_WORDING
        sl.rec(N, 'f', f'{rn} | {cn}: cell text', str(r.cell_text), 'S108_matrix', 'cell_text', sel=sel, text=txt,
               note='printed with supplib.DISPLAY_WORDING' if sl.display(str(r.cell_text)) != str(r.cell_text) else '')
        x = X0 + j * (CW + GX)
        axm.add_patch(Rectangle((x, y), CW, RH, fc=sl.MATRIX[cat], ec='none', zorder=1))
        axm.text(x + CW / 2, y + RH / 2, txt, ha='center', va='center', fontsize=T, linespacing=1.0, zorder=2)
ky = 53.0 - 3.2
kx = X0
for cat in ('yes', 'partial', 'no', 'untested'):
    axm.add_patch(Rectangle((kx, ky), 4.0, 2.6, fc=sl.MATRIX[cat], ec=fs.edge(sl.MATRIX[cat]) if cat != 'untested' else '#9A9A9A', lw=1.0, zorder=1))
    axm.text(kx + 5.2, ky + 1.3, sl.MATRIX_LAB[cat], ha='left', va='center', fontsize=T)
    kx += 5.2 + fs.text_mm(axm, sl.MATRIX_LAB[cat], T)[0] + 6.0
fs.letter(fig, 0.0, Y3 - 1.0, 'f')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure13')
