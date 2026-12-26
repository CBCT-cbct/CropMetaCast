"""Reproduce the article figure from the corresponding Source Data tables."""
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
FIG = 5
B, S, T = fs.SIZES
P = fs.sd(5, 'S51_pathway_vs_random')
PS = fs.sd(5, 'S52_pathway_vs_random_summary')
PB = fs.sd(5, 'S52b_canola_class_summary')
SG = fs.sd(5, 'S53_kernel_segments_random')
KG = fs.sd(5, 'S54_known_gene_positions_kernel')
MG = fs.sd(5, 'S54b_ZmMGL_candidate_row')
CN = fs.sd(5, 'S55_RIPR_glucosinolate_accuracy')
EP = fs.sd(5, 'S56_enzyme_product_checks')
RL = fs.sd(5, 'S57_rice_flavone_loci')
INK = '#2E2E2E'
H_MM = 170
fig = fs.newfig(H_MM)

# =====================================================================================  a: pathway genes vs random gene sets
axa = fs.A(fig, 44.0, 8.0, 92.0, 19.5)
sets = [('canola_RIPR_glucosinolates', None, 'Canola RIPR glucosinolates', 'canola', ('S52_pathway_vs_random_summary', 'set', 'canola_RIPR_glucosinolates')),
        ('canola_RIPR_glucosinolates', 'aliphatic', 'aliphatic', 'canola', ('S52b_canola_class_summary', 'scope', 'aliphatic')),
        ('canola_RIPR_glucosinolates', 'indolic', 'indolic', 'canola', ('S52b_canola_class_summary', 'scope', 'indolic')),
        ('maize_CUBIC_leaf', None, 'Maize CUBIC leaf compounds', 'maize', ('S52_pathway_vs_random_summary', 'set', 'maize_CUBIC_leaf')),
        ('rice_Rice210', None, 'Rice Rice210 compounds', 'rice', ('S52_pathway_vs_random_summary', 'set', 'rice_Rice210'))]
XV = 1.03          # value column, axes fraction
for i, (k, cls, lab, c, (sheet, keycol, key)) in enumerate(sets):
    y = len(sets) - 1 - i
    sel = {'set': k} if cls is None else {'set': k, 'class_': cls}
    g = fs.select(P, sel)
    ex = fs.rec(FIG, 'a', f'{lab}: excess R2', g.excess.values, 'S51_pathway_vs_random', 'excess', sel=sel, how='array')
    hit = fs.rec(FIG, 'a', f'{lab}: above random 95th percentile', g.exceeds_q95.values, 'S51_pathway_vs_random', 'exceeds_q95', sel=sel, how='array')
    yj = y + np.array([fs.jitter(k, cls, q, w=0.25) for q in g.compound])
    axa.scatter(ex[hit.astype(bool)], yj[hit.astype(bool)], s=fs.MS['point'], fc=fs.CROP[c], ec=fs.CROP_EDGE[c], lw=1.0, zorder=3)
    axa.scatter(ex[~hit.astype(bool)], yj[~hit.astype(bool)], s=fs.MS['point'], fc='white', ec=fs.CROP_EDGE[c], lw=1.0, zorder=3)
    src = PS if sheet.startswith('S52_') else PB
    dl = fs.rec(FIG, 'a', f'{lab}: median excess', float(src[src[keycol] == key].delta.iloc[0]), sheet, 'delta', sel={keycol: key},
                text=fs.fmt_num(float(src[src[keycol] == key].delta.iloc[0]), '+.3f'), fmt='+.3f')
    pv = fs.rec(FIG, 'a', f'{lab}: p', float(src[src[keycol] == key].p.iloc[0]), sheet, 'p', sel={keycol: key},
                text=format(float(src[src[keycol] == key].p.iloc[0]), '.3f'), fmt='.3f')
    n = fs.rec(FIG, 'a', f'{lab}: n', int(len(g)), 'S51_pathway_vs_random', 'excess', sel=sel, how='count')
    axa.plot([dl, dl], [y - 0.36, y + 0.36], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
    for xx, txt in ((XV, str(n)), (XV + 0.10, fs.fmt_num(dl, '+.3f')), (XV + 0.24, format(pv, '.3f'))):
        axa.text(xx, y, txt, transform=axa.get_yaxis_transform(), ha='left', va='center', fontsize=T)
for xx, txt in ((XV, 'n'), (XV + 0.10, 'median'), (XV + 0.24, 'p')):
    axa.text(xx, len(sets) - 0.35, txt, transform=axa.get_yaxis_transform(), ha='left', va='bottom', fontsize=T, fontweight='bold')
axa.axvline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axa.set_yticks(range(len(sets) - 1, -1, -1))
axa.set_yticklabels([s_[2] if s_[1] is None else '   ' + s_[2] for s_ in sets])
for t_, s_ in zip(axa.get_yticklabels(), sets):
    if s_[1] is None:
        t_.set_fontweight('bold')
axa.set_ylim(-0.6, len(sets) - 0.4)
axa.set_xlabel('Excess R² of pathway genes over random gene sets of equal size')
fs.tidy(axa, 'x')
hs = [plt.Line2D([], [], marker='o', ls='', mfc='#BDBDBD', mec='#555555', mew=1.0, ms=4.6, label='above random 95th percentile'),
      plt.Line2D([], [], marker='o', ls='', mfc='white', mec='#555555', mew=1.0, ms=4.6, label='within random range'),
      plt.Line2D([], [], color=INK, lw=1.8, label='median (value column)')]
axa.legend(handles=hs, loc='lower left', bbox_to_anchor=(-0.25, 1.0), ncol=3, handletextpad=0.2, columnspacing=1.0)
fs.letter(fig, 0.0, 1.5, 'a')

# =====================================================================================  b: maize kernel segments
ch_len = SG.groupby('chrom').v5_end.max()
chroms = sorted(ch_len.index)
off = {c: float(ch_len.loc[[x for x in chroms if x < c]].sum()) for c in chroms}
fs.flag(FIG, 'b', '"genome segments of about 10 Mb" (axis label)',
        'design value, not in the source data; S53 segment lengths have median 10.76 Mb (rounds to 11), so the number is left out')
mg_chrom = int(str(MG.chrom.iloc[0]).replace('chr', ''))
tracks = [('Raffinose', 'Raffinose', ('S54_known_gene_positions_kernel', 'aga1'), 'ZmAGA1'),
          ('log2(Oleic/Linoleic)', 'log2(oleic / linoleic)', ('S54_known_gene_positions_kernel', 'fad1'), 'fad1 (FAD2)'),
          ('Methionine', 'Methionine', ('S54b_ZmMGL_candidate_row', None), 'ZmMGL')]
TINTS = [fs.lch(90, 12, fs.to_lch(fs.CROP['maize'])[2]), fs.lch(80, 18, fs.to_lch(fs.CROP['maize'])[2])]
tops = [42.0, 49.5, 57.0]; axs = []
for (tgt, lab, (gsheet, sym), gname), top in zip(tracks, tops):
    ax = fs.A(fig, 20.0, top, 158.0, 7.0); axs.append(ax)
    g = SG[SG.target == tgt].copy()
    mid = ((g.v5_start + g.v5_end) / 2 + g.chrom.map(off)) / 1e6
    loss = fs.rec(FIG, 'b', f'{tgt}: R2 lost per segment', g.loss.values, 'S53_kernel_segments_random', 'loss', sel={'target': tgt}, how='array')
    flg = fs.rec(FIG, 'b', f'{tgt}: segment flags', g.flag.astype(bool).values, 'S53_kernel_segments_random', 'flag', sel={'target': tgt}, how='array')
    ax.bar(mid[~flg], loss[~flg], width=7, color=[TINTS[int(c) % 2] for c in g.chrom[~flg]], lw=0)
    ax.bar(mid[flg], loss[flg], width=9, color=fs.CROP_EDGE['maize'], lw=0, zorder=3)
    ax.axhline(0, color=fs.REF, lw=1.0)
    if sym is not None:
        kr = KG[KG.symbol == sym].iloc[0]
        gc = fs.rec(FIG, 'b', f'{sym}: chromosome', int(kr.chrom), gsheet, 'chrom', sel={'symbol': sym})
        gp = fs.rec(FIG, 'b', f'{sym}: position', float(kr.v5_pos), gsheet, 'v5_pos', sel={'symbol': sym})
    else:
        gc = fs.rec(FIG, 'b', 'ZmMGL: chromosome', mg_chrom, 'S54b_ZmMGL_candidate_row', 'chrom', how='chr_int')
        gp = fs.rec(FIG, 'b', 'ZmMGL: position', float(MG.start.iloc[0]), 'S54b_ZmMGL_candidate_row', 'start')
    gx = (gp + off[gc]) / 1e6
    ymax = max(0.026, float(g.loss.max()) * 1.3)
    ax.set_ylim(-0.003, ymax); ax.set_xlim(0, float(ch_len.sum()) / 1e6)
    ytip = float(loss[flg].max()) if flg.any() else float(loss.max())
    ax.annotate(gname, xy=(gx, ytip), xytext=(gx + (330 if gname == 'ZmMGL' else 230), ymax * (0.40 if gname == 'ZmMGL' else 0.78)),
                fontsize=T, fontstyle='italic', va='center', arrowprops=dict(arrowstyle='-', lw=1.0, color=INK, shrinkA=1, shrinkB=1))
    r2 = fs.rec(FIG, 'b', f'{tgt}: R2 of the full model', float(g.R2_full.iloc[0]), 'S53_kernel_segments_random', 'R2_full',
                sel={'target': tgt}, how='first', text=format(float(g.R2_full.iloc[0]), '.2f'), fmt='.2f')
    ax.text(0.005, 0.97, f'{lab}   R² = {r2:.2f}', transform=ax.transAxes, fontsize=T, va='top', fontweight='bold')
    ax.set_yticks([0, 0.02])
    if top != tops[-1]:
        ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
ctr = [(off[c] + ch_len.loc[c] / 2) / 1e6 for c in chroms]
axs[-1].set_xticks(ctr); axs[-1].set_xticklabels([str(c) for c in chroms])
axs[-1].set_xlabel('Maize chromosome (bars: genome segments)')
hs = [mpl.patches.Patch(fc=fs.CROP_EDGE['maize'], ec='none', label='segment passes all three criteria'),
      mpl.patches.Patch(fc=TINTS[1], ec='none', label='other segments (alternate chromosomes shaded)')]
axs[0].legend(handles=hs, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, handlelength=1.0, handleheight=0.8, columnspacing=1.0)
fig.text(9.0 / 180, 1 - (tops[1] + 3.5) / H_MM, 'R² lost', rotation=90, ha='center', va='center', fontsize=T)
fs.letter(fig, 0.0, 37.0, 'b')

# =====================================================================================  c: canola RIPR accuracy per glucosinolate
axc = fs.A(fig, 50.0, 82.0, 38.0, 33.6)
cn = CN.sort_values('random_r').reset_index(drop=True)
for i, r in cn.iterrows():
    sel = {'target': r.target}
    v = fs.rec(FIG, 'c', f'{r.target}: r', float(r.random_r), 'S55_RIPR_glucosinolate_accuracy', 'random_r', sel=sel)
    cls = fs.rec(FIG, 'c', f'{r.target}: class', r.class_, 'S55_RIPR_glucosinolate_accuracy', 'class_', sel=sel)
    hit = fs.rec(FIG, 'c', f'{r.target}: above random 95th pct', bool(r.exceeds_q95), 'S55_RIPR_glucosinolate_accuracy', 'exceeds_q95', sel=sel)
    axc.plot([0, v], [i, i], color=fs.GLS_EDGE[cls], lw=1.0, zorder=1)
    axc.scatter([v], [i], s=fs.MS['summary'], color=fs.GLS[cls], ec=INK if hit else fs.GLS_EDGE[cls], lw=2.0 if hit else 1.0, zorder=3)
axc.axvline(0, color=fs.REF, lw=1.0, zorder=0)
axc.set_yticks(range(len(cn))); axc.set_yticklabels(cn.target)
axc.set_xlim(-0.17, 0.7); axc.set_ylim(-0.7, len(cn) - 0.3)
axc.set_xlabel('Prediction accuracy\n(Pearson r, RIPR leaf)')
fs.tidy(axc, 'x')
hs = [plt.Line2D([], [], marker='o', ls='', color=fs.GLS[k], mec=fs.GLS_EDGE[k], mew=1.0, ms=5.2, label=k.capitalize())
      for k in ['aliphatic', 'indolic', 'aromatic']] + \
     [plt.Line2D([], [], marker='o', ls='', color='white', mec=INK, mew=2.0, ms=5.2, label='pathway genes > random 95th pct')]
axc.legend(handles=hs, loc='lower left', bbox_to_anchor=(-0.95, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8, labelspacing=0.3)
fs.letter(fig, 0.0, 74.0, 'c')

# =====================================================================================  d: enzyme-product direction
axd = fs.A(fig, 128.0, 82.0, 48.0, 33.6)
n = len(EP)
for i, (_, r) in enumerate(EP.iterrows()):
    y = n - 1 - i; sel = {'pair': r.pair, 'gene': r.gene}
    v = fs.rec(FIG, 'd', f'{r.gene} ({r.pair}): rank difference', float(r.observed_rank_diff), 'S56_enzyme_product_checks', 'observed_rank_diff', sel=sel)
    sig = fs.rec(FIG, 'd', f'{r.gene} ({r.pair}): BH q < 0.05', bool(r.sig_q05), 'S56_enzyme_product_checks', 'sig_q05', sel=sel)
    axd.plot([0, v], [y, y], color=fs.CROP_EDGE['canola'], lw=1.0, zorder=1)
    axd.scatter([v], [y], s=fs.MS['summary'], fc=fs.CROP['canola'] if sig else 'white', ec=fs.CROP_EDGE['canola'], lw=1.0, zorder=3)
axd.set_yticks(range(n)); axd.set_yticklabels(list(EP.gene)[::-1], fontstyle='italic')
axd.axvline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axd.set_xlim(-3.5, 7.5); axd.set_ylim(-0.7, n - 0.3)
axd.set_xlabel('Rank difference of within-fold |r|\n(expected − other compounds)')
fs.tidy(axd, 'x')
hs = [plt.Line2D([], [], marker='o', ls='', mfc=fs.CROP['canola'], mec=fs.CROP_EDGE['canola'], mew=1.0, ms=5.2, label='q < 0.05'),
      plt.Line2D([], [], marker='o', ls='', mfc='white', mec=fs.CROP_EDGE['canola'], mew=1.0, ms=5.2, label='q ≥ 0.05')]
axd.legend(handles=hs, loc='lower left', bbox_to_anchor=(-0.05, 1.0), ncol=2, handletextpad=0.1, columnspacing=0.8)
fs.letter(fig, 104.0, 74.0, 'd')

# =====================================================================================  e: rice flavone glycosides
names = RL.drop_duplicates('metabolite_id').sort_values('rank')
nm = fs.rec(FIG, 'e', 'number of metabolites shown', int(len(names)), 'S57_rice_flavone_loci', 'metabolite_id', how='nunique')
ymap = {m: nm - 1 - i for i, m in enumerate(names.metabolite_id)}
YE = 137.5
axe0 = fs.A(fig, 66.0, YE, 24.0, 24.0)


def shortn(s, k=60):
    s = ' '.join(s.split()); return s if len(s) <= k else s[:k - 1] + '…'


for _, r in names.iterrows():
    y = ymap[r.metabolite_id]
    v = fs.rec(FIG, 'e', f'{r.metabolite_id}: r (production)', float(r.r_production), 'S57_rice_flavone_loci', 'r_production',
               sel={'metabolite_id': r.metabolite_id}, how='first')
    fs.rec(FIG, 'e', f'{r.metabolite_id}: name', r['name'], 'S57_rice_flavone_loci', 'name', sel={'metabolite_id': r.metabolite_id},
           how='first', text=shortn(r['name']))
    axe0.plot([0.4, v], [y, y], color=fs.CROP_EDGE['rice'], lw=1.0, zorder=1)
    axe0.scatter([v], [y], s=fs.MS['point'], color=fs.CROP['rice'], ec=fs.CROP_EDGE['rice'], lw=1.0, zorder=3)
fs.flag(FIG, 'e', 'open symbol for Cichorioside B', 'the current figure singles out one compound by name; no source-data column marks it, so it is drawn like the others')
axe0.set_yticks([ymap[m] for m in names.metabolite_id]); axe0.set_yticklabels([shortn(s) for s in names['name']])
axe0.set_xlim(0.4, 1.0); axe0.set_ylim(-0.7, nm - 0.3); axe0.set_xlabel('Accuracy (Pearson r)')
fs.tidy(axe0, 'x')
chs = sorted(RL.chrom.unique())
cmap = fs.seq_cmap('blue')
lo_s = np.floor(RL.lead_share.min() * 20) / 20; hi_s = np.ceil(RL.lead_share.max() * 20) / 20
norm = mpl.colors.Normalize(lo_s, hi_s)
xx = 97.0; wch = (178.0 - xx) / len(chs)
for k, c in enumerate(chs):
    ax = fs.A(fig, xx + k * wch, YE, wch - 1.0, 24.0); g = RL[RL.chrom == c]
    pos = fs.rec(FIG, 'e', f'{c}: lead marker positions', g.lead_pos.values, 'S57_rice_flavone_loci', 'lead_pos', sel={'chrom': c}, how='array')
    shr = fs.rec(FIG, 'e', f'{c}: lead marker variance share', g.lead_share.values, 'S57_rice_flavone_loci', 'lead_share', sel={'chrom': c}, how='array')
    ax.scatter(pos / 1e6, g.metabolite_id.map(ymap), s=fs.MS['point'], c=shr, cmap=cmap, norm=norm, ec=fs.CROP_EDGE['rice'], lw=1.0, zorder=3)
    ax.set_xlim(0, 45); ax.set_ylim(-0.7, nm - 0.3); ax.set_yticks([]); ax.set_xticks([0, 20, 40])
    ax.set_title(c.replace('chr0', 'chr ').replace('chr1', 'chr 1'), fontsize=T, pad=2, loc='center')
    for yv in range(nm):
        ax.axhline(yv, color=fs.GRID, lw=1.0, zorder=0)
    if k > 0:
        ax.spines['left'].set_visible(False)
    if k == len(chs) // 2:
        ax.set_xlabel('Position of lead marker (Mb)')
cax = fs.A(fig, xx, YE - 8.0, 26.0, 2.0)
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
cb.ax.tick_params(labelsize=T, length=2); cb.outline.set_linewidth(1.0)
fig.text((xx + 28.0) / 180, 1 - (YE - 7.0) / H_MM, 'Variance share of the lead marker (within-fold GWAS)', fontsize=T, va='center', ha='left')
fig.text(20.0 / 180, 1 - (YE - 6.0) / H_MM, f'The {nm} best-predicted named Rice210 metabolites', fontsize=S, fontweight='bold', ha='left', va='center')
fs.letter(fig, 0.0, YE - 9.0, 'e')


if __name__ == '__main__':
    fs.apply_line_floor(fig, fs.LINE_FLOOR)
    fs.check_fig(fig, 'Figure5')
    fs.save(fig, 'Figure5', outdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'))
