import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 12
CF = sl.sd(N, 'S83_glucosinolate_gene_compo'); SG = sl.sd(N, 'S84_glucosinolate_gene_compo'); RG = sl.sd(N, 'S85_regulator_controls')
H_MM = 134
fig = fs.newfig(H_MM)
COMP = list(CF.columns[1:])
assert list(SG.columns[1:]) == COMP and list(SG.gene_symbol) == list(CF.gene_symbol)
GENES = list(CF.gene_symbol)


def _key(i):
    return tuple(np.nan_to_num(CF.iloc[i, 1:].values.astype(float), nan=np.inf)) + tuple(np.nan_to_num(SG.iloc[i, 1:].values.astype(float), nan=-1.0))


# rows identical in every coefficient and every significance flag (two Arabidopsis names mapped to the same RIPR genes, e.g. CYP79F1 and
# CYP79F2) are drawn once, with a joint label; the check below verifies each member gene against the drawn row
GROUPS, _seen = [], {}
for i, g in enumerate(GENES):
    k = _key(i)
    if k in _seen:
        GROUPS[_seen[k]].append(g)
    else:
        _seen[k] = len(GROUPS); GROUPS.append([g])


def joint_label(gs):
    out = [gs[0]]
    for b in gs[1:]:
        pre = os.path.commonprefix([gs[0], b]); j = len(pre)
        while j > 0 and pre[j - 1].isalpha():
            j -= 1
        out.append(b[j:])
    return '/'.join(out)


ROWLAB = [joint_label(gs) for gs in GROUPS]
M = np.vstack([CF.loc[CF.gene_symbol == gs[0], COMP].values.astype(float)[0] for gs in GROUPS])
SIG = np.vstack([SG.loc[SG.gene_symbol == gs[0], COMP].values.astype(float)[0] for gs in GROUPS])
for lab, gs, mrow, srow in zip(ROWLAB, GROUPS, M, SIG):
    for g in gs:
        sl.rec(N, 'a', f'{lab}: mean ridge coefficients ({g})', mrow, 'S83_glucosinolate_gene_compo', '|'.join(COMP), sel={'gene_symbol': g}, how='row')
        sl.rec(N, 'a', f'{lab}: recovered under the bootstrap criterion ({g})', srow, 'S84_glucosinolate_gene_compo', '|'.join(COMP),
               sel={'gene_symbol': g}, how='row')
VMAX = float(np.nanpercentile(np.abs(CF[COMP].values.astype(float)), 98))
NOT_TESTED = '#DCDCDC'

# =====================================================================================  a
axa = fs.A(fig, 22.0, 6.0, 68.0, 104.0)
cm = fs.div_cmap()
axa.set_facecolor(NOT_TESTED)
im = axa.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=-VMAX, vmax=VMAX, aspect='auto', interpolation='nearest')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if SIG[i, j] == 1:
            axa.text(j, i + 0.18, '*', ha='center', va='center', fontsize=7)
axa.set_xticks(range(len(COMP))); axa.set_xticklabels(COMP, rotation=90, ha='center', va='top')
axa.set_yticks(range(len(ROWLAB))); axa.set_yticklabels(ROWLAB, fontstyle='italic')
for s_ in axa.spines.values():
    s_.set_visible(False)
axa.tick_params(length=0)
cax = fs.A(fig, 93.0, 6.0, 2.4, 26.0)
cb = fig.colorbar(im, cax=cax); cb.set_label('Mean standardised ridge\ncoefficient (outer training sets)', fontsize=T, linespacing=1.0); cb.ax.tick_params(labelsize=T, length=2, width=1.0)
cb.outline.set_linewidth(1.0)
cax.add_patch(Rectangle((0, -0.22), 1.0, 0.07, transform=cax.transAxes, fc=NOT_TESTED, ec='none', clip_on=False))
cax.text(1.6, -0.185, 'not tested', transform=cax.transAxes, ha='left', va='center', fontsize=T)
cax.text(0.5, -0.34, '*', transform=cax.transAxes, ha='center', va='center', fontsize=7)
cax.text(1.6, -0.33, 'recovered\n(bootstrap)', transform=cax.transAxes, ha='left', va='center', fontsize=T, linespacing=1.0)
fs.letter(fig, 0.0, 2.0, 'a')

# =====================================================================================  b
axb = fs.A(fig, 145.0, 6.0, 32.0, 66.0)
y = 0; yt, yl = [], []
for cls in ('aliphatic', 'indolic'):
    gsel = {'group': cls}; gg = fs.select(RG, gsel)
    regs = sl.rec(N, 'b', f'{cls}: regulator genes', gg.positive_control_genes.iloc[0], 'S85_regulator_controls', 'positive_control_genes', sel=gsel,
                  how='unique')
    northo = sl.rec(N, 'b', f'{cls}: RIPR orthologues of the regulators', int(gg.n_ripr_orthologs_in_E.iloc[0]), 'S85_regulator_controls',
                    'n_ripr_orthologs_in_E', sel=gsel, how='unique')
    head = f"{cls.capitalize()}: {', '.join(regs.split(';'))} ({northo} orthologues)"
    sl.rec(N, 'b', f'{cls}: header (orthologues)', northo, 'S85_regulator_controls', 'n_ripr_orthologs_in_E', sel=gsel, how='unique', text=head, fmt='.0f')
    sl.row_band(axb, y, head, crop='canola', x0_mm=30.0, ax_w_mm=32.0); y -= 1
    for r in gg.itertuples():
        sel = {'compound': r.compound}
        q95 = sl.rec(N, 'b', f'{r.compound}: random 95th percentile', float(r.random1000_q95_pct_abs_r), 'S85_regulator_controls', 'random1000_q95_pct_abs_r', sel=sel)
        v = sl.rec(N, 'b', f'{r.compound}: median percentile of the regulators', float(r.median_pct_abs_r), 'S85_regulator_controls', 'median_pct_abs_r', sel=sel)
        axb.plot([0, q95], [y, y], color='#E3E3E3', lw=4.0, solid_capstyle='butt', zorder=1)
        hit = v > q95
        axb.scatter([v], [y], s=26, fc=fs.GLS[cls] if hit else 'white', ec=fs.GLS_EDGE[cls] if hit else fs.GLS[cls], lw=1.2 if not hit else 1.0, zorder=3)
        yt.append(y); yl.append(r.compound); y -= 1
axb.set_yticks(yt); axb.set_yticklabels(yl); axb.tick_params(axis='y', length=0); axb.spines['left'].set_visible(False)
axb.set_xlim(0, 1.02); axb.set_ylim(y + 0.5, 0.5); axb.set_xlabel('Percentile of the regulator\northologues (by within-fold |r|)'); fs.tidy(axb, 'x')
hs = [plt.Line2D([], [], marker='o', ls='', mfc=fs.GLS['aliphatic'], mec=fs.GLS_EDGE['aliphatic'], mew=1.0, ms=4.8, label='aliphatic, above random 95th'),
      plt.Line2D([], [], marker='o', ls='', mfc='white', mec=fs.GLS['aliphatic'], mew=1.2, ms=4.8, label='aliphatic, within random range'),
      plt.Line2D([], [], marker='o', ls='', mfc='white', mec=fs.GLS['indolic'], mew=1.2, ms=4.8, label='indolic, within random range'),
      plt.Line2D([], [], color='#E3E3E3', lw=4.0, label='random gene sets, up to 95th')]
axb.legend(handles=hs, loc='upper left', bbox_to_anchor=(-0.95, -0.17), ncol=1, handletextpad=0.4, labelspacing=0.3, handlelength=1.5)
fs.letter(fig, 108.0, 2.0, 'b')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure12')
