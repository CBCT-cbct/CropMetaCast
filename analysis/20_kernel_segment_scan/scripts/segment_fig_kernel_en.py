"""Figure: kernel G decomposition, English labels (Arial); same data, layout and colours as segment_fig_kernel.py. Style from figure_style.py (same folder).
Reads out/kernel_segment_results.csv, out/kernel_chromosome_results.csv, out/kernel_known_genes_segments.csv;
writes figures/fig_segment_kernel.{png,pdf}."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from figure_style import apply_figure_style
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path

TGK = ['Sucrose', 'Raffinose', 'Oleic acid', 'Linoleic acid', 'Palmitic acid', 'log2(Oleic/Linoleic)', 'Lysine', 'Methionine', 'AA_index']
TGK_ZH = {'Sucrose': 'Sucrose', 'Raffinose': 'Raffinose', 'Oleic acid': 'Oleic acid', 'Linoleic acid': 'Linoleic acid', 'Palmitic acid': 'Palmitic acid',
          'log2(Oleic/Linoleic)': 'log$_2$(oleic/linoleic)', 'Lysine': 'Lysine', 'Methionine': 'Methionine', 'AA_index': 'AA index'}
GROUP_OF = {'Sucrose': ['sugar/starch', 'raffinose'], 'Raffinose': ['sugar/starch', 'raffinose'],
            'Oleic acid': ['oil/fatty acid'], 'Linoleic acid': ['oil/fatty acid'], 'Palmitic acid': ['oil/fatty acid'],
            'log2(Oleic/Linoleic)': ['oil/fatty acid'], 'Lysine': ['amino acid'], 'Methionine': ['amino acid'], 'AA_index': ['amino acid']}
TGK_ROW = {'log2(Oleic/Linoleic)': 'log$_2$(oleic/\nlinoleic)'}
FOCAL, GREY = '#c45a00', '0.62'


def make(SG, CH, KG, png, pdf, scheme_cols=('random', 'genetic'), claim=''):
    from matplotlib.lines import Line2D
    apply_figure_style(font='Arial', sizes=(8, 7, 6))
    mpl.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold'})
    mpl.rcParams['axes.unicode_minus'] = False
    segs = SG[(SG.target == TGK[0]) & (SG.scheme == 'random')][['seg_id', 'chrom']].reset_index(drop=True)
    xpos = {s: i for i, s in enumerate(segs.seg_id)}
    chrom_edges = {c: (int(d.index.min()), int(d.index.max())) for c, d in segs.groupby('chrom')}
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.24, left=0.175, right=0.975, top=0.905, bottom=0.06)
    top = gs[0].subgridspec(len(TGK), 2, hspace=0.18, wspace=0.13)
    for j, sc in enumerate(scheme_cols):
        for i, t in enumerate(TGK):
            ax = fig.add_subplot(top[i, j])
            d = SG[(SG.target == t) & (SG.scheme == sc)].set_index('seg_id').reindex(segs.seg_id)
            x = np.arange(len(d)); y = 100 * d.loss.to_numpy()
            for c, (a, b) in chrom_edges.items():
                if c % 2 == 0:
                    ax.axvspan(a - 0.5, b + 0.5, color='0.93', lw=0, zorder=0)
            col = np.where(d.flag.to_numpy(bool), FOCAL, GREY)
            ax.vlines(x, 0, y, colors=col, lw=0.9, zorder=2)
            q95 = 100 * np.nanmedian(d.null_q95.to_numpy())
            ax.axhline(q95, color='0.2', lw=0.6, ls='--', zorder=1)
            ax.axhline(0, color='0.3', lw=0.5)
            kk = KG[KG.group.isin(GROUP_OF[t])]
            kx = [xpos[s] for s in kk.seg_id if s in xpos]
            ymax = np.nanmax(np.abs(y)) if np.isfinite(y).any() else 1
            ax.plot(kx, [ymax * 1.08] * len(kx), 'v', ms=2.4, color='#1b6ca8', mec='none', zorder=3)
            ax.set_xlim(-1, len(d))
            ax.set_ylim(min(-0.1 * ymax, np.nanmin(y) * 1.1), ymax * 1.25)
            ax.tick_params(labelsize=6, length=2)
            ax.set_xticks([(a + b) / 2 for c, (a, b) in chrom_edges.items()], [str(c) for c in chrom_edges] if i == len(TGK) - 1 else [])
            if j == 0:
                ax.set_ylabel(TGK_ROW.get(t, TGK_ZH[t]), rotation=0, ha='right', va='center', fontsize=7)
            if i == 0:
                ax.set_title(('Random split' if sc == 'random' else 'Genetic split') + ': R² loss (percentage points)', loc='left', fontsize=7)
            if i == len(TGK) - 1:
                ax.set_xlabel('Chromosome (≈10 Mb segments, AGPv3 order)', fontsize=7)
            if i == 0 and j == 0:
                panel_letter(ax, 'a')
    hs = [Line2D([], [], color=GREY, lw=1.2, label='Segment removal loss'), Line2D([], [], color=FOCAL, lw=1.2, label='Meets pre-specified segment rule'),
          Line2D([], [], color='0.2', lw=0.6, ls='--', label='Null-block loss, 95th percentile (median)'),
          Line2D([], [], marker='v', ls='none', ms=3, color='#1b6ca8', label='Segment with a known gene for this target')]
    fig.text(0.02, 0.995, claim, ha='left', va='top', fontsize=8, linespacing=1.35)
    fig.legend(handles=hs, loc='upper left', bbox_to_anchor=(0.175, 0.955), ncol=4, frameon=False, fontsize=6, handletextpad=0.4, columnspacing=1.2)
    bot = gs[1].subgridspec(1, 2, wspace=0.42)
    for j, (val, lab, cmap, letter) in enumerate((('w_ratio_mean', 'REML variance share ŵ / marker share w0\n(random split, mean of 5 folds)', 'RdBu_r', 'b'),
                                                 ('loss', 'R² loss after removing a whole chromosome\n(percentage points, random split)', 'RdBu_r', 'c'))):
        ax = fig.add_subplot(bot[0, j])
        d = CH[CH.scheme == 'random']
        M = np.array([[d[(d.target == t) & (d.chrom == c)][val].iloc[0] for c in range(1, 11)] for t in TGK])
        if val == 'loss':
            M = 100 * M
            lim = np.nanmax(np.abs(M)); norm = TwoSlopeNorm(0, -lim, lim)
        else:
            lim = max(np.nanmax(M), 2.0); norm = TwoSlopeNorm(1.0, 0.0, lim)
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect='auto')
        cbb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
        cbb.ax.tick_params(labelsize=6, length=2)
        cbb.set_label('1 = equal to marker share' if val != 'loss' else '0 = no loss', fontsize=6)
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                rgba = im.cmap(im.norm(M[a, b]))
                lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(b, a, f'{M[a, b]:.1f}' if val != 'loss' else f'{M[a, b]:.2f}', ha='center', va='center', fontsize=5,
                        color='white' if lum < 0.45 else 'black')
        ax.set_xticks(range(10), [str(c) for c in range(1, 11)])
        ax.set_yticks(range(len(TGK)), [TGK_ZH[t] for t in TGK] if j == 0 else [''] * len(TGK))
        ax.set_xlabel('Chromosome', fontsize=7)
        ax.set_title(lab, loc='left', fontsize=7)
        ax.tick_params(length=0, labelsize=6)
        panel_letter(ax, letter)
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    return fig
