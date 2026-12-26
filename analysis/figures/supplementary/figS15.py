import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK
import transfer_style as s7

N = 15
SA, SB, SC, SDd, SE = '12h_design', '12i_L1_summary', '12j_L1_genetic_corr', '12k_L1_HZAU_per_compound', '12l_L1_CUBIC_per_compound'
SF, SH, SI, SP = '12m_L2_summary', '12o_L2_per_compound', '12p_L2_relatedness', 'd_positive_control'
TA, TB, TC, TD, TE = sl.sd(N, SA), sl.sd(N, SB), sl.sd(N, SC), sl.sd(N, SDd), sl.sd(N, SE)
TF, TH, TI, TP = sl.sd(N, SF), sl.sd(N, SH), sl.sd(N, SI), sl.sd(N, SP)
H_MM = 134.5
fig = fs.newfig(H_MM)
MS_PT = 15          # scatter size (pt^2) of edged points in a and b
fmt = sl.fmt


def ftext(x_mm, y_mm, s, size=B, weight='normal', ha='left', va='top', **kw):
    W, H = fig.get_size_inches() * 25.4
    return fig.text(x_mm / W, 1 - y_mm / H, s, fontsize=size, fontweight=weight, ha=ha, va=va, **kw)


def handle(marker, fc, ec, ms=4.6, ls='', color=None, lw=1.0):
    return plt.Line2D([], [], marker=marker, ls=ls, mfc=fc, mec=ec, mew=1.0, ms=ms, color=color or ec, lw=lw)


# =====================================================================================================  a
n_a = sl.rec(N, 'a', 'compounds (rows of 12k)', int(len(TD)), SDd, 'key', how='count', text=str(len(TD)), fmt='.0f')
lines_a = sl.rec(N, 'a', 'lines with both tissues', int(TD.n_lines_both.iloc[0]), SDd, 'n_lines_both', how='unique',
               text=str(int(TD.n_lines_both.iloc[0])), fmt='.0f')
fs.letter(fig, 0.0, 1.5, 'a')
ta = ftext(3.6, 1.5, f'Rice HZAU, leaf and grain of the same lines ({n_a} compounds, {lines_a} lines)')
axa = fs.A(fig, 11.0, 9.5, 47.0, 46.0)
rg = sl.rec(N, 'a', 'r_g (colour)', TD.r_g_used_h2_ge_0_05.values.astype(float), SDd, 'r_g_used_h2_ge_0_05', how='array')
has = ~np.isnan(rg)
order = np.argsort(np.where(has, rg, -9))           # draw low r_g first, high r_g on top
ring_x, ring_y = [], []
for key, xcol, ycol in (('leaf_to_grain', 'r_grain_within', 'r_leaf_to_grain'), ('grain_to_leaf', 'r_leaf_within', 'r_grain_to_leaf')):
    lab = {'leaf_to_grain': 'leaf model -> grain', 'grain_to_leaf': 'grain model -> leaf'}[key]
    x = sl.rec(N, 'a', f'{lab}: within-tissue r of the target tissue (x)', TD[xcol].values.astype(float), SDd, xcol, how='array')
    y = sl.rec(N, 'a', f'{lab}: cross-tissue r (y)', TD[ycol].values.astype(float), SDd, ycol, how='array')
    mk = s7.DIR_MK[key]
    o_na = [i for i in order if not has[i]]; o_rg = [i for i in order if has[i]]
    axa.scatter(x[o_na], y[o_na], s=MS_PT, marker=mk, fc=s7.NA_FILL, ec=s7.NA_EDGE, lw=1.0, zorder=3)
    fc = [s7.rg_colour(rg[i]) for i in o_rg]
    axa.scatter(x[o_rg], y[o_rg], s=MS_PT, marker=mk, fc=fc, ec=[fs.edge(c) for c in fc], lw=1.0, zorder=3)
    ring_x += list(sl.rec(N, 'a', f'{lab}: ringed compounds, x (r_g >= 0.5)', x[np.where(has, rg, -9) >= 0.5], SDd, xcol,
                          how='array_where_ge:r_g_used_h2_ge_0_05:0.5'))
    ring_y += list(sl.rec(N, 'a', f'{lab}: ringed compounds, y (r_g >= 0.5)', y[np.where(has, rg, -9) >= 0.5], SDd, ycol,
                          how='array_where_ge:r_g_used_h2_ge_0_05:0.5'))
axa.scatter(ring_x, ring_y, s=62, marker='o', fc='none', ec=s7.RING, lw=1.0, zorder=4)
axa.plot([-0.2, 1.0], [-0.2, 1.0], color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=1.5)
axa.axhline(0, color=fs.GRID, lw=1.0, zorder=0.5)
axa.set_xlim(-0.15, 0.95); axa.set_ylim(-0.72, 1.06)
axa.set_xticks([0, 0.25, 0.5, 0.75]); axa.set_yticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75])
axa.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: fmt(v, '.2f') if abs(v) > 1e-9 else '0'))
axa.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: fmt(v, '.2f') if abs(v) > 1e-9 else '0'))
axa.set_xlabel('Within-tissue r (target tissue)')
axa.set_ylabel('Cross-tissue r (model from the other tissue)')
mid = s7.rg_colour(0.2)
hs = [handle('o', mid, fs.edge(mid)), handle('^', mid, fs.edge(mid)), handle('o', s7.NA_FILL, s7.NA_EDGE),
      handle('o', 'none', s7.RING, ms=8.0), plt.Line2D([], [], color=fs.REF, lw=1.0, ls=(0, (3, 2)))]
axa.legend(hs, ['leaf model → grain', 'grain model → leaf', 'no $r_g$ ($h^2$ < 0.05)', '$r_g$ ≥ 0.5', 'y = x'],
           loc='upper left', bbox_to_anchor=(-0.01, 1.01), fontsize=S, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25)
# colour bar
cax = fs.A(fig, 60.2, 16.0, 2.2, 32.0)
cb = mpl.colorbar.ColorbarBase(cax, cmap=s7.RG_CMAP, norm=s7.RG_NORM, ticks=[-0.5, 0, 0.5, 1.0])
cb.outline.set_linewidth(1.0); cb.ax.tick_params(labelsize=T, width=1.0, length=2.0, pad=1.5)
cb.ax.set_yticklabels([fmt(v, '.1f') if v else '0' for v in (-0.5, 0, 0.5, 1.0)])
cb.set_label('Genetic correlation $r_g$ (leaf, grain)', fontsize=S, labelpad=2.0)
# list of the ringed compounds
ra = TD[np.where(has, rg, -9) >= 0.5].sort_values('r_g_used_h2_ge_0_05', ascending=False)
n_ring = sl.rec(N, 'a', 'compounds with r_g >= 0.5 (list)', int(len(ra)), SDd, 'key', how='count_where_ge:r_g_used_h2_ge_0_05:0.5',
                text=str(int(len(ra))), fmt='.0f')
X0, Y0, DY = 72.0, 13.0, 2.95
ftext(X0, Y0 - 3.4, f'Ringed: $r_g$ ≥ 0.5 ({n_ring} compounds)', size=S, weight='bold')
ftext(X0 + 4.6, Y0, '$r_g$', size=T, ha='right')
ftext(X0 + 6.2, Y0, 'Compound', size=T)
for k, r in enumerate(ra.itertuples()):
    yy = Y0 + (k + 1) * DY
    v = sl.rec(N, 'a', f'list: r_g of {r.key}', float(r.r_g_used_h2_ge_0_05), SDd, 'r_g_used_h2_ge_0_05', sel={'key': r.key},
               text=fmt(r.r_g_used_h2_ge_0_05, '.2f'), fmt='.2f')
    nm = ' '.join(str(r.leaf_name).split())
    sl.rec(N, 'a', f'list: name of {r.key}', str(r.leaf_name), SDd, 'leaf_name', sel={'key': r.key}, text=nm)
    ftext(X0 + 4.6, yy, fmt(v, '.2f'), size=T, ha='right')
    ftext(X0 + 6.2, yy, nm, size=T)

# =====================================================================================================  b
fs.letter(fig, 121.0, 1.5, 'b')
ftext(124.6, 1.5, 'Observed against expected cross-tissue r (G)')
axb = fs.A(fig, 131.0, 9.5, 47.0, 46.0)
calib = TC[TC.part == 'calibration slope']
xs_all = []
for crop, sheet, tab, xcol, ycol, dirn, lab in (
        ('rice', SDd, TD, 'r_expected_leaf_to_grain', 'r_leaf_to_grain', 'HZAU leaf->grain', 'Rice, leaf → grain'),
        ('maize', SE, TE, 'r_expected_leaf_to_kernel', 'r_G_leaf__kernel', 'CUBIC leaf->kernel (G)', 'Maize, leaf → kernel')):
    x = sl.rec(N, 'b', f'{crop}: expected r (x)', tab[xcol].values.astype(float), sheet, xcol, how='array')
    y = sl.rec(N, 'b', f'{crop}: cross-tissue r (y)', tab[ycol].values.astype(float), sheet, ycol, how='array')
    ok = ~np.isnan(x) & ~np.isnan(y)
    sl.points(axb, x[ok], y[ok], fs.CROP[crop], fs.CROP_EDGE[crop], s=MS_PT, marker=s7.CROP_MK[crop], z=3 if crop == 'rice' else 3.5)
    sel = {'part': 'calibration slope', 'direction': dirn}
    slope = sl.rec(N, 'b', f'{crop}: OLS slope', float(calib[calib.direction == dirn].slope.iloc[0]), SC, 'slope', sel=sel,
                   text=fmt(float(calib[calib.direction == dirn].slope.iloc[0]), '.2f'), fmt='.2f')
    icpt = sl.rec(N, 'b', f'{crop}: OLS intercept', float(calib[calib.direction == dirn].intercept.iloc[0]), SC, 'intercept', sel=sel)
    nn = sl.rec(N, 'b', f'{crop}: compounds with r_expected', int(calib[calib.direction == dirn].n_compounds.iloc[0]), SC, 'n_compounds', sel=sel,
                text=str(int(calib[calib.direction == dirn].n_compounds.iloc[0])), fmt='.0f')
    sl.rec(N, 'b', f'{crop}: points drawn (r_expected available)', int(ok.sum()), sheet, xcol, how='notna_count', text=str(int(ok.sum())), fmt='.0f')
    x0, x1 = np.nanmin(x[ok]), np.nanmax(x[ok])
    sl.rec(N, 'b', f'{crop}: OLS line x range (min)', float(x0), sheet, xcol, how='min_float')
    sl.rec(N, 'b', f'{crop}: OLS line x range (max)', float(x1), sheet, xcol, how='max_float')
    axb.plot([x0, x1], [icpt + slope * x0, icpt + slope * x1], color=fs.CROP_EDGE[crop], lw=1.6, zorder=4, solid_capstyle='butt')
    xs_all.append((crop, lab, nn, slope))
axb.plot([-0.4, 1.0], [-0.4, 1.0], color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=1.5)
axb.axhline(0, color=fs.GRID, lw=1.0, zorder=0.5)
axb.set_xlim(-0.3, 0.88); axb.set_ylim(-0.98, 0.85)
axb.set_xticks([-0.25, 0, 0.25, 0.5, 0.75]); axb.set_yticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75])
for ax_ in (axb,):
    ax_.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: fmt(v, '.2f') if abs(v) > 1e-9 else '0'))
    ax_.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: fmt(v, '.2f') if abs(v) > 1e-9 else '0'))
axb.set_xlabel('Expected cross-tissue r\n($r_{within}$ × $r_g$ × √($h^2_{target}$ / $h^2_{source}$))')
axb.set_ylabel('Cross-tissue r')
hs, ls_ = [], []
for crop, lab, nn, slope in xs_all:
    hs.append(handle(s7.CROP_MK[crop], fs.CROP[crop], fs.CROP_EDGE[crop])); ls_.append(f'{lab} (n = {nn})')
for crop, lab, nn, slope in xs_all:
    hs.append(plt.Line2D([], [], color=fs.CROP_EDGE[crop], lw=1.6)); ls_.append(f'OLS fit, slope {fmt(slope, ".2f")}')
hs.append(plt.Line2D([], [], color=fs.REF, lw=1.0, ls=(0, (3, 2)))); ls_.append('y = x')
axb.legend(hs, ls_, loc='lower right', bbox_to_anchor=(1.01, -0.01), fontsize=S, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.25,
           handlelength=1.4)

# =====================================================================================================  c
TOP2 = 69.5
fs.letter(fig, 0.0, TOP2, 'c')
lines_c = sl.rec(N, 'c', 'CUBIC lines with leaf and kernel', TA[TA.analysis == 'CUBIC maize leaf <-> kernel'].lines.iloc[0], SA, 'lines',
                 sel={'analysis': 'CUBIC maize leaf <-> kernel'}, text=str(TA[TA.analysis == 'CUBIC maize leaf <-> kernel'].lines.iloc[0]), fmt='.0f')
n_c = sl.rec(N, 'c', 'compounds (rows of 12l)', int(len(TE)), SE, 'key', how='count', text=str(len(TE)), fmt='.0f')
ftext(3.6, TOP2, f'Maize CUBIC, leaf and kernel of the same lines ({n_c} compounds, {lines_c} lines)', size=S)
axc = fs.A(fig, 12.0, TOP2 + 11.0, 65.0, 40.0)
COLS = [('r_G_leaf__leaf', 'G', 'G', 0.0), ('r_T_leaf__leaf', 'T', 'T', 1.0), ('r_GT_leaf__leaf', 'GT', 'G+T', 2.0),
        ('r_G_kernel_all__kernel', 'G', 'G all', 3.9), ('r_G_kernel__kernel', 'G', 'G', 4.9), ('r_T_kernel__kernel', 'T', 'T', 5.9),
        ('r_GT_kernel__kernel', 'GT', 'G+T', 6.9), ('r_G_leaf__kernel', 'G', 'G', 8.1), ('r_T_leaf__kernel', 'T', 'T', 9.1), ('r_GT_leaf__kernel', 'GT', 'G+T', 10.1)]
keys = list(TE.key)
jit = np.array([float(fs.jitter('S17c', k, w=0.24)) for k in keys])
vals = {}
for col, lay, lab, xp in COLS:
    vals[col] = sl.rec(N, 'c', f'{col}: per-compound r', TE[col].values.astype(float), SE, col, how='array')
for grp in (COLS[:3], COLS[3:]):
    for (c0, _, _, x0), (c1, _, _, x1) in zip(grp[:-1], grp[1:]):
        for i in range(len(keys)):
            axc.plot([x0 + jit[i], x1 + jit[i]], [vals[c0][i], vals[c1][i]], color=s7.PAIR_LINE, lw=1.0, zorder=1)
for col, lay, lab, xp in COLS:
    axc.scatter(xp + jit, vals[col], s=11, marker=fs.LAYER_MK[lay], fc=fs.LAYER[lay], ec=fs.LAYER_EDGE[lay], lw=1.0, zorder=3)
    if (TB.arm == col).any():
        rr = TB[TB.arm == col]; sel = {'arm': col}; cm, cl, ch = 'median_r_arm', 'arm_lo', 'arm_hi'
    else:
        rr = TB[TB.reference == col]; sel = {'reference': col}; cm, cl, ch = 'median_r_reference', 'reference_lo', 'reference_hi'
    m = sl.rec(N, 'c', f'{col}: median (12i)', float(rr[cm].iloc[0]), SB, cm, sel=sel)
    lo = sl.rec(N, 'c', f'{col}: 2.5%', float(rr[cl].iloc[0]), SB, cl, sel=sel)
    hi = sl.rec(N, 'c', f'{col}: 97.5%', float(rr[ch].iloc[0]), SB, ch, sel=sel)
    sl.rec(N, 'c', f'{col}: median recomputed from the per-compound values (12l)', m, SE, col, how='median')
    axc.plot([xp - 0.34, xp + 0.34], [m, m], color='black', lw=1.8, zorder=6, solid_capstyle='butt')
    axc.plot([xp, xp], [lo, hi], color='black', lw=1.0, zorder=6)
axc.axhline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0.8)
axc.set_xlim(-0.6, 10.7); axc.set_ylim(-0.36, 0.8)
axc.set_xticks([c[3] for c in COLS]); axc.set_xticklabels([c[2] for c in COLS])
axc.tick_params(axis='x', length=0, pad=2.0)
axc.set_yticks([-0.25, 0, 0.25, 0.5, 0.75])
axc.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: fmt(v, '.2f') if abs(v) > 1e-9 else '0'))
axc.set_ylabel('Pearson r per compound')
axc.text(-0.45, -0.335, 'T, leaf transcriptome (all T and G+T models)', fontsize=T, ha='left', va='bottom')
sl.crop_band(axc, -0.5, 2.5, 'maize', text='Scored on leaf', y=1.03, h=0.09)
sl.crop_band(axc, 3.4, 10.6, 'maize', text='Scored on kernel', y=1.03, h=0.09)
for x0, x1, lab in ((-0.4, 2.4, 'Leaf-trained'), (3.5, 7.3, 'Kernel-trained'), (7.7, 10.5, 'Leaf-trained')):
    axc.plot([x0, x1], [-0.135, -0.135], transform=axc.get_xaxis_transform(), color='black', lw=1.0, clip_on=False)
    axc.text((x0 + x1) / 2, -0.165, lab, transform=axc.get_xaxis_transform(), ha='center', va='top', fontsize=S)

# =====================================================================================================  d
fs.letter(fig, 84.0, TOP2, 'd')
X_D, W_D = 94.0, 84.0
axd = fs.A(fig, X_D, TOP2 + 11.0, W_D, 31.0)
axr = fs.A(fig, X_D, TOP2 + 45.5, W_D, 10.0)
DIRS = [('K1', 'fwd', 0.0, 'CUBIC\n→ G282'), ('K1', 'rev', 1.9, 'G282\n→ CUBIC'), ('K2', 'fwd', 4.5, 'CUBIC\n→ AMP'), ('K2', 'rev', 6.4, 'AMP\n→ CUBIC'),
        ('L1', 'fwd', 9.0, 'CUBIC\n→ WiDiv'), ('L1', 'rev', 10.9, 'WiDiv\n→ CUBIC')]
PCX = 13.4
TF2 = TF[TF.part == 'transfer vs within-target CV']
TH2 = TH[TH.part == 'K1, K2, L1']
for pair, dirn, xc, lab in DIRS:
    g = TH2[(TH2.pair == pair) & (TH2.direction == dirn)]
    sel = {'part': 'K1, K2, L1', 'pair': pair, 'direction': dirn}
    yw = sl.rec(N, 'd', f'{pair} {dirn}: within-target CV r', g.r_within_target_cv.values.astype(float), SH, 'r_within_target_cv', sel=sel, how='array')
    yt = sl.rec(N, 'd', f'{pair} {dirn}: transfer r', g.r_transfer.values.astype(float), SH, 'r_transfer', sel=sel, how='array')
    j = np.array([float(fs.jitter('S17d', k, w=0.16)) for k in g.key])
    muted = pair == 'L1'
    al = s7.MUTED_ALPHA if muted else 1.0
    xw, xt = xc - 0.5, xc + 0.5
    for i in range(len(g)):
        axd.plot([xw + j[i], xt + j[i]], [yw[i], yt[i]], color=s7.D_LINE, lw=1.0, zorder=1, alpha=al)
    axd.scatter(xw + j, yw, s=14, marker='o', fc='white', ec=s7.MAIZE_EDGE, lw=1.0, zorder=3, alpha=al)
    axd.scatter(xt + j, yt, s=14, marker='o', fc=s7.MAIZE, ec=s7.MAIZE_EDGE, lw=1.0, zorder=3, alpha=al)
    rr = TF2[(TF2.pair == pair) & (TF2.direction == dirn)]
    sel_f = {'part': 'transfer vs within-target CV', 'pair': pair, 'direction': dirn}
    mc = fs.REF if muted else 'black'
    for xx, cm, cl, ch, what, col in ((xw, 'median_r_reference', 'reference_lo', 'reference_hi', 'within-target CV', 'r_within_target_cv'),
                                      (xt, 'median_r_arm', 'arm_lo', 'arm_hi', 'transfer', 'r_transfer')):
        m = sl.rec(N, 'd', f'{pair} {dirn}: {what} median (12m)', float(rr[cm].iloc[0]), SF, cm, sel=sel_f)
        lo = sl.rec(N, 'd', f'{pair} {dirn}: {what} 2.5%', float(rr[cl].iloc[0]), SF, cl, sel=sel_f)
        hi = sl.rec(N, 'd', f'{pair} {dirn}: {what} 97.5%', float(rr[ch].iloc[0]), SF, ch, sel=sel_f)
        sl.rec(N, 'd', f'{pair} {dirn}: {what} median recomputed from 12o', m, SH, col, sel=sel, how='median')
        axd.plot([xx - 0.3, xx + 0.3], [m, m], color=mc, lw=1.8, zorder=6, solid_capstyle='butt')
        axd.plot([xx, xx], [lo, hi], color=mc, lw=1.0, zorder=6)
    # share flagged by the relatedness rule
    ii = TI[(TI.part == 'pair and direction') & (TI.pair == pair) & (TI.direction == dirn)]
    col = 'share_target_lines_flagged_by_CropMetaCast_relatedness_rule'
    v = float(ii[col].iloc[0])
    sl.rec(N, 'd', f'{pair} {dirn}: % of evaluation lines flagged', 100 * v, SI, col, sel={'part': 'pair and direction', 'pair': pair, 'direction': dirn},
           how='pct_cell', text=fmt(100 * v, '.0f'), fmt='.0f')
    axr.bar(xc, 100 * v, width=1.0, color=s7.FLAG, ec=s7.FLAG_EDGE, lw=1.0, zorder=3, alpha=al)
    axr.text(xc, 100 * v + 4, fmt(100 * v, '.0f'), ha='center', va='bottom', fontsize=T)
# positive control (median only)
pc = TP.iloc[0]
pm = sl.rec(N, 'd', 'positive control: median r', float(pc.median_r), SP, 'median_r')
pl = sl.rec(N, 'd', 'positive control: 2.5%', float(pc.median_r_lo), SP, 'median_r_lo')
ph = sl.rec(N, 'd', 'positive control: 97.5%', float(pc.median_r_hi), SP, 'median_r_hi')
axd.plot([PCX, PCX], [pl, ph], color='black', lw=1.0, zorder=5)
axd.scatter([PCX], [pm], s=fs.MS['summary'], marker='o', fc=s7.MAIZE, ec=s7.MAIZE_EDGE, lw=1.0, zorder=6)
col = 'share_target_lines_flagged_by_CropMetaCast_relatedness_rule'
vpc = float(TI[TI.part == 'positive control'][col].iloc[0])
sl.rec(N, 'd', 'positive control: % of lines flagged', 100 * vpc, SI, col, sel={'part': 'positive control'}, how='pct_cell', text=fmt(100 * vpc, '.0f'), fmt='.0f')
axr.bar(PCX, 100 * vpc, width=1.0, color=s7.FLAG, ec=s7.FLAG_EDGE, lw=1.0, zorder=3)
axr.text(PCX, 100 * vpc + 4, fmt(100 * vpc, '.0f'), ha='center', va='bottom', fontsize=T)
# axes
for ax_ in (axd, axr):
    ax_.set_xlim(-0.95, 14.35)
axd.axhline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0.8)
axd.set_ylim(-0.3, 0.72); axd.set_yticks([-0.25, 0, 0.25, 0.5])
axd.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, p: fmt(v, '.2f') if abs(v) > 1e-9 else '0'))
axd.set_xticks([]); axd.set_ylabel('Pearson r per compound')
axr.set_ylim(0, 135); axr.set_yticks([0, 50, 100]); axr.set_ylabel('Lines with a\nwarning (%)', fontsize=B)
axr.set_xticks([d[2] for d in DIRS] + [PCX]); axr.set_xticklabels([d[3] for d in DIRS] + ['Random\nhalves'], fontsize=T, linespacing=1.05)
axr.tick_params(axis='x', length=0, pad=2.0)
for x0, x1, lab, crop in ((-0.85, 2.75, 'Kernel\nCUBIC ↔ G282', 'maize'), (3.65, 7.25, 'Kernel\nCUBIC ↔ AMP', 'maize'),
                          (8.15, 11.75, 'Leaf, exploratory\nCUBIC ↔ WiDiv', None), (12.45, 14.35, 'Positive\ncontrol', 'maize')):
    fs.band(axd, x0, x1, lab, fs.CROP_TINT[crop] if crop else fs.BAND, y=1.03, h=0.19, fs=T)
    axd.plot([x0, x1], [1.03, 1.03], transform=axd.get_xaxis_transform(), color=fs.CROP[crop] if crop else fs.NEUTRAL, lw=1.4,
             clip_on=False, zorder=3, solid_capstyle='butt')
hs = [handle('o', 'white', s7.MAIZE_EDGE), handle('o', s7.MAIZE, s7.MAIZE_EDGE), plt.Line2D([], [], color='black', lw=1.8)]
axd.legend(hs, ['within target (CV)', 'transferred model', 'median, 95% interval (c, d)'], loc='lower left',
           bbox_to_anchor=(-0.085, 1.235), ncol=3, fontsize=S, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.0, handlelength=1.2)

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    res = sl.save_checked(fig, N, name='SupplementaryFigure15')
