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

# The submitted figure used Liberation Sans 2.1.5 for regular text and 1.07.4 for bold and italic.
font_dir = os.environ.get('CROPMETACAST_FIG2_FONTS')
if font_dir:
    for face in ('Bold', 'Italic'):
        font_path = os.path.join(font_dir, f'LiberationSans-{face}.ttf')
        mpl.font_manager.fontManager.addfont(font_path)
        entries = mpl.font_manager.fontManager.ttflist
        entries.insert(0, entries.pop())
fs.style()
FIG = 2
B, S, T = fs.SIZES
S11 = fs.sd(2, 'S11_training_expectation_vs_R2G')
L = fs.sd(2, 'S14b_LOPO_stage2_rho_slope')
HS = fs.sd(2, 'S99_heldout_all_tests_summary')
INK = '#2E2E2E'
H_MM = 160
fig = fs.newfig(H_MM)

# A1 = a*E_D + c, fitted on the training datasets except RIPR with equal weight per dataset (manuscript Methods).
# S11 holds exactly these metabolites; weighted least squares with weight 1/n(dataset) reproduces the published a and c
# (and the full-precision constants hard-coded in Supplementary Fig. S4, sub/figS4.py) to machine precision.
_nds = S11.groupby('dataset').size()
_w = np.sqrt(1.0 / S11.dataset.map(_nds).values)
A1A, A1C = np.linalg.lstsq(np.c_[S11.E_D.values, np.ones(len(S11))] * _w[:, None], S11.Y_G.values * _w, rcond=None)[0]
A1_TXT = rf'$A_1={A1A:.3f}\,E_D{A1C:+.3f}$'
fs.rec(FIG, 'a', 'A1 slope a (least squares of Y_G on E_D, equal weight per dataset)', float(A1A), 'S11_training_expectation_vs_R2G',
       'E_D|Y_G|dataset', how='wls_equal_dataset_slope', text=A1_TXT, fmt='.3f')
fs.rec(FIG, 'a', 'A1 intercept c (same fit)', float(A1C), 'S11_training_expectation_vs_R2G', 'E_D|Y_G|dataset',
       how='wls_equal_dataset_intercept', text=A1_TXT, fmt='+.3f')

# =====================================================================================  a: expectation strip
ax = fs.canvas(fig, 0, 1.0, 180, 27.0)
# every box is fitted to its own text (same padding on both sides, round 4); the whole strip is centred on the page
PAD, PAD_BIG, SYMW = 2.6, 4.0, 6.0
INPUTS = ((r'$h^2$', 'SNP heritability'), (r'$N$', 'number of lines'), (r'$M_e$', 'effective number of\nchromosome segments'))
ED_TXT = r'$E_D=\dfrac{h^2·Nh^2}{Nh^2+M_e}$'
CAL_TXT = 'slope and intercept fitted on the training datasets\nexcept RIPR, with equal weight per dataset'
w_inp = [PAD + SYMW + 1.6 + fs.text_mm(ax, sub, T, linespacing=1.0)[0] + PAD for _, sub in INPUTS]
W_ED = max(fs.text_mm(ax, 'Expectation without training', T, weight='bold')[0], fs.text_mm(ax, ED_TXT, B + 2)[0],
           fs.text_mm(ax, 'expected R² of the linear G model', T)[0]) + 2 * PAD_BIG
W_CAL = max(fs.text_mm(ax, 'Calibrated expectation', T, weight='bold')[0], fs.text_mm(ax, A1_TXT, B + 1)[0],
            fs.text_mm(ax, CAL_TXT, T, linespacing=1.05)[0]) + 2 * PAD_BIG
GAP1, GAP2 = 13.0, 10.0
x_inp = (180.0 - (max(w_inp) + GAP1 + W_ED + GAP2 + W_CAL)) / 2
x_ed = x_inp + max(w_inp) + GAP1
x_cal = x_ed + W_ED + GAP2
for k, ((sym, sub), w) in enumerate(zip(INPUTS, w_inp)):
    y = 21.5 - k * 8.0
    fs.rbox(ax, x_inp, y - 3.3, w, 6.6, fc=fs.BAND, ec='none', lw=0, r=1.2, z=1)
    ax.text(x_inp + PAD + SYMW / 2, y, sym, fontsize=B + 1, ha='center', va='center', zorder=3)
    ax.text(x_inp + PAD + SYMW + 1.6, y, sub, fontsize=T, ha='left', va='center', linespacing=1.0, zorder=3)
    fs.arrow(ax, x_inp + w + 0.6, y, x_ed - 0.6, 13.5 + (y - 13.5) * 0.25, lw=1.0, ms=6, color='#555555')
fs.rbox(ax, x_ed, 2.5, W_ED, 22.0, fc='white', ec=INK, lw=1.0, r=1.4, z=2)
ax.text(x_ed + W_ED / 2, 21.0, 'Expectation without training', fontsize=T, fontweight='bold', ha='center', va='center', zorder=3)
ax.text(x_ed + W_ED / 2, 12.0, ED_TXT, fontsize=B + 2, ha='center', va='center', zorder=3)
ax.text(x_ed + W_ED / 2, 4.6, 'expected R² of the linear G model', fontsize=T, ha='center', va='center', zorder=3)
fs.arrow(ax, x_ed + W_ED + 0.6, 13.5, x_cal - 0.6, 13.5, lw=1.0, ms=6, color='#555555')
fs.rbox(ax, x_cal, 2.5, W_CAL, 22.0, fc='white', ec=INK, lw=1.0, r=1.4, z=2)   # same box style as the expectation (no colour code)
ax.text(x_cal + W_CAL / 2, 21.0, 'Calibrated expectation', fontsize=T, fontweight='bold', ha='center', va='center', zorder=3)
ax.text(x_cal + W_CAL / 2, 13.4, A1_TXT, fontsize=B + 1, ha='center', va='center', zorder=3)
ax.text(x_cal + W_CAL / 2, 6.6, CAL_TXT, fontsize=T, ha='center', va='center', linespacing=1.05, zorder=3)
fs.letter(fig, 0.0, 1.0, 'a')

# =====================================================================================  b: training datasets
ORDER = ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel', 'Rice210', 'HZAU_leaf', 'HZAU_grain', 'IPK']
axb = fs.A(fig, 16.0, 39.0, 66.0, 46.0)
xe = fs.rec(FIG, 'b', 'E_D (all metabolites)', S11.E_D.values, 'S11_training_expectation_vs_R2G', 'E_D', how='array')
yg = fs.rec(FIG, 'b', 'observed R2 (all metabolites)', S11.Y_G.values, 'S11_training_expectation_vs_R2G', 'Y_G', how='array')
hb = axb.hexbin(xe, yg, gridsize=38, extent=(-0.02, 1.0, -0.25, 1.0), mincnt=1, bins='log', cmap=fs.seq_cmap('violet'),
                linewidths=0, rasterized=True, zorder=1)
lim = (-0.25, 1.0)
axb.plot(lim, lim, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=2)
axb.text(0.9, 0.97, '1:1', fontsize=T, ha='center', va='bottom', zorder=3)
_xl = np.array([-0.02, 1.0])
axb.plot(_xl, A1A * _xl + A1C, color='#2E2E2E', lw=1.2, zorder=2)        # A1 calibration line (same a, c as in panel a)
axb.text(0.985, A1A * 0.985 + A1C + 0.03, '$A_1$', fontsize=T, ha='right', va='bottom', zorder=3)
axb.set_xlim(-0.02, 1.0); axb.set_ylim(-0.25, 1.0)
for ds in ORDER:
    c = fs.DS_CROP[ds]
    mx = fs.rec(FIG, 'b', f'{ds}: median E_D', float(S11[S11.dataset == ds].E_D.median()), 'S11_training_expectation_vs_R2G', 'E_D',
                sel={'dataset': ds}, how='median')
    my = fs.rec(FIG, 'b', f'{ds}: median observed R2', float(S11[S11.dataset == ds].Y_G.median()), 'S11_training_expectation_vs_R2G', 'Y_G',
                sel={'dataset': ds}, how='median')
    axb.scatter(mx, my, s=fs.MS['summary'], marker=fs.DS_MK[ds], color=fs.CROP[c], ec=fs.CROP_EDGE[c], lw=1.0, zorder=5,
                label=fs.DS_LAB[ds])
axb.set_xlabel('Expectation $E_D$')
axb.set_ylabel('Observed R² of the linear G model\n(cross-validated)')
h, l = axb.get_legend_handles_labels()
axb.legend(h, l, title='Dataset median', loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=2, markerscale=0.9,
           handletextpad=0.2, labelspacing=0.25, columnspacing=0.6, alignment='left')
cbx = fs.A(fig, 84.0, 55.0, 2.0, 24.0)
cbr = fig.colorbar(hb, cax=cbx)
cbr.set_label('Metabolites per bin\n(log scale)', fontsize=T, linespacing=1.0)
cbr.ax.tick_params(labelsize=T, length=2)
cbr.outline.set_linewidth(1.0)
fs.letter(fig, 0.0, 35.0, 'b')

# =====================================================================================  c: rank agreement within training dataset
XC, WC = 129.0, 47.0
axc = fs.A(fig, XC, 39.0, WC, 46.0)
A0 = L[L.rule == 'A0']
GROUPS = [('maize', ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel']), ('rice', ['Rice210', 'HZAU_leaf', 'HZAU_grain']), ('canola', ['IPK'])]
ypos = {}; y = 0.0; spans = {}
for crop, dss in GROUPS:
    y0 = y
    for ds in dss:
        ypos[ds] = y; y -= 1.0
    spans[crop] = (y0, y + 1.0); y -= 0.6
for ds, yy in ypos.items():
    c = fs.DS_CROP[ds]; sel = {'rule': 'A0', 'dataset': ds}
    v = {k: fs.rec(FIG, 'c', f'{ds}: {k}', float(A0[A0.dataset == ds][k].iloc[0]), 'S14b_LOPO_stage2_rho_slope', k, sel=sel)
         for k in ('rho', 'rho_lo', 'rho_hi')}
    axc.plot([v['rho_lo'], v['rho_hi']], [yy, yy], color=fs.CROP_EDGE[c], lw=1.2, zorder=2, solid_capstyle='butt')
    axc.scatter([v['rho']], [yy], s=fs.MS['summary'], marker=fs.DS_MK[ds], color=fs.CROP[c], ec=fs.CROP_EDGE[c], lw=1.0, zorder=3)
axc.set_yticks(list(ypos.values())); axc.set_yticklabels([fs.DS_LAB[d] for d in ypos])
axc.set_xlim(0.2, 1.02); axc.set_ylim(min(ypos.values()) - 0.6, 0.6)
axc.set_xlabel('Rank agreement within dataset\n(Spearman ρ, $E_D$ vs observed R²)')
fs.tidy(axc, 'x')
for crop, (yt, yb) in spans.items():
    axc.add_patch(Rectangle((-22.0 / WC, yb - 0.4), 1.6 / WC, yt - yb + 0.8, transform=axc.get_yaxis_transform(), fc=fs.CROP[crop],
                            ec=fs.CROP_EDGE[crop], lw=1.0, clip_on=False, zorder=2))
    axc.text(-24.2 / WC, (yt + yb) / 2, fs.CROP_LAB[crop], transform=axc.get_yaxis_transform(), rotation=90, ha='center', va='center',
             fontsize=T, fontweight='bold')
fs.letter(fig, 101.0, 35.0, 'c')

# =====================================================================================  d, e: all held-out tests, linear G model
ROWS = [('maize', [('CUBIC_leaf', 'CUBIC leaf'), ('CUBIC_kernel', 'CUBIC kernel')]),
        ('rice', [('HZAU_leaf', 'HZAU leaf'), ('HZAU_grain', 'HZAU grain'), ('Rice210', 'Rice210'), ('rice_flagleaf_WW', 'Flag leaf WW'),
                  ('rice_flagleaf_WL', 'Flag leaf WL'), ('rice_flagleaf_DELTA', 'Flag leaf response')]),
        ('canola', [('IPK', 'IPK')])]
Y0 = 105.0
ypos = {}; y = 0.0; spans = {}
for crop, tests in ROWS:
    y0 = y
    for k, lab in tests:
        ypos[k] = (y, lab, crop); y -= 1.0
    spans[crop] = (y0, y + 1.0); y -= 0.6
ymin = y + 0.6 - 0.6
HH = 44.0
axr = fs.A(fig, 50.0, Y0, 34.0, HH); axs = fs.A(fig, 92.0, Y0, 34.0, HH); axt = fs.A(fig, 142.0, Y0, 34.0, HH)
for k, (yy, lab, crop) in ypos.items():
    r = HS[HS.test == k].iloc[0]; sel = {'test': k}
    g = lambda col: fs.rec(FIG, 'd' if col.startswith(('rho', 'A1')) else 'e', f'{lab}: {col}', float(r[col]), 'S99_heldout_all_tests_summary',
                           col, sel=sel)
    rho, lo, hi = g('rho'), g('rho_lo'), g('rho_hi')
    axr.plot([lo, hi], [yy, yy], color=fs.CROP_EDGE[crop], lw=1.2, solid_capstyle='butt', zorder=2)
    axr.scatter([rho], [yy], s=fs.MS['summary'], color=fs.CROP[crop], ec=fs.CROP_EDGE[crop], lw=1.0, zorder=3)
    sl, slo, shi = g('A1_slope'), g('A1_slope_lo'), g('A1_slope_hi')
    axs.plot([slo, shi], [yy, yy], color=fs.CROP_EDGE[crop], lw=1.2, solid_capstyle='butt', zorder=2)
    axs.scatter([sl], [yy], s=fs.MS['summary'], color=fs.CROP[crop], ec=fs.CROP_EDGE[crop], lw=1.0, zorder=3)
    tq, tlo, thi, al = g('top25_share_r03'), g('top25_share_lo'), g('top25_share_hi'), g('all_share_r03')
    axt.plot([tlo, thi], [yy + 0.17, yy + 0.17], color=fs.CROP_EDGE[crop], lw=1.2, solid_capstyle='butt', zorder=2)
    axt.scatter([tq], [yy + 0.17], s=fs.MS['summary'], color=fs.CROP[crop], ec=fs.CROP_EDGE[crop], lw=1.0, zorder=4)
    axt.scatter([al], [yy - 0.2], s=fs.MS['point'] + 6, marker='D', fc='white', ec=fs.CROP_EDGE[crop], lw=1.0, zorder=3)
for a_ in (axr, axs, axt):
    a_.set_ylim(ymin, 0.6); fs.tidy(a_, 'x')
axr.set_yticks([v[0] for v in ypos.values()]); axr.set_yticklabels([v[1] for v in ypos.values()])
axt.set_yticks([v[0] for v in ypos.values()]); axt.set_yticklabels([])
axs.set_yticks([]); axs.spines['left'].set_visible(False)
for crop, (yt, yb) in spans.items():
    axr.add_patch(Rectangle((-0.88, yb - 0.4), 0.05, yt - yb + 0.8, transform=axr.get_yaxis_transform(), fc=fs.CROP[crop],
                            ec=fs.CROP_EDGE[crop], lw=1.0, clip_on=False, zorder=2))
    axr.text(-0.94, (yt + yb) / 2, fs.CROP_LAB[crop], transform=axr.get_yaxis_transform(), rotation=90, ha='center', va='center',
             fontsize=T, fontweight='bold')
axr.set_xlim(0.3, 1.0); axs.set_xlim(0.3, 2.1); axt.set_xlim(0.3, 1.04)
axs.axvline(1, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axr.set_xlabel('Rank agreement of $E_D$ with\nheld-out R² (Spearman ρ)')
axs.set_xlabel('Calibration slope of held-out\nR² on $A_1$ (1 = calibrated)')
axt.set_xlabel('Share of metabolites\nwith held-out r ≥ 0.3')
hs = [plt.Line2D([], [], marker='o', ls='', mfc='#BDBDBD', mec='#555555', mew=1.0, ms=5.6, label='top quarter by $E_D$ (95% interval)'),
      plt.Line2D([], [], marker='D', ls='', mfc='white', mec='#555555', mew=1.0, ms=4.6, label='all metabolites')]
axt.legend(handles=hs, loc='lower left', bbox_to_anchor=(-0.06, 1.0), ncol=1, handletextpad=0.2, borderaxespad=0.1)
fs.letter(fig, 0.0, Y0 - 6.0, 'd')
fs.letter(fig, 133.0, Y0 - 6.0, 'e')


if __name__ == '__main__':
    fs.apply_line_floor(fig, fs.LINE_FLOOR)
    fs.check_fig(fig, 'Figure2')
    os.environ["FIG_PNG_DPI"] = "300"
    fs.save(fig, 'Figure2', outdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'))
