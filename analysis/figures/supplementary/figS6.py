import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 6
TR = sl.sd(N, 'S69_triage_top25')
GROUPS = [('Held-out lines', [('Flagleaf_WW', 'Rice flag leaf, well-watered'), ('Flagleaf_WL', 'Rice flag leaf, water-limited'),
                              ('Flagleaf_WLminusWW', 'Rice flag leaf, response')]),
          ('Independent populations', [('Matsuda175', 'Rice, Matsuda 2015'), ('Katz_GM', 'Arabidopsis, Katz 2021'),
                                       ('G282_tip', 'Maize Goodman 282, leaf tip'), ('G282_base', 'Maize Goodman 282, leaf base'),
                                       ('G282_kernel_GM', 'Maize Goodman 282, kernel')]),
          ('Training datasets', [('CUBIC_leaf', 'Maize CUBIC leaf'), ('CUBIC_kernel', 'Maize CUBIC kernel'), ('WiDiv', 'Maize WiDiv leaf'),
                                 ('AMP_kernel', 'Maize AMP kernel'), ('Rice210', 'Rice Rice210 leaf'), ('HZAU_leaf', 'Rice HZAU leaf'),
                                 ('HZAU_grain', 'Rice HZAU grain'), ('IPK', 'Canola IPK shoot')])]
N_ROWS = sum(1 + len(items) for _, items in GROUPS)          # group bands + dataset rows
ROW_MM = 4.2                                                 # row pitch (old S6a: 84 mm / 19 rows = 4.4 mm)
TOP_MM, BOTTOM_MM = 7.0, 9.5                                 # legend above the axes; tick labels and x label below
AX_H = N_ROWS * ROW_MM
H_MM = TOP_MM + AX_H + BOTTOM_MM
fig = fs.newfig(H_MM)
LBL_MM = 50.0                                                # label column (dataset names with metabolite counts)
AXW = 180.0 - LBL_MM - 4.0
ax = fs.A(fig, LBL_MM, TOP_MM, AXW, AX_H)
y = 0; yt, yl = [], []
for gname, items in GROUPS:
    sl.row_band(ax, y, gname, x0_mm=LBL_MM - 1.0, ax_w_mm=AXW); y -= 1
    for ds, lab in items:
        sel = {'dataset': ds, 'selection': 'top25%', 'r_threshold': 0.3}
        r = fs.select(TR, sel).iloc[0]; c = sl.crop_of(ds)
        top = sl.rec(N, '-', f'{ds}: share top 25%', float(r.share_selected), 'S69_triage_top25', 'share_selected', sel=sel)
        allv = sl.rec(N, '-', f'{ds}: share all', float(r.share_all), 'S69_triage_top25', 'share_all', sel=sel)
        bot = sl.rec(N, '-', f'{ds}: share bottom half', float(r.share_bottom_half), 'S69_triage_top25', 'share_bottom_half', sel=sel)
        n_ = sl.rec(N, '-', f'{ds}: metabolites', int(r.n_metabolites), 'S69_triage_top25', 'n_metabolites', sel=sel,
                    text=f'{lab} ({int(r.n_metabolites):,})', fmt=',.0f')
        ax.plot([100 * bot, 100 * top], [y, y], color=sl.cedge(c), lw=1.0, zorder=1, alpha=0.6)
        ax.scatter([100 * bot], [y], s=fs.MS['summary'] * 0.8, fc='white', ec=sl.cedge(c), lw=1.0, zorder=3)
        ax.scatter([100 * top], [y], s=fs.MS['summary'], fc=sl.ccol(c), ec=sl.cedge(c), lw=1.0, zorder=4)
        ax.plot([100 * allv] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.8, zorder=2, solid_capstyle='butt')
        yt.append(y); yl.append(f'{lab} ({int(r.n_metabolites):,})'); y -= 1
ax.set_yticks(yt); ax.set_yticklabels(yl); ax.tick_params(axis='y', length=0)
ax.set_ylim(y + 0.5, 0.5); ax.set_xlim(-2, 102); ax.set_xticks(range(0, 101, 20))
ax.set_xlabel('Metabolites predicted with r ≥ 0.3 (%)')
ax.spines['left'].set_visible(False)
fs.tidy(ax, 'x')
hs = [plt.Line2D([], [], marker='o', ls='', mfc='#BDBDBD', mec='#555555', mew=1.0, ms=5.2, label='top 25% by $E_D$'),
      plt.Line2D([], [], color=INK, lw=1.8, label='all metabolites'),
      plt.Line2D([], [], marker='o', ls='', mfc='white', mec='#555555', mew=1.0, ms=4.6, label='bottom half by $E_D$')]
ax.legend(handles=hs, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.6, borderaxespad=0.3)

if __name__ == '__main__':
    print(f'S6 height {H_MM:.1f} mm ({N_ROWS} rows x {ROW_MM} mm)')
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure6')
