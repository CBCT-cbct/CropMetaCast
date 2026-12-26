import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 17
TR = sl.sd(N, 'S90_cross_group_transfer'); PL = sl.sd(N, 'S91_pooled_training_gain')
H_MM = 74
fig = fs.newfig(H_MM)

# =====================================================================================  a
axa = fs.A(fig, 62.0, 12.0, 44.0, 50.0)
ys = []
for i, r in enumerate(TR.itertuples()):
    y = len(TR) - 1 - i; sel = {'group': r.group}; c = r.crop
    wm = sl.rec(N, 'a', f'{r.group}: within', float(r.within_median), 'S90_cross_group_transfer', 'within_median', sel=sel)
    wl = sl.rec(N, 'a', f'{r.group}: within 2.5%', float(r.within_lo), 'S90_cross_group_transfer', 'within_lo', sel=sel)
    wh = sl.rec(N, 'a', f'{r.group}: within 97.5%', float(r.within_hi), 'S90_cross_group_transfer', 'within_hi', sel=sel)
    tm = sl.rec(N, 'a', f'{r.group}: transfer', float(r.transfer_median), 'S90_cross_group_transfer', 'transfer_median', sel=sel)
    tl = sl.rec(N, 'a', f'{r.group}: transfer 2.5%', float(r.transfer_lo), 'S90_cross_group_transfer', 'transfer_lo', sel=sel)
    th = sl.rec(N, 'a', f'{r.group}: transfer 97.5%', float(r.transfer_hi), 'S90_cross_group_transfer', 'transfer_hi', sel=sel)
    sl.forest(axa, y + 0.17, wm, wl, wh, fs.CROP[c], fs.CROP_EDGE[c], open_=True, s=22)
    sl.forest(axa, y - 0.17, tm, tl, th, fs.CROP[c], fs.CROP_EDGE[c], s=22)
    ys.append(y)
sl.ref_v(axa, 0)
axa.set_yticks(ys); axa.set_yticklabels(list(TR.group)); axa.set_ylim(-0.6, len(TR) - 0.4)
sl.crop_marks(axa, ys, list(TR.crop), 44.0)
axa.set_xlabel('Median r of genomic models (G)'); fs.tidy(axa, 'x')
sl.legend_points(axa, [('trained and tested within a group', 'white', '#555555', 'o'), ('trained in the other group', '#BDBDBD', '#555555', 'o')],
                 loc='lower left', bbox_to_anchor=(-1.25, 1.0), ncol=2, columnspacing=1.0)
fs.letter(fig, 0.0, 4.0, 'a')

# =====================================================================================  b
axb = fs.A(fig, 145.0, 12.0, 30.0, 50.0)
ys = []
for i, r in enumerate(PL.itertuples()):
    y = len(PL) - 1 - i; sel = {'crop': r.crop, 'group': r.group}
    e = sl.rec(N, 'b', f'{r.short}: D_pool', float(r.D_pool), 'S91_pooled_training_gain', 'D_pool', sel=sel)
    lo = sl.rec(N, 'b', f'{r.short}: 2.5%', float(r.lo), 'S91_pooled_training_gain', 'lo', sel=sel)
    hi = sl.rec(N, 'b', f'{r.short}: 97.5%', float(r.hi), 'S91_pooled_training_gain', 'hi', sel=sel)
    sl.forest(axb, y, e, lo, hi, fs.CROP[r.crop], fs.CROP_EDGE[r.crop], s=22); ys.append(y)
sl.ref_v(axb, 0)
axb.set_yticks(ys); axb.set_yticklabels(list(PL.short)); axb.set_ylim(-0.6, len(PL) - 0.4)
sl.crop_marks(axb, ys, list(PL.crop), 30.0)
axb.set_xlabel('Median per-trait gain\nin r from pooled training (G)'); fs.tidy(axb, 'x')
fs.letter(fig, 112.0, 4.0, 'b')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure17')
