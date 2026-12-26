import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, Rectangle, B, S, T, INK
from scipy.stats import spearmanr

N = 2
E = sl.sd(N, 'S11_training_ED_vs_R2G')
L = sl.sd(N, 'S14b_LOPO_A1')
H_MM = 128
fig = fs.newfig(H_MM)
ORDER = ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel', 'Rice210', 'HZAU_leaf', 'HZAU_grain', 'IPK']

# =====================================================================================  a
for k, ds in enumerate(ORDER):
    rr, cc = divmod(k, 4)
    ax = fs.A(fig, 16.0 + cc * 42.0, 7.0 + rr * 37.0, 31.0, 27.0)
    sel = {'dataset': ds}; g = fs.select(E, sel)
    x = sl.rec(N, 'a', f'{ds}: E_D', g.E_D.values, 'S11_training_ED_vs_R2G', 'E_D', sel=sel, how='array')
    y = sl.rec(N, 'a', f'{ds}: R2_G', g.Y_G.values, 'S11_training_ED_vs_R2G', 'Y_G', sel=sel, how='array')
    crop = fs.DS_CROP[ds]
    sl.scatter_panel(ax, x, y, crop)
    rho = float(spearmanr(x, y)[0])
    t1 = f'ρ = {sl.fmt(rho, ".2f")}'; t2 = f'n = {len(g)}'
    sl.rec(N, 'a', f'{ds}: Spearman rho', rho, 'S11_training_ED_vs_R2G', 'E_D|Y_G', sel=sel, how='spearman', text=t1, fmt='.2f')
    sl.rec(N, 'a', f'{ds}: n metabolites', int(len(g)), 'S11_training_ED_vs_R2G', 'E_D', sel=sel, how='count', text=t2, fmt='.0f')
    ax.text(0.04, 0.97, f'{t1}\n{t2}', transform=ax.transAxes, ha='left', va='top', fontsize=T, linespacing=1.15)
    ax.set_title(fs.DS_LAB[ds], fontsize=S, loc='left', pad=2, fontweight='bold')
    ax.set_xlabel('$E_D$', labelpad=1)
    if cc == 0:
        ax.set_ylabel('Observed R² (G)')
fs.letter(fig, 0.0, 2.0, 'a')

# =====================================================================================  b, c
axs = fs.A(fig, 36.0, 86.0, 56.0, 30.0); axb = fs.A(fig, 118.0, 86.0, 56.0, 30.0)
ys = [len(ORDER) - 1 - i for i in range(len(ORDER))]
for ax, q, xl, ref in ((axs, 'slope', 'Calibration slope of A1\n(observed R² on predicted)', 1.0),
                       (axb, 'bias', 'Median bias of A1\n(predicted − observed R²)', 0.0)):
    for y, ds in zip(ys, ORDER):
        sel = {'dataset': ds, 'rule': 'A1'}; r = fs.select(L, sel).iloc[0]
        est = sl.rec(N, 'b' if q == 'slope' else 'c', f'{ds}: {q}', float(r[q]), 'S14b_LOPO_A1', q, sel=sel)
        lo = sl.rec(N, 'b' if q == 'slope' else 'c', f'{ds}: {q} 2.5%', float(r[q + '_lo']), 'S14b_LOPO_A1', q + '_lo', sel=sel)
        hi = sl.rec(N, 'b' if q == 'slope' else 'c', f'{ds}: {q} 97.5%', float(r[q + '_hi']), 'S14b_LOPO_A1', q + '_hi', sel=sel)
        c = fs.DS_CROP[ds]
        sl.forest(ax, y, est, lo, hi, fs.CROP[c], fs.CROP_EDGE[c])
    sl.ref_v(ax, ref)
    ax.set_ylim(-0.6, len(ORDER) - 0.4); ax.set_yticks(ys); ax.set_xlabel(xl)
    fs.tidy(ax, 'x')
axs.set_yticklabels([fs.DS_LAB[d] for d in ORDER])
sl.crop_marks(axs, ys, [fs.DS_CROP[d] for d in ORDER], 56.0)
axb.set_yticklabels([]); axb.tick_params(axis='y', length=0)
fs.letter(fig, 0.0, 81.0, 'b'); fs.letter(fig, 104.0, 81.0, 'c')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure2')
