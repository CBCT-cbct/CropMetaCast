import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, Rectangle, B, S, T, INK

N = 5
V = sl.sd(N, 'S12_validation_G282'); K = sl.sd(N, 'S13_validation_rho_slope')
H_MM = 56
fig = fs.newfig(H_MM)
for k, (ds, ttl, unit) in enumerate([('G282_tip', 'Goodman 282, leaf tip', 'features'), ('G282_base', 'Goodman 282, leaf base', 'features'),
                                     ('G282_kernel_GM', 'Goodman 282, kernel', 'metabolites')]):
    ax = fs.A(fig, 16.0 + k * 58.0, 8.0, 44.0, 36.0)
    sel = {'dataset': ds}; g = fs.select(V, sel)
    x = sl.rec(N, 'abc'[k], f'{ds}: E_D', g.E_D.values, 'S12_validation_G282', 'E_D', sel=sel, how='array')
    y = sl.rec(N, 'abc'[k], f'{ds}: observed R2', g.Y_G_used.values, 'S12_validation_G282', 'Y_G_used', sel=sel, how='array')
    sl.scatter_panel(ax, x, y, 'maize', s=3 if len(g) > 1000 else 8, alpha=0.3 if len(g) > 1000 else 0.8, top_room=0.45)
    s2 = {'population': ds, 'quantity': 'rho'}; r = fs.select(K, s2).iloc[0]
    t1 = f'ρ = {sl.fmt(r.estimate, ".2f")} [{sl.fmt(r.ci_lo, ".2f")}, {sl.fmt(r.ci_hi, ".2f")}]'; t2 = f'n = {int(r.n):,} {unit}'
    for c_ in ('estimate', 'ci_lo', 'ci_hi'):
        sl.rec(N, 'abc'[k], f'{ds}: rho {c_}', float(r[c_]), 'S13_validation_rho_slope', c_, sel=s2, text=t1, fmt='.2f')
    sl.rec(N, 'abc'[k], f'{ds}: n', int(r.n), 'S13_validation_rho_slope', 'n', sel=s2, text=t2, fmt=',.0f')
    sl.rec(N, 'abc'[k], f'{ds}: n (points drawn)', int(len(g)), 'S12_validation_G282', 'E_D', sel=sel, how='count', text=t2, fmt=',.0f')
    ax.text(0.04, 0.97, f'{t1}\n{t2}', transform=ax.transAxes, ha='left', va='top', fontsize=T, linespacing=1.15)
    ax.set_title(ttl, fontsize=S, loc='left', pad=2, fontweight='bold')
    ax.set_xlabel('$E_D$', labelpad=1)
    if k == 0:
        ax.set_ylabel('Observed R² (G)')
    fs.letter(fig, 16.0 + k * 58.0 - 13.0, 3.0, 'abc'[k])

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure5')
