import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, Rectangle, B, S, T, INK

N = 3
HS = sl.sd(N, 'S99_heldout_summary'); SC = sl.sd(N, 'S100_heldout_scatter')
V = sl.sd(N, 'S12_validation_Matsuda_Katz'); K = sl.sd(N, 'S13_validation_rho_slope')
H_MM = 166
fig = fs.newfig(H_MM)
TESTS = [('CUBIC_leaf', 'Maize CUBIC leaf'), ('CUBIC_kernel', 'Maize CUBIC kernel'), ('IPK', 'Canola IPK'), ('HZAU_leaf', 'Rice HZAU leaf'),
         ('HZAU_grain', 'Rice HZAU grain'), ('Rice210', 'Rice Rice210'), ('rice_flagleaf_WW', 'Rice flag leaf, WW'),
         ('rice_flagleaf_WL', 'Rice flag leaf, WL'), ('rice_flagleaf_DELTA', 'Rice flag leaf, response')]
XS = [17.0, 59.0, 101.0, 143.0]; YS = [8.0, 46.0, 84.0]; W, Hh = 33.0, 25.0


def lab3(n, panel, sheet, sel, key):
    """'rho = 0.75 [0.60, 0.84]' with each number registered"""
    pass


# =====================================================================================  a: nine held-out tests
for k, (t, ttl) in enumerate(TESTS):
    rr, cc = divmod(k, 4)
    ax = fs.A(fig, XS[cc], YS[rr], W, Hh)
    sel = {'test': t}; g = fs.select(SC, sel); h = fs.select(HS, sel).iloc[0]
    x = sl.rec(N, 'a', f'{t}: E_D', g.E_D.values, 'S100_heldout_scatter', 'E_D', sel=sel, how='array')
    y = sl.rec(N, 'a', f'{t}: held-out R2', g.heldout_R2.values, 'S100_heldout_scatter', 'heldout_R2', sel=sel, how='array')
    sl.scatter_panel(ax, x, y, sl.crop_of(t), top_room=0.62)
    rho, lo, hi = float(h.rho), float(h.rho_lo), float(h.rho_hi)
    t1 = f'ρ = {sl.fmt(rho, ".2f")} [{sl.fmt(lo, ".2f")}, {sl.fmt(hi, ".2f")}]'
    t2 = f'n = {int(h.n_metabolites)} metabolites'; t3 = f'{int(h.n_heldout_lines)} held-out lines'
    for c_, v_ in (('rho', rho), ('rho_lo', lo), ('rho_hi', hi)):
        sl.rec(N, 'a', f'{t}: {c_}', v_, 'S99_heldout_summary', c_, sel=sel, text=t1, fmt='.2f')
    sl.rec(N, 'a', f'{t}: metabolites (summary)', int(h.n_metabolites), 'S99_heldout_summary', 'n_metabolites', sel=sel, text=t2, fmt='.0f')
    sl.rec(N, 'a', f'{t}: metabolites (points drawn)', int(len(g)), 'S100_heldout_scatter', 'heldout_R2', sel=sel, how='count', text=t2, fmt='.0f')
    sl.rec(N, 'a', f'{t}: held-out lines', int(h.n_heldout_lines), 'S99_heldout_summary', 'n_heldout_lines', sel=sel, text=t3, fmt='.0f')
    ax.text(0.04, 0.97, f'{t1}\n{t2}\n{t3}', transform=ax.transAxes, ha='left', va='top', fontsize=T, linespacing=1.15)
    ax.set_title(ttl, fontsize=S, loc='left', pad=2, fontweight='bold')
    if cc == 0:
        ax.set_ylabel('Held-out R²')
    ax.set_xlabel('$E_D$ (development lines)', labelpad=1)
fs.letter(fig, 0.0, 3.0, 'a')

# =====================================================================================  b: Matsuda and Katz
rho_ = K[K.quantity == 'rho']
for j, (ds, ttl) in enumerate((('Matsuda175', 'Rice, Matsuda 2015'), ('Katz_GM', 'Arabidopsis, Katz 2021'))):
    ax = fs.A(fig, XS[1 + j], YS[2], W, Hh)
    sel = {'dataset': ds}; g = fs.select(V, sel)
    x = sl.rec(N, 'b', f'{ds}: E_D', g.E_D.values, 'S12_validation_Matsuda_Katz', 'E_D', sel=sel, how='array')
    y = sl.rec(N, 'b', f'{ds}: observed R2', g.Y_G_used.values, 'S12_validation_Matsuda_Katz', 'Y_G_used', sel=sel, how='array')
    sl.scatter_panel(ax, x, y, sl.crop_of(ds), top_room=0.52)
    s2 = {'population': ds, 'quantity': 'rho'}; r = fs.select(K, s2).iloc[0]
    t1 = f'ρ = {sl.fmt(r.estimate, ".2f")} [{sl.fmt(r.ci_lo, ".2f")}, {sl.fmt(r.ci_hi, ".2f")}]'; t2 = f'n = {int(r.n)} metabolites'
    for c_ in ('estimate', 'ci_lo', 'ci_hi'):
        sl.rec(N, 'b', f'{ds}: rho {c_}', float(r[c_]), 'S13_validation_rho_slope', c_, sel=s2, text=t1, fmt='.2f')
    sl.rec(N, 'b', f'{ds}: metabolites', int(r.n), 'S13_validation_rho_slope', 'n', sel=s2, text=t2, fmt='.0f')
    sl.rec(N, 'b', f'{ds}: metabolites (points drawn)', int(len(g)), 'S12_validation_Matsuda_Katz', 'E_D', sel=sel, how='count', text=t2, fmt='.0f')
    ax.text(0.04, 0.97, f'{t1}\n{t2}', transform=ax.transAxes, ha='left', va='top', fontsize=T, linespacing=1.15)
    ax.set_title(ttl, fontsize=S, loc='left', pad=2, fontweight='bold')
    ax.set_xlabel('$E_D$', labelpad=1)
    if j == 0:
        ax.set_ylabel('Observed R² (G)')
fs.letter(fig, XS[1] - 15.5, YS[2] - 4.5, 'b')

# =====================================================================================  c: rho and A1 slope, five populations
POP = [('Matsuda175', 'Rice, Matsuda 2015'), ('Katz_GM', 'Arabidopsis, Katz 2021'), ('G282_tip', 'Maize Goodman 282, leaf tip'),
       ('G282_base', 'Maize Goodman 282, leaf base'), ('G282_kernel_GM', 'Maize Goodman 282, kernel')]
axr = fs.A(fig, 52.0, 128.0, 50.0, 25.0); axs = fs.A(fig, 116.0, 128.0, 50.0, 25.0)
ys = [len(POP) - 1 - i for i in range(len(POP))]
for y, (p, lab) in zip(ys, POP):
    c = sl.crop_of(p)
    for ax_, q, rule, pan in ((axr, 'rho', 'E_D', 'c (rho)'), (axs, 'slope', 'A1', 'c (slope)')):
        sel = {'population': p, 'quantity': q, 'rule': rule}; d = fs.select(K, sel).iloc[0]
        e = sl.rec(N, 'c', f'{p}: {q}', float(d.estimate), 'S13_validation_rho_slope', 'estimate', sel=sel)
        lo = sl.rec(N, 'c', f'{p}: {q} 2.5%', float(d.ci_lo), 'S13_validation_rho_slope', 'ci_lo', sel=sel)
        hi = sl.rec(N, 'c', f'{p}: {q} 97.5%', float(d.ci_hi), 'S13_validation_rho_slope', 'ci_hi', sel=sel)
        sl.forest(ax_, y, e, lo, hi, sl.ccol(c), sl.cedge(c))
for ax_ in (axr, axs):
    ax_.set_ylim(-0.6, len(POP) - 0.4); ax_.set_yticks(ys); fs.tidy(ax_, 'x')
axr.set_yticklabels([l for p, l in POP]); sl.crop_marks(axr, ys, [sl.crop_of(p) for p, l in POP], 50.0)
axs.set_yticklabels([]); axs.tick_params(axis='y', length=0)
sl.ref_v(axr, 0.0); sl.ref_v(axs, 1.0)
axr.set_xlabel('Rank agreement of $E_D$ with\nobserved R² (Spearman ρ)'); axs.set_xlabel('Calibration slope of observed R²\non $A_1$ (dashed: 1, calibrated)')
fs.letter(fig, 0.0, 123.0, 'c')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure3')
