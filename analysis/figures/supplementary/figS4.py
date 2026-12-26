import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, Rectangle, B, S, T, INK
from scipy.stats import spearmanr

N = 4
GM = sl.sd(N, 'S92_sweetcorn_cv_expectation'); HM = sl.sd(N, 'S94_sweetcorn_heldout_G')
QS = sl.sd(N, 'S96_sweetcorn_triage_quartiles'); GT = sl.sd(N, 'S93_sweetcorn_cv_G_vs_GT'); E = sl.sd(N, 'S11_training_ED_vs_R2G')
H_MM = 62
fig = fs.newfig(H_MM)

# A1 = slope * E_D + intercept, refitted on the training side (S11), weight 1/n per dataset (Methods; as Fig. 2a)
cnt = E.groupby('dataset').size(); wt = np.sqrt(1.0 / E.dataset.map(cnt).values)
A1a, A1c = np.linalg.lstsq(np.c_[E.E_D.values, np.ones(len(E))] * wt[:, None], E.Y_G.values * wt, rcond=None)[0]
A1TXT = f'A1 = {A1a:.3f} $E_D$ {"−" if A1c < 0 else "+"} {abs(A1c):.3f}'
sl.rec(N, 'a', 'A1 slope (refit on S11)', float(A1a), 'S11_training_ED_vs_R2G', 'E_D|Y_G|dataset', how='wls_equal_dataset_slope',
       text=A1TXT, fmt='.3f')
sl.rec(N, 'a', 'A1 intercept (refit on S11; printed as absolute value after the sign)', float(abs(A1c)), 'S11_training_ED_vs_R2G',
       'E_D|Y_G|dataset', how='wls_equal_dataset_intercept_abs', text=A1TXT, fmt='.3f')


def pts(ax, d, x, y, panel, sheet):
    for p in ('LC-MS', 'GC-MS'):
        sel = {'platform': p}; g = fs.select(d, sel)
        xv = sl.rec(N, panel, f'{p}: {x}', g[x].values, sheet, x, sel=sel, how='array')
        yv = sl.rec(N, panel, f'{p}: {y}', g[y].values, sheet, y, sel=sel, how='array')
        sl.dense(ax, xv, yv, sl.PLATFORM[p], s=6 if p == 'LC-MS' else 7, alpha=0.6, marker=sl.PLATFORM_MK[p])


def label(ax, panel, sheet, d, x, y, extra=None):
    rho = float(spearmanr(d[x], d[y])[0]); t1 = f'ρ = {sl.fmt(rho, ".2f")}'; t2 = f'n = {len(d)}'
    sl.rec(N, panel, 'Spearman rho', rho, sheet, f'{x}|{y}', how='spearman', text=t1, fmt='.2f')
    sl.rec(N, panel, 'metabolites', int(len(d)), sheet, y, how='count', text=t2, fmt='.0f')
    ax.text(0.04, 0.97, f'{t1}\n{t2}', transform=ax.transAxes, ha='left', va='top', fontsize=T, linespacing=1.15)


xx = np.linspace(0, GM.E_D.max(), 50)
# a
ax = fs.A(fig, 15.0, 11.0, 34.0, 40.0)
pts(ax, GM, 'E_D', 'Y_G', 'a', 'S92_sweetcorn_cv_expectation')
ax.plot(xx, A1a * xx + A1c, color=INK, lw=1.2, zorder=4)
label(ax, 'a', 'S92_sweetcorn_cv_expectation', GM, 'E_D', 'Y_G')
ax.set_xlabel('Expectation $E_D$'); ax.set_ylabel('Cross-validated R² (G)')
hs = [plt.Line2D([], [], marker=sl.PLATFORM_MK[p], ls='', mfc=sl.PLATFORM[p], mec=sl.PLATFORM[p], mew=0.0, ms=4.2, label=p) for p in ('GC-MS', 'LC-MS')]
hs += [plt.Line2D([], [], color=INK, lw=1.2, label=A1TXT)]
fig.legend(handles=hs, loc='upper left', bbox_to_anchor=(15.0 / 180, 1 - 1.2 / H_MM), ncol=3, handletextpad=0.3, columnspacing=1.4,
           borderaxespad=0.0, handlelength=1.4)
fs.letter(fig, 0.0, 6.5, 'a')
# b
ax = fs.A(fig, 61.0, 11.0, 34.0, 40.0)
pts(ax, HM, 'E_D', 'heldout_R2', 'b', 'S94_sweetcorn_heldout_G')
ax.plot(xx, A1a * xx + A1c, color=INK, lw=1.2, zorder=4); sl.ref_h(ax, 0)
label(ax, 'b', 'S94_sweetcorn_heldout_G', HM, 'E_D', 'heldout_R2')
ax.set_xlabel('Expectation $E_D$ (202 lines)'); ax.set_ylabel('Held-out R² (G, 51 lines)')
fs.letter(fig, 50.0, 6.5, 'b')
# c
ax = fs.A(fig, 108.0, 11.0, 27.0, 40.0)
for i, (_, r) in enumerate(QS.iterrows()):
    sel = {'E_D_quartile': r.E_D_quartile}
    v = sl.rec(N, 'c', f'{r.E_D_quartile}: share r >= 0.3', float(r['share_r_ge_0.3']), 'S96_sweetcorn_triage_quartiles', 'share_r_ge_0.3',
               sel=sel, text=format(float(r['share_r_ge_0.3']), '.0%'), fmt='.0%')
    ax.bar(i, v, width=0.68, color=fs.CROP['maize'], ec=fs.CROP_EDGE['maize'], lw=1.0, zorder=2)
    ax.text(i, v + 0.025, format(v, '.0%'), ha='center', va='bottom', fontsize=T)
ax.set_xticks(range(len(QS))); ax.set_xticklabels(['Q1\n(low)', 'Q2', 'Q3', 'Q4\n(high)'], linespacing=1.0)
ax.set_ylim(0, 1.08); ax.set_xlim(-0.6, 3.6); ax.set_xlabel('Quartile of $E_D$'); ax.set_ylabel('Share with Pearson r ≥ 0.3')
fs.tidy(ax, 'y')
fs.letter(fig, 97.0, 6.5, 'c')
# d
ax = fs.A(fig, 148.0, 11.0, 30.0, 40.0)
pts(ax, GT, 'r_G', 'r_GT', 'd', 'S93_sweetcorn_cv_G_vs_GT')
lim = [min(GT.r_G.min(), GT.r_GT.min()) - 0.03, max(GT.r_G.max(), GT.r_GT.max()) + 0.03]
sl.one_to_one(ax, *lim); ax.set_xlim(lim); ax.set_ylim(lim[0], lim[1] + 0.22 * (lim[1] - lim[0]))
md = float(np.median(GT.r_GT - GT.r_G)); t1 = f'median Δr = {sl.fmt(md, ".3f")}'; t2 = f'n = {len(GT)}'
sl.rec(N, 'd', 'median r(G+T) - r(G)', md, 'S93_sweetcorn_cv_G_vs_GT', 'r_GT|r_G', how='median_diff', text=t1, fmt='.3f')
sl.rec(N, 'd', 'metabolites', int(len(GT)), 'S93_sweetcorn_cv_G_vs_GT', 'r_G', how='count', text=t2, fmt='.0f')
ax.text(0.04, 0.97, f'{t1}\n{t2}', transform=ax.transAxes, ha='left', va='top', fontsize=T, linespacing=1.15)
ax.set_xlabel('Pearson r, G'); ax.set_ylabel('Pearson r, G+T')
fs.letter(fig, 136.0, 6.5, 'd')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure4')
