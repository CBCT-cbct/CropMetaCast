import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, Rectangle, B, S, T, INK
from scipy.stats import gaussian_kde

N = 1
R = sl.sd(N, 'S66_per_metabolite_r')
P = sl.sd(N, '11a_final_models')
H_MM = 164
fig = fs.newfig(H_MM)
CROPS = [('maize', ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel']), ('rice', ['Rice210', 'HZAU_leaf', 'HZAU_grain']),
         ('canola', ['IPK', 'Canola_RIPR'])]
X0, AW = 16.0, 162.5


def violins(ax, part, panel):
    pos, xt, xl, groups = {}, [], [], {}
    cur = 0.0
    for crop, dss in CROPS:
        start = cur
        for ds in dss:
            lays = [l for l in ['G', 'T', 'GT'] if ((R.dataset == ds) & (R.layer == l) & (R.partition == part)).any()]
            for k, l in enumerate(lays):
                pos[(ds, l)] = cur + k
            xt.append(cur + (len(lays) - 1) / 2); xl.append(fs.DS_LAB[ds].replace(' ', '\n'))
            cur += len(lays) + 0.7
        groups[crop] = (start - 0.5, cur - 0.7 - 0.5)
        cur += 0.6
    for (ds, l), p in pos.items():
        sel = {'dataset': ds, 'layer': l, 'partition': part}
        g = fs.select(R, sel).dropna(subset=['r'])
        v = g.r.values.astype(float)
        sl.rec(N, panel, f'{ds} {l}: r per metabolite (violin)', np.sort(v), 'S66_per_metabolite_r', 'r', sel=sel, how='sorted')
        kde = gaussian_kde(v, bw_method=0.25 if len(v) > 40 else 0.45)
        ys = np.linspace(v.min() - 0.02, v.max() + 0.02, 200); dens = kde(ys); dens = dens / dens.max() * 0.42
        ax.fill_betweenx(ys, p - dens, p + dens, fc=fs.LAYER[l], lw=0, zorder=2)
        ax.plot(np.r_[p - dens, (p + dens)[::-1], p - dens[0]], np.r_[ys, ys[::-1], ys[0]], color=fs.LAYER_EDGE[l], lw=1.0, zorder=2.5)
        if len(v) <= 30:                       # individual metabolites where n <= 30 (WiDiv, RIPR): coloured points
            jx = p + np.array([fs.jitter(ds, l, t, w=0.16) for t in g.target_id])
            sl.dense(ax, jx, v, fs.LAYER_EDGE[l], s=5, alpha=0.9, z=4)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        sl.rec(N, panel, f'{ds} {l}: q25', q1, 'S66_per_metabolite_r', 'r', sel=sel, how='q25')
        sl.rec(N, panel, f'{ds} {l}: median', med, 'S66_per_metabolite_r', 'r', sel=sel, how='median')
        sl.rec(N, panel, f'{ds} {l}: q75', q3, 'S66_per_metabolite_r', 'r', sel=sel, how='q75')
        ax.plot([p, p], [q1, q3], color=fs.LAYER_EDGE[l], lw=1.8, zorder=5, solid_capstyle='butt')
        ax.scatter([p], [med], s=16, color='white', ec=fs.LAYER_EDGE[l], lw=1.0, zorder=6)
    sl.ref_h(ax, 0)
    ax.set_xticks(xt); ax.set_xticklabels(xl, linespacing=1.0); ax.tick_params(axis='x', length=0, pad=3)
    ax.set_ylim(-0.5, 1.0); ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_xlim(-0.8, cur - 0.6)
    ax.set_ylabel('Prediction accuracy\n(Pearson r per metabolite)')
    for crop, (x0, x1) in groups.items():
        sl.crop_band(ax, x0, x1, crop)
    fs.tidy(ax, 'y')
    return ax


# =====================================================================================  a, b
axa = violins(fs.A(fig, X0, 9.0, AW, 34.0), 'random', 'a')
axa.text(0.006, 0.97, 'Random partitions', transform=axa.transAxes, ha='left', va='top', fontsize=S, fontweight='bold')
fs.box_legend(axa, [(fs.LAYER_LAB[l], fs.LAYER[l], fs.LAYER_EDGE[l]) for l in ['G', 'T', 'GT']], loc='upper right', ncol=3,
              bbox=(1.0, 0.995), handlelength=1.4, handleheight=0.8, columnspacing=1.0)
fs.letter(fig, 0.0, 2.5, 'a')
axb = violins(fs.A(fig, X0, 63.0, AW, 34.0), 'relatedness', 'b')
axb.text(0.006, 0.97, 'Relatedness-based partitions', transform=axb.transAxes, ha='left', va='top', fontsize=S, fontweight='bold')
fs.letter(fig, 0.0, 56.5, 'b')

axc = fs.A(fig, X0, 117.0, AW, 32.0)
DSC = [('Rice210', 'Rice210', 'rice'), ('HZAU_leaf', 'HZAU leaf', 'rice'), ('HZAU_grain', 'HZAU grain', 'rice'), ('IPK', 'IPK', 'canola'),
       ('RIPR_leaf', 'RIPR', 'canola')]
FAM_ORDER = ['LIN-GT', 'LIN-G', 'ENET', 'WK', 'KRR']
FLAB = {'LIN-G': 'Linear\nG', 'LIN-GT': 'Linear\nG+T', 'ENET': 'Elastic\nnet', 'WK': 'Weighted\nkernel', 'KRR': 'Kernel\nridge'}
cur = 0.0; xt, xl = [], []
for ds, lab, crop in DSC:
    g = P[P.dataset == ds]
    fams = [f for f in FAM_ORDER if (g.selected_family == f).any()]
    start = cur
    for f in fams:
        sel = {'dataset': ds, 'selected_family': f}
        gg = fs.select(P, sel)
        sig = gg[~gg.no_predictive_signal.astype(bool)]; ns_ = gg[gg.no_predictive_signal.astype(bool)]
        xj = lambda d_: cur + np.array([fs.jitter(ds, f, t, w=0.30) for t in d_.target])
        v1 = sl.rec(N, 'c', f'{lab} {f}: r, models with signal', sig.r_random.values, '11a_final_models', 'r_random',
                    sel={**sel, 'no_predictive_signal': False}, how='array')
        sl.dense(axc, xj(sig), v1, fs.FAMILY_EDGE[f], s=6 if len(gg) > 100 else 9, alpha=0.5 if len(gg) > 100 else 0.75)
        if len(ns_):
            v2 = sl.rec(N, 'c', f'{lab} {f}: r, models without predictive signal', ns_.r_random.values, '11a_final_models', 'r_random',
                        sel={**sel, 'no_predictive_signal': True}, how='array')
            axc.scatter(xj(ns_), v2, s=9, fc=fs.ALARM, ec=fs.edge(fs.ALARM, 18), lw=1.0, zorder=4, rasterized=True)
        md = sl.rec(N, 'c', f'{lab} {f}: median r', float(np.median(gg.r_random)), '11a_final_models', 'r_random', sel=sel, how='median')
        axc.plot([cur - 0.38, cur + 0.38], [md, md], color=INK, lw=1.8, zorder=5, solid_capstyle='butt')
        n_ = sl.rec(N, 'c', f'{lab} {f}: models', int(len(gg)), '11a_final_models', 'r_random', sel=sel, how='count', text=f'{len(gg)}',
                    fmt='.0f')
        k_ = sl.rec(N, 'c', f'{lab} {f}: models without predictive signal', int(len(ns_)), '11a_final_models', 'no_predictive_signal',
                    sel=sel, how='count_true', text=f'{len(ns_)}', fmt='.0f')
        axc.text(cur, -0.035, f'{n_}', transform=axc.get_xaxis_transform(), ha='center', va='top', fontsize=T)
        axc.text(cur, -0.115, f'{k_}', transform=axc.get_xaxis_transform(), ha='center', va='top', fontsize=T)
        xt.append(cur); xl.append(FLAB[f]); cur += 1.0
    sl.crop_band(axc, start - 0.5, cur - 0.5, crop, text=lab)
    cur += 0.30
axc.set_xticks(xt); axc.set_xticklabels(xl, linespacing=1.0); axc.tick_params(axis='x', length=0, pad=19)
axc.set_xlim(-0.6, cur - 0.70); axc.set_ylim(-0.5, 1.0); axc.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
sl.ref_h(axc, 0)
axc.set_ylabel('Accuracy of the final models\n(Pearson r, random split)')
XROW = -0.6 - 1.0 * (cur - 0.70 + 0.6) / AW      # row labels end 1 mm left of the axis (v1.3f: 'not predictable' is longer than 'no signal')
axc.text(XROW, -0.035, 'models', transform=axc.get_xaxis_transform(), ha='right', va='top', fontsize=T)
axc.text(XROW, -0.115, 'not predictable', transform=axc.get_xaxis_transform(), ha='right', va='top', fontsize=T)
fs.tidy(axc, 'y')
hs = [plt.Line2D([], [], marker='o', ls='', mfc=fs.ALARM, mec=fs.edge(fs.ALARM, 18), mew=1.0, ms=3.6,
                 label='no predictive ability (random-split cross-validated R² ≤ 0)'),
      plt.Line2D([], [], color=INK, lw=1.8, label='median')]
axc.legend(handles=hs, loc='lower right', bbox_to_anchor=(1.0, 1.10), ncol=2, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.1)
fs.letter(fig, 0.0, 106.5, 'c')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure1')
