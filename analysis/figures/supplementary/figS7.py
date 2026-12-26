import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK

N = 7
RC = sl.sd(N, 'S72_class_submodel_verdict_c'); MC = sl.sd(N, 'S73_module_contributions')
H_MM = 74
fig = fs.newfig(H_MM)
VK = [('improved_r12', 'improved'), ('unclear_r12', 'no clear change'), ('worse_r12', 'worse')]
LAB = {'P1': 'Full-module sub-model\nvs reference model', 'P2': 'Sub-model chosen by nested CV\nvs reference model',
       'P3': 'Full-module sub-model\nvs earlier stacked ensemble', 'P4': 'Module-removal tests', 'P5': 'Cleaned trait values\nvs reference'}

# =====================================================================================  a
axa = fs.A(fig, 46.0, 12.0, 52.0, 52.0)
rows = list(RC.itertuples())
for i, r in enumerate(rows):
    y = len(rows) - 1 - i; left = 0.0
    n = sl.rec(N, 'a', f'{r.test}: tests', int(r.n), 'S72_class_submodel_verdict_c', 'n', sel={'test': r.test}, text=f'{LAB[r.test].replace(chr(10), " ")} (n = {int(r.n)})', fmt='.0f')
    for col, vk in VK:
        v = sl.rec(N, 'a', f'{r.test}: {vk}', int(getattr(r, col)), 'S72_class_submodel_verdict_c', col, sel={'test': r.test}, text=str(int(getattr(r, col))), fmt='.0f')
        w = 100.0 * v / n
        if v > 0:
            axa.barh(y, w, left=left, height=0.62, color=fs.VERDICT[vk], ec=fs.VERDICT_EDGE[vk], lw=1.0, zorder=2)
            if w / 100 * 52.0 >= 4.0:
                axa.text(left + w / 2, y, str(v), ha='center', va='center', fontsize=T, zorder=4)
            else:                       # narrow segment: count above it
                axa.text(left + w / 2, y + 0.33, str(v), ha='center', va='bottom', fontsize=T, zorder=4)
        left += w
axa.set_yticks([len(rows) - 1 - i for i in range(len(rows))])
axa.set_yticklabels([f'{LAB[r.test]} (n = {int(r.n)})' for r in rows], linespacing=1.0)
axa.tick_params(axis='y', length=0)
axa.set_xlim(0, 100); axa.set_ylim(-0.6, len(rows) - 0.25); axa.set_xlabel('Tests (%), judged on R²')
fs.box_legend(axa, [(lab, fs.VERDICT[k], fs.VERDICT_EDGE[k]) for _, k in VK for lab in [k]], loc='lower left', ncol=3, bbox=(-0.02, 1.0),
              handlelength=1.3, handleheight=0.8, columnspacing=1.0)
fs.letter(fig, 0.0, 3.0, 'a')

# =====================================================================================  b
MODS = ['M_T', 'M_Gext', 'M_L2', 'M_AMP', 'M_PC', 'M_fam', 'M_GWAS', 'M_SEG', 'M_LOCI', 'M_nonlin']
MLAB = {'M_T': 'Transcriptome (T)', 'M_Gext': 'Extended genotype', 'M_L2': 'Run-day-cleaned values', 'M_AMP': 'AMP external loci',
        'M_PC': 'PlantCaduceus prior', 'M_fam': 'Linear alternative model', 'M_GWAS': 'Within-fold GWAS effects', 'M_SEG': 'Within-fold segment weights',
        'M_LOCI': 'All large-effect loci', 'M_nonlin': 'Non-linear module'}
VMAP = {'改善': 'improved', '无明确变化': 'no clear change', '变差': 'worse'}
axb = fs.A(fig, 140.0, 12.0, 37.0, 52.0)
for i, m in enumerate(MODS):
    y = len(MODS) - 1 - i
    for vz, vk in VMAP.items():
        sel = {'module': m, 'unique_verdict_r12': vz}; g = fs.select(MC, sel)
        if len(g) == 0:
            continue
        v = sl.rec(N, 'b', f'{m} ({vk}): unique contribution', g['unique'].values, 'S73_module_contributions', 'unique', sel=sel, how='array')
        yj = y + np.array([fs.jitter(m, t, sch, w=0.22) for t, sch in zip(g.target, g.scheme)])
        axb.scatter(v, yj, s=12, fc=fs.VERDICT[vk], ec=fs.VERDICT_EDGE[vk], lw=1.0, zorder=3 if vk != 'no clear change' else 2)
    md = sl.rec(N, 'b', f'{m}: median unique contribution', float(np.median(fs.select(MC, {'module': m})['unique'])), 'S73_module_contributions',
                'unique', sel={'module': m}, how='median')
    axb.plot([md, md], [y - 0.36, y + 0.36], color=INK, lw=1.8, zorder=4, solid_capstyle='butt')
sl.ref_v(axb, 0)
axb.set_yticks(range(len(MODS))); axb.set_yticklabels([MLAB[m] for m in MODS][::-1]); axb.tick_params(axis='y', length=0)
axb.set_ylim(-0.6, len(MODS) - 0.4); axb.set_xlabel('Unique contribution (ΔR²)')
fs.tidy(axb, 'x')
hs = [plt.Line2D([], [], color=INK, lw=1.8, label='median')]
axb.legend(handles=hs, loc='lower right', bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2, handlelength=1.2)
fs.letter(fig, 104.0, 3.0, 'b')

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(here, "out")
    sl.save_checked(fig, N, name='SupplementaryFigure7')
