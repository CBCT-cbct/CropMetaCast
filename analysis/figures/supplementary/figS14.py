"""Reproduce the article figure from the corresponding Source Data tables."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
code_dir = 'figwork' if os.path.isdir(os.path.join(here, '..', 'figwork')) else 'main'
sys.path.insert(0, os.path.join(here, '..', code_dir, '_article'))
import supplib as sl
from supplib import fs, np, plt, mpl, Rectangle, B, S, T, INK
import figicons as fi

N = 14
MI = sl.sd(N, 'model_index_v10'); CD = sl.sd(N, 'S89_example_card_v10')
SH = 'model_index_v10'; SC = 'S89_example_card_v10'


def cnt(element, sel, text, how='count', col='model_id'):
    v = int(len(fs.select(MI, sel))) if how == 'count' else None
    if how == 'notna':
        v = int(MI[col].notna().sum()); how = 'notna_count'
    if how == 'sum_true':
        v = int(fs.select(MI, sel)[col].astype(bool).sum()); how = 'count_true'
    return sl.rec(N, 'a', element, v, SH, col, sel=sel, how=how, text=text, fmt=',.0f')


def card(key, fmt_=None, text=None):
    v = CD.loc[CD.key == key, 'value'].iloc[0]
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
        v = float(v)
    return sl.rec(N, 'b', key, v, SC, 'value', sel={'key': key}, text=text, fmt=fmt_)


# ----------------------------------------------------------------------------------------- counts (PlantMPA model index)
n_all = int(len(MI)); n_int = int(MI.interval_q90.notna().sum())
n_rice = int(len(fs.select(MI, {'species': 'rice', 'is_fallback': False}))); n_can = int(len(fs.select(MI, {'species': 'canola', 'is_fallback': False})))
n_mz = int(len(fs.select(MI, {'species': 'maize', 'is_fallback': False}))); n_fb = int(len(fs.select(MI, {'dataset': 'Rice210', 'is_fallback': True})))
n_t = int(len(fs.select(MI, {'dataset': 'CUBIC_leaf', 'is_fallback': True}))); n_ns = int(MI.no_predictive_signal.astype(bool).sum())
L1 = f'{n_all:,} models; {n_int:,} with 90% intervals'
L2 = f'{n_rice:,} rice, {n_can} canola and {n_mz} maize models'
L3 = f'+ {n_fb} Rice210 G-only backup models'
L4 = f'+ {n_t} maize leaf T-only alternatives (no interval)'
cnt('models', {}, L1); sl.rec(N, 'a', 'models with a 90% interval', n_int, SH, 'interval_q90', how='notna_count', text=L1, fmt=',.0f')
cnt('rice production models', {'species': 'rice', 'is_fallback': False}, L2); cnt('canola production models', {'species': 'canola', 'is_fallback': False}, L2)
cnt('maize models', {'species': 'maize', 'is_fallback': False}, L2); cnt('Rice210 G-only fallbacks', {'dataset': 'Rice210', 'is_fallback': True}, L3)
cnt('maize leaf T-only alternatives', {'dataset': 'CUBIC_leaf', 'is_fallback': True}, L4)
assert n_rice + n_can + n_mz + n_fb == n_int and n_int + n_t == n_all
NS = f'No predictive ability (random-split CV R² ≤ 0;'
NS2 = f'{n_ns} models): training mean and a warning'
sl.rec(N, 'a', 'models without predictive signal', n_ns, SH, 'no_predictive_signal', how='count_true', text=NS2, fmt='.0f')
ref = card('coverage_refuse_below', '.2f', None); warn = card('coverage_warn_below', '.2f', None)
pct = card('relatedness_percentile', '.0f', None)
A1 = f'Feature coverage: refuse below {ref:.2f}, warn below {warn:.2f}'
A2 = f'Relatedness to the training lines: warn below'
A3 = f'the {pct:.0f}th percentile of leave-one-out values'
for k_, v_, t_ in (('coverage_refuse_below', ref, A1), ('coverage_warn_below', warn, A1), ('relatedness_percentile', pct, A3)):
    sl.rec(N, 'a', f'{k_} (printed)', v_, SC, 'value', sel={'key': k_}, text=t_, fmt='.2f' if 'coverage' in k_ else '.0f')
assert card('T_coverage_refuse_below') == ref and card('T_coverage_warn_below') == warn

REL = CD.loc[CD.key == 'release', 'value'].iloc[0]      # from card_version of the example card (the same on every card of the release)

# =====================================================================================  a: workflow
PAD = 2.6; LH = 3.3; LH_IN = 4.0; XC = 44.0; GAP = 4.2
# lines: (layer, text). In the input box, 'G' / 'T' = line with its swatch, None = continuation line under the text of the line above,
# 'flush' = line at the left text margin of the box (it holds for both layers). In the other boxes every line starts at the margin.
LEV = float(CD.loc[CD.key == 'interval_level', 'value'].iloc[0])      # level of the prediction intervals (0.9)
W1 = 'One workbook for all usable models:'
W2 = f'predictions, {LEV:.0%} bounds, metabolites, lines'
boxes = [
    ('in', None, [('G', 'Genotypes (G):'), (None, 'VCF, BCF, PLINK, HapMap, table or raw reads'),
                  ('T', 'Transcriptome (T), if the model uses it:'), (None, 'expression matrix or RNA-seq reads'),
                  ('flush', 'matched to the model features; line names from the files')]),
    ('reg', f'Model repository (release {REL})', [(None, L1), (None, L2), (None, L3), (None, L4)]),
    ('app', 'Input checks', [(None, A1), (None, A2), (None, A3)]),
    ('mod', 'Per-metabolite model', [(None, 'selected model type, fitted on all lines')]),
    ('out', 'Outputs', [(None, 'Predicted level and 90% prediction interval'), (None, 'Cross-validated accuracy (r, R²)'), (None, NS), (None, NS2),
                        (None, W1), (None, W2)]),
]
sl.rec(N, 'a', 'release (printed in the title of the repository box)', REL, SC, 'value', sel={'key': 'release'}, text=REL)
sl.rec(N, 'a', 'level of the bounds written to the workbook (printed)', LEV, SC, 'value', sel={'key': 'interval_level'}, text=W2, fmt='.0%')
SW = 3.0      # G / T swatch size
box_h = lambda key, title, lines: ((1 if title else 0) + len(lines)) * (LH_IN if key == 'in' else LH) + 2.4
STACK = sum(box_h(*b) for b in boxes) + GAP * (len(boxes) - 1)
CH = STACK + 2.4                                                     # canvas height: the boxes end 2.4 mm above the canvas bottom, as before
H_MM = 6.0 + CH + 2.0
fig = fs.newfig(H_MM)
ax = fs.canvas(fig, 0.0, 6.0, 84.0, CH)
indent = lambda key, lay: (SW + 1.6) if (lay in ('G', 'T') or (key == 'in' and lay is None)) else 0.0
geo = []
y = CH
for key, title, lines in boxes:
    wt = fs.text_mm(ax, title, S, weight='bold')[0] if title else 0.0
    wl = max(fs.text_mm(ax, t, T)[0] + indent(key, lay) for lay, t in lines)
    extra = 9.0 if key == 'mod' else 0.0
    w = max(wt, wl) + 2 * PAD + extra
    lh = LH_IN if key == 'in' else LH
    h = box_h(key, title, lines)
    geo.append((key, title, lines, XC - w / 2, y - h, w, h, extra, lh)); y -= h + GAP
for key, title, lines, x0, y0, w, h, extra, lh in geo:
    fc = 'white' if key in ('mod',) else fs.BAND
    sl.fs.rbox(ax, x0, y0, w, h, fc=fc, ec=INK if key == 'mod' else 'none', lw=1.0, r=1.4, z=1)
    yy = y0 + h - 1.2 - lh / 2
    tx = x0 + PAD + extra
    if key == 'mod':
        fi.icon_card(ax, x0 + PAD, y0 + h / 2 - 3.2, 6.0, 6.4)
    if title:
        ax.text(tx, yy, title, ha='left', va='center', fontsize=S, fontweight='bold', zorder=3); yy -= lh
    for lay, t in lines:
        if lay in ('G', 'T'):
            ax.add_patch(Rectangle((tx, yy - SW / 2), SW, SW, fc=fs.LAYER[lay], ec=fs.LAYER_EDGE[lay], lw=1.0, zorder=3))
            ax.text(tx + SW / 2, yy, lay, ha='center', va='center', fontsize=T, fontweight='bold', zorder=4)
            ax.text(tx + SW + 1.6, yy, t, ha='left', va='center', fontsize=T, zorder=3)
        else:
            ax.text(tx + indent(key, lay), yy, t, ha='left', va='center', fontsize=T, zorder=3)
        yy -= lh
for (k1, _, _, xa, ya, wa, ha, _, _), (k2, _, _, xb, yb, wb, hb, _, _) in zip(geo[:-1], geo[1:]):
    fs.arrow(ax, XC, ya - 0.6, XC, yb + hb + 0.6, lw=1.0, ms=6)
fs.letter(fig, 0.0, 2.0, 'a')

r2 = card('R2_random', '.3f'); lo = card('R2_random_repeat_low', '.3f'); hi = card('R2_random_repeat_high', '.3f')
r2g = card('R2_genetic', '.3f'); lev = card('interval_level', '.0%'); hw = card('interval_halfwidth', '.2f'); cov = card('interval_coverage', '.3f')
nres = card('interval_n', '.0f'); thr = card('relatedness_threshold', '.2f'); nsig = card('no_predictive_signal')
ROWS = [('Card id', card('card_id')), ('Species', card('species')), ('Population', card('population')), ('Tissue', card('tissue')),
        ('Target', card('target')), ('Input layers', card('input_layers')), ('Model', card('model')),
        ('Cross-validated R², random folds', f'{r2:.3f} (two repeats: {lo:.3f}, {hi:.3f})'),
        ('Cross-validated R², relatedness', f'{r2g:.3f} (one run)'),
        ('Prediction interval', f'{lev:.0%}, half-width {hw:.2f} (units of the training values)'),
        ('Interval coverage in CV', f'{cov:.3f} (n = {nres:.0f})'),
        ('Feature coverage thresholds', f'refuse below {ref:.2f}, warn below {warn:.2f}'),
        ('Relatedness check', f'below the {pct:.0f}th percentile of leave-one-out (r = {thr:.2f})'),
        ('Predictive ability', 'yes (random-split CV R² > 0)' if not nsig else 'no: training mean returned'),
        ('Lines it can be used for', card('lines_usable')),
        ('External validation', card('external_validation'))]
I_EXT = len(ROWS) - 1; I_LINES = len(ROWS) - 2
for key, v_, t_, f_ in (('R2_random', r2, ROWS[7][1], '.3f'), ('R2_random_repeat_low', lo, ROWS[7][1], '.3f'), ('R2_random_repeat_high', hi, ROWS[7][1], '.3f'),
                        ('R2_genetic', r2g, ROWS[8][1], '.3f'), ('interval_level', lev, ROWS[9][1], '.0%'), ('interval_halfwidth', hw, ROWS[9][1], '.2f'),
                        ('interval_coverage', cov, ROWS[10][1], '.3f'), ('interval_n', nres, ROWS[10][1], '.0f'), ('coverage_refuse_below', ref, ROWS[11][1], '.2f'),
                        ('coverage_warn_below', warn, ROWS[11][1], '.2f'), ('relatedness_percentile', pct, ROWS[12][1], '.0f'),
                        ('relatedness_threshold', thr, ROWS[12][1], '.2f')):
    sl.rec(N, 'b', f'{key} (printed)', v_, SC, 'value', sel={'key': key}, text=t_, fmt=f_)
for k_, t_ in (('card_id', 0), ('species', 1), ('population', 2), ('tissue', 3), ('target', 4), ('input_layers', 5), ('model', 6),
               ('lines_usable', I_LINES), ('external_validation', I_EXT)):
    sl.rec(N, 'b', f'{k_} (printed)', ROWS[t_][1], SC, 'value', sel={'key': k_}, text=ROWS[t_][1])
sl.rec(N, 'b', 'release (printed in the card title)', REL, SC, 'value', sel={'key': 'release'}, text=REL)
RH = 5.4; top = CH
# amount (rounded up to 0.5 mm) and keeps its right end at 178 mm.
XV = 2.6 + max(fs.text_mm(ax, f_, T, weight='bold')[0] for f_, _ in ROWS) + 3.0
V_MAX = max(fs.text_mm(ax, str(v_), T, style='italic' if f_ == 'Species' else 'normal')[0] for f_, v_ in ROWS)
BW = max(88.0, np.ceil((XV + V_MAX + 1.6) * 2) / 2)
BX0 = 178.0 - BW
bx = fs.canvas(fig, BX0, 6.0, BW, CH)
bx.add_patch(Rectangle((0, top - RH - 0.6), BW, RH + 0.6, fc=fs.CROP_TINT['rice'], ec='none', zorder=0))
bx.add_patch(Rectangle((0, top - RH - 0.6), 1.2, RH + 0.6, fc=fs.CROP['rice'], ec='none', zorder=0.5))
bx.text(2.6, top - (RH + 0.6) / 2, f'Model card: {card("card_id")} (release {REL})', ha='left', va='center', fontsize=S, fontweight='bold')
y0 = top - RH - 0.6
for i, (f_, v_) in enumerate(ROWS):
    yb = y0 - (i + 1) * RH
    if i % 2 == 0:
        bx.add_patch(Rectangle((0, yb), BW, RH, fc=fs.BAND, ec='none', zorder=0))
    bx.text(2.6, yb + RH / 2, f_, ha='left', va='center', fontsize=T, fontweight='bold')
    bx.text(XV, yb + RH / 2, str(v_), ha='left', va='center', fontsize=T, fontstyle='italic' if f_ == 'Species' else 'normal')
bx.plot([0, BW], [y0 - len(ROWS) * RH, y0 - len(ROWS) * RH], color='#6E6E6E', lw=1.0)
fs.letter(fig, BX0 - 4.0, 2.0, 'b')
GEOM = dict(height_mm=H_MM, stack_mm=STACK, card_x0_mm=BX0, card_width_mm=BW, label_column_mm=XV, longest_value_mm=V_MAX,
            boxes={k: dict(x0=round(x0, 2), w=round(w, 2), top_from_fig_top=round(6.0 + CH - (y0 + h), 2), h=round(h, 2)) for k, _, _, x0, y0, w, h, _, _ in geo})

if __name__ == '__main__':
    sl.OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
    sl.save_checked(fig, N, name='SupplementaryFigure14')
