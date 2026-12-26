# module figstyle.py (palette, sizes, rec registry, checks) and the house-style kernel hs_kernel.py (box fitting, contrast,
# colour-vision report). Nothing here changes figstyle: the supplementary figures use exactly the main-figure palette and sizes.
#
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle

import figstyle as fs
import hs_kernel as hk

FONT = fs.style()
B, S, T = fs.SIZES
INK = '#2E2E2E'
OUT_DIR = os.environ.get('SUPP_OUT', os.path.join(HERE, 'out'))


def WB(n):
    return f'SourceData_SupplementaryFigure{n}.xlsx'


def sd(n, sheet):
    """one sheet of SourceData_SupplementaryFigure<n>.xlsx"""
    return fs.sd(WB(n), sheet)


def rec(n, panel, element, value, sheet, column, sel=None, how='cell', text=None, fmt=None, note=''):
    """register a drawn or printed value of Supplementary Fig. S<n> (checked later by verify_supp.py)"""
    return fs.rec(f'S{n}', panel, element, value, sheet, column, sel=sel, how=how, text=text, fmt=fmt, wb=WB(n), note=note)


fmt = fs.fmt_num          # format with a true minus sign


# ------------------------------------------------------------------ colours added for the supplementary figures
# (main-figure palette unchanged; every new colour is checked in cvd_supp.py and listed on the proof palette page)
# Arabidopsis (independent population, S3, S6): muted plum, away from the three crop hues and darker than all of them
ARAB = '#906678'      # LCh(48, 20, 350): min CIEDE2000 to the crop fills and edges 15.6 (normal, deutan, protan)
ARAB_EDGE = fs.edge(ARAB)
# sweet corn metabolomics platforms (S4): two maize shades drawn as dense points (ochre = darker maize, dark brown) + marker shape
PLATFORM = {'LC-MS': fs.CROP_EDGE['maize'], 'GC-MS': fs.lch(30, 28, fs.to_lch(fs.CROP['maize'])[2] - 8)}
PLATFORM_MK = {'LC-MS': 'o', 'GC-MS': '^'}
PLATFORM_LAB = {'LC-MS': 'LC-MS (ochre circles)', 'GC-MS': 'GC-MS (dark brown triangles)'}
# gene-panel types (S10): one transcriptome (T) hue in three lightness steps + marker shapes
_TH = fs.to_lch(fs.LAYER['T'])[2]
PANELTYPE = {'permet': fs.lch(48, 36, _TH - 4), 'shared': fs.LAYER['T'], 'random': fs.lch(95, 4, _TH)}
PANELTYPE_EDGE = {'permet': fs.edge(PANELTYPE['permet'], 16), 'shared': fs.edge(fs.LAYER['T']), 'random': fs.lch(62, 22, _TH)}
PANELTYPE_MK = {'permet': 'o', 'shared': 's', 'random': 'D'}
PANELTYPE_LAB = {'permet': 'Selected, one panel per metabolite', 'shared': 'Selected, one shared panel',
                 'random': 'Random genes (mean of 20 draws)'}
# rice subpopulations (S13d LD decay): two rice shades
_RH = fs.to_lch(fs.CROP['rice'])[2]
RICE_SUB = {'indica': fs.lch(40, 30, _RH), 'japonica': fs.CROP['rice'], 'Rice210': fs.lch(56, 28, _RH)}
RICE_SUB_EDGE = {k: fs.edge(v, 18) for k, v in RICE_SUB.items()}
# condition matrix (S13f): teal (the 'improved' hue) for met / partly met, light coral (the 'worse' hue) for not met, pale band for
# not tested; black text on every fill (contrast >= 6.6), min CIEDE2000 11.3 in normal, deutan and protan vision
_VH = fs.to_lch(fs.VERDICT['improved'])[2]; _WH = fs.to_lch(fs.VERDICT['worse'])[2]
MATRIX = {'yes': fs.lch(60, 26, _VH), 'partial': fs.lch(78, 14, _VH), 'no': fs.lch(72, 22, _WH), 'untested': fs.BAND}
MATRIX_LAB = {'yes': 'Condition met / pattern holds', 'partial': 'Partly met / weaker', 'no': 'Not met / not supported',
              'untested': 'Not tested / not testable'}


# map before comparing the printed text with the cell.
DISPLAY_WORDING = {'(3/9 targets)': '(3/9 traits)'}


def display(txt):
    """a Source Data text cell in the wording of the figure"""
    for a, b in DISPLAY_WORDING.items():
        txt = txt.replace(a, b)
    return txt


def crop_of(ds):
    """crop of a dataset key used anywhere in the supplementary source tables"""
    d = str(ds)
    if d in fs.DS_CROP:
        return fs.DS_CROP[d]
    low = d.lower()
    if any(k in low for k in ('cubic', 'widiv', 'amp', 'g282', 'goodman', 'maize', 'sweet', 'corn')):
        return 'maize'
    if any(k in low for k in ('rice', 'hzau', 'flagleaf', 'flag_leaf', 'matsuda', 'indica', 'japonica')):
        return 'rice'
    if any(k in low for k in ('ipk', 'ripr', 'canola')):
        return 'canola'
    if 'katz' in low or 'arabid' in low:
        return 'arabidopsis'
    raise KeyError(ds)


def ccol(crop):
    return ARAB if crop == 'arabidopsis' else fs.CROP[crop]


def cedge(crop):
    return ARAB_EDGE if crop == 'arabidopsis' else fs.CROP_EDGE[crop]


# ------------------------------------------------------------------ drawing helpers
def points(ax, x, y, fc, ec=None, s=None, marker='o', z=3, **kw):
    """edged coloured points (house style: pastel fill + 1-pt darker edge of the same hue)"""
    return ax.scatter(x, y, s=s or fs.MS['point'], marker=marker, fc=fc, ec=ec or fs.edge(fc), lw=1.0, zorder=z, **kw)


def dense(ax, x, y, colour, s=None, alpha=0.55, z=2, marker='o'):
    """many points: no outline (an outline >= 1 pt would turn small points into dark rings); darker same-hue fill"""
    return ax.scatter(x, y, s=s or fs.MS['dense'], marker=marker, color=colour, alpha=alpha, lw=0, zorder=z, rasterized=True)


def forest(ax, y, est, lo, hi, fc, ec=None, marker='o', s=None, open_=False, z=3, lw=1.2):
    """estimate with interval: line in the darker edge colour, point filled (or open = white fill)"""
    ec = ec or fs.edge(fc)
    ax.plot([lo, hi], [y, y], color=ec, lw=lw, zorder=z - 1, solid_capstyle='butt')
    ax.scatter([est], [y], s=s or fs.MS['summary'], marker=marker, fc='white' if open_ else fc, ec=ec, lw=1.0, zorder=z)


def ref_v(ax, x, ls=(0, (3, 2))):
    ax.axvline(x, color=fs.REF, lw=1.0, ls=ls, zorder=1.2)


def ref_h(ax, y, ls=(0, (3, 2))):
    ax.axhline(y, color=fs.REF, lw=1.0, ls=ls, zorder=1.2)


def one_to_one(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=1.2)


def crop_band(ax, x0, x1, crop, text=None, y=1.025, h=0.085, axes_coords=False):
    """GEG2P-style header band over a crop group (pale crop tint, crop-coloured rule), as in Fig. 1b;
    axes_coords=True: x0, x1 are axes fractions (use on log axes)"""
    tr = ax.transAxes if axes_coords else ax.get_xaxis_transform()
    fs.band(ax, x0, x1, text if text is not None else fs.CROP_LAB[crop], fs.CROP_TINT[crop], y=y, h=h, transform='axes' if axes_coords else 'x')
    ax.plot([x0, x1], [y, y], transform=tr, color=fs.CROP[crop], lw=1.4, clip_on=False, zorder=3, solid_capstyle='butt')


def row_band(ax, y, text, crop=None, x0_mm=None, ax_w_mm=None, fc=None):
    """header row inside a dot plot (tinted band across the axes plus the label space), as in Fig. 1e"""
    fc = fc or (fs.CROP_TINT[crop] if crop in fs.CROP_TINT else fs.BAND)
    bx0 = -x0_mm / ax_w_mm if x0_mm else 0.0
    ax.add_patch(Rectangle((bx0, y - 0.44), 1.0 - bx0, 0.88, fc=fc, lw=0, zorder=0, clip_on=False, transform=ax.get_yaxis_transform()))
    if crop in fs.CROP:
        ax.add_patch(Rectangle((bx0, y - 0.44), 0.025, 0.88, fc=fs.CROP[crop], lw=0, zorder=0.5, clip_on=False,
                               transform=ax.get_yaxis_transform()))
    ax.text(bx0 + 0.04, y, text, ha='left', va='center', fontsize=S, fontweight='bold', zorder=4, transform=ax.get_yaxis_transform())


def legend_points(ax, items, **kw):
    """legend of coloured points: items = [(label, fill, edge, marker), ...]"""
    hs = [plt.Line2D([], [], marker=m, ls='', mfc=f, mec=e, mew=1.0, ms=4.6, label=l) for l, f, e, m in items]
    kw.setdefault('handletextpad', 0.2); kw.setdefault('borderaxespad', 0.1)
    return ax.legend(handles=hs, **kw)


def ylabel_mm(fig, x_mm, y_mm, text, fontsize=None):
    W, H = fig.get_size_inches() * 25.4
    fig.text(x_mm / W, 1 - y_mm / H, text, rotation=90, ha='center', va='center', fontsize=fontsize or B)


# ------------------------------------------------------------------ save and check
def save(fig, n, name=None):
    """house-style finish: every text black, no white label boxes, strokes >= 1 pt, layout check, PDF + 600-dpi PNG"""
    name = name or f'FigureS{n}'
    hk.hs_finalize_text(fig, font=None, strip_white_boxes=True)
    fs.finalize_text(fig)
    fs.apply_line_floor(fig, fs.LINE_FLOOR)
    ov, out, small = fs.check_fig(fig, name)
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, name + '.pdf'))
    fig.savefig(os.path.join(OUT_DIR, name + '.png'), dpi=600)
    return dict(overlaps=len(ov), outside=len(out), below_6pt=len(small), thinnest_stroke=round(fs.thinnest_strokes(fig), 2))


def check(fig):
    """layout and style check with every count returned (figstyle.check_fig prints some of them only)"""
    import matplotlib as _mpl
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    skip = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim); eps = 1e-9 + 1e-6 * (hi - lo)
            for tk in axis.get_major_ticks():
                if not (lo - eps <= tk.get_loc() <= hi + eps):
                    skip.add(tk.label1); skip.add(tk.label2)
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(_mpl.text.Text)
             if t.get_text().strip() and t.get_visible() and t not in skip]
    ov = [(a.get_text()[:30], b.get_text()[:30]) for i, (a, ba) in enumerate(texts) for b, bb in texts[i + 1:] if ba.overlaps(bb)]
    W, H = fig.bbox.width, fig.bbox.height
    out = [t.get_text()[:30] for t, bb in texts if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1]
    small = [t.get_text()[:30] for t, _ in texts if t.get_fontsize() < 6.0 - 1e-6]
    fams = sorted({t.get_fontfamily()[0] if isinstance(t.get_fontfamily(), list) else t.get_fontfamily() for t, _ in texts})
    nonblack = [t.get_text()[:20] for t, _ in texts if mcolors.to_hex(t.get_color()) != '#000000']
    boxes = [t.get_text()[:20] for t, _ in texts if t.get_bbox_patch() is not None]
    on_pts = []
    for ax in fig.axes:
        pts = [c.get_offset_transform().transform(c.get_offsets()) for c in ax.collections
               if isinstance(c, _mpl.collections.PathCollection) and len(c.get_offsets())]
        if not pts:
            continue
        P = np.vstack(pts)
        for t in ax.texts:
            if t.get_text().strip() and t.get_visible():
                bb = t.get_window_extent(r)
                if np.any((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) & (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1)):
                    on_pts.append(t.get_text()[:30])
    sizes = sorted({round(t.get_fontsize(), 2) for t, _ in texts})
    res = dict(texts=len(texts), overlaps=len(ov), outside=len(out), below_6pt=len(small), sizes=sizes, fonts=fams,
               nonblack=len(nonblack), label_boxes=len(boxes), text_on_points=len(on_pts),
               thinnest_stroke=round(fs.thinnest_strokes(fig), 2), height_mm=round(fig.get_size_inches()[1] * 25.4, 1),
               width_mm=round(fig.get_size_inches()[0] * 25.4, 1))
    res['_detail'] = dict(overlaps=ov[:20], outside=out[:10], small=small[:10], text_on_points=on_pts[:10], nonblack=nonblack[:10])
    return res


def save_checked(fig, n, name=None):
    """finish (black text, no label boxes, 1-pt floor), check, save PDF + 600-dpi PNG; returns the check dict"""
    name = name or f'FigureS{n}'
    hk.hs_finalize_text(fig, font=None, strip_white_boxes=True)
    fs.finalize_text(fig)
    fs.apply_line_floor(fig, fs.LINE_FLOOR)
    res = check(fig)
    print(f'[{name}] ' + ' '.join(f'{k}={v}' for k, v in res.items() if k != '_detail'))
    for k, v in res['_detail'].items():
        for x in v:
            print(f'   {k}: {x}')
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, name + '.pdf'))
    fig.savefig(os.path.join(OUT_DIR, name + '.png'), dpi=600)
    return res


def scatter_panel(ax, x, y, crop, s=None, alpha=None, pad=0.05, top_room=0.42, dense_n=150):
    """E_D-style scatter: coloured points (dense, no outline above dense_n points), dashed y = x, square-ish limits with
    free room at the top-left for the label block; returns (lo, hi)"""
    n = len(x)
    if n > dense_n:
        dense(ax, x, y, cedge(crop), s=s or 4, alpha=alpha or 0.45)
    else:
        dense(ax, x, y, cedge(crop), s=s or 7, alpha=alpha or 0.8)
    hi = max(np.nanmax(x), np.nanmax(y)) * (1 + pad)
    lo = min(0.0, np.nanmin(y)) - 0.02
    one_to_one(ax, 0, hi)
    ax.set_xlim(-0.02, hi); ax.set_ylim(lo, hi + top_room * (hi - lo))
    ax.set_yticks([v for v in ax.get_yticks() if lo - 1e-9 <= v <= hi + 1e-9])
    return lo, hi


def crop_marks(ax, ys, crops, ax_w_mm, x_mm=-2.5, w_mm=1.4, h=0.64, label_pad_mm=3.4):
    """small crop-coloured tags left of the y axis (as Fig. 1c), placed in mm; y ticks hidden and labels moved clear of the tags"""
    for y, c in zip(ys, crops):
        ax.add_patch(Rectangle((x_mm / ax_w_mm, y - h / 2), w_mm / ax_w_mm, h, transform=ax.get_yaxis_transform(), fc=ccol(c), ec=cedge(c),
                               lw=1.0, clip_on=False, zorder=2))
    ax.tick_params(axis='y', length=0, pad=label_pad_mm / 25.4 * 72)
