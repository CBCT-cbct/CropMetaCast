# kernel.py -- house-style helpers for journal figures (Nature-family, 180 mm): colour maths, colour-vision and
# contrast checks, millimetre layout, text-fitted schematic boxes, layout checks, number ledger. All names start with hs_.
# matplotlib is imported inside the functions.
import os
import itertools
import numpy as np

HS_SRGB_TO_XYZ = [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]
HS_D65_WHITE = [0.95047, 1.0, 1.08883]
# Machado, Oliveira & Fernandes (2009), severity 1.0, applied to linear RGB
HS_CVD_MACHADO_2009 = {
    'protan': [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    'deutan': [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    'tritan': [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}
HS_SIZES = (7.0, 6.5, 6.0)          # pt: axis labels/titles, legends/annotations, tick labels (floor 6 pt)
HS_LETTER_PT = 7.0                  # panel letters, bold lower case
HS_LINE_FLOOR = 1.0                 # pt, thinnest visible stroke
HS_LW = {'axis': 1.0, 'data': 1.2, 'thin': 1.0, 'ref': 1.0, 'errbar': 1.0, 'median': 1.8, 'edge': 1.0, 'schematic': 1.0}
HS_MS = {'point': 18, 'dense': 7, 'summary': 34, 'summary_large': 46}   # scatter sizes, pt^2
HS_MM = 0.03937007874015748         # inches per mm
HS_W_DOUBLE = 180.0                 # mm, double column
HS_W_SINGLE = 88.0                  # mm, single column
HS_MAX_H = 170.0                    # mm (about 185 mm allowed when the legend is under 300 words)
HS_NEUTRAL = {'grid': '#E6E6E6', 'band': '#F3F3F1', 'ref': '#6E6E6E', 'neutral': '#9A9A9A', 'ink': '#2E2E2E'}
# low-saturation macaron palette of paper 1; fills that carry black text must reach contrast >= 4.5
HS_MACARON = {
    'CROP': {'maize': '#FACD97', 'rice': '#7CB1DC', 'canola': '#72A177'},
    'LAYER': {'G': '#C9D0F6', 'T': '#F5A5B7', 'GT': '#836E9F'},
    'SPLIT': {'random': '#F2E08B', 'relatedness': '#B5885D'},
    'VERDICT': {'improved': '#56A8A9', 'no clear change': '#D4D4D4', 'worse': '#E78E85'},
    'CLASS': {'primary': '#4C8681', 'other specialised': '#F5BAEC', 'flavonoid': '#EDD994'},
    'GLS': {'aliphatic': '#4F7C54', 'indolic': '#7FAE83', 'aromatic': '#B7E2BA'},
    'FAMILY': {'LIN-G': '#C9D0F6', 'LIN-GT': '#836E9F', 'ENET': '#72A49F', 'WK': '#CAEADA', 'KRR': '#E7BA7F'},
    'GROUP': {'linear': '#9DB3E3', 'nonlinear': '#E7BA7F'},
    'SINGLE': {'alarm': '#A4675D', 'meta': '#558B82', 'highlight': '#F2E08B', 'train': '#E3E8EE'}}


def hs_srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hs_linear_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def hs_lab(colour):
    """CIE L*a*b* (D65) of an sRGB colour"""
    import matplotlib.colors as mcolors
    rgb = np.array(mcolors.to_rgb(colour)) if not isinstance(colour, np.ndarray) else colour
    xyz = np.asarray(HS_SRGB_TO_XYZ) @ hs_srgb_to_linear(rgb) / np.asarray(HS_D65_WHITE)
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def hs_lch(L, C, h):
    """sRGB hex from CIE LCh(ab); chroma is reduced until the colour is inside the sRGB gamut"""
    import matplotlib.colors as mcolors
    for k in range(201):
        Cc = C * (1 - k / 200)
        a, b = Cc * np.cos(np.radians(h)), Cc * np.sin(np.radians(h))
        fy = (L + 16) / 116; f = np.array([fy + a / 500, fy, fy - b / 200])
        xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.asarray(HS_D65_WHITE)
        lin = np.linalg.solve(np.asarray(HS_SRGB_TO_XYZ), xyz)
        if (lin >= -1e-6).all() and (lin <= 1 + 1e-6).all():
            return mcolors.to_hex(hs_linear_to_srgb(lin))
    return mcolors.to_hex(hs_linear_to_srgb(np.clip(lin, 0, 1)))


def hs_to_lch(colour):
    L, a, b = hs_lab(colour)
    return L, float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)


def hs_simulate(colour, kind):
    """sRGB triple as seen with simulated deuteranopia / protanopia / tritanopia (Machado 2009, severity 1)"""
    import matplotlib.colors as mcolors
    rgb = np.array(mcolors.to_rgb(colour))
    return rgb if kind == 'normal' else hs_linear_to_srgb(np.asarray(HS_CVD_MACHADO_2009[kind]) @ hs_srgb_to_linear(rgb))


def hs_ciede2000(lab1, lab2):
    """CIEDE2000 colour difference (Sharma, Wu & Dalal 2005)"""
    L1, a1, b1 = lab1; L2, a2, b2 = lab2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2); Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dhp = 0.0 if C1p * C2p == 0 else (h2p - h1p if abs(h2p - h1p) <= 180 else (h2p - h1p - 360 if h2p > h1p else h2p - h1p + 360))
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbp = (h1p + h2p) / 2
    else:
        hbp = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-((hbp - 275) / 25) ** 2); RC = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    SL = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2); SC = 1 + 0.045 * Cbp; SH = 1 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2 * dth)) * RC
    return float(np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)))


def hs_edge(colour, dL=30.0):
    """darker edge of the same hue: L* - 30, chroma x 1.25 + 6 (used for 1-pt outlines, lines and error bars)"""
    import matplotlib.colors as mcolors
    if colour in ('none', None):
        return colour
    L, C, h = hs_to_lch(colour)
    if C < 4:                                   # neutral greys: plain darker grey
        v = max(0.0, (L - dL)) / 100
        return mcolors.to_hex(hs_linear_to_srgb(np.full(3, ((v * 100 + 16) / 116) ** 3 if v * 100 > 8 else v * 100 / 903.3)))
    return hs_lch(max(28.0, L - dL), C * 1.25 + 6, h)


def hs_contrast_with_black(colour):
    """WCAG contrast ratio of black text on the colour (>= 4.5 is legible)"""
    import matplotlib.colors as mcolors
    Y = float((np.asarray(HS_SRGB_TO_XYZ) @ hs_srgb_to_linear(np.array(mcolors.to_rgb(colour))))[1])
    return (Y + 0.05) / 0.05


def hs_cvd_pairs(colours):
    """for a dict name -> colour: minimum CIEDE2000 (normal, deutan, protan) and minimum |dL*| (greyscale)"""
    out = {}
    names = list(colours)
    for kind in ('normal', 'deutan', 'protan'):
        labs = {k: hs_lab(hs_simulate(colours[k], kind)) for k in names}
        out[kind] = min((hs_ciede2000(labs[a], labs[b]), a, b) for a, b in itertools.combinations(names, 2))
    Ls = {k: hs_lab(colours[k])[0] for k in names}
    out['greyscale_dL'] = min((abs(Ls[a] - Ls[b]), a, b) for a, b in itertools.combinations(names, 2))
    return out


def hs_axes_mm(fig, x, y, w, h, **kw):
    """axes from mm: x, y = left, top (mm from the figure's top-left corner); w, h in mm"""
    Wf, Hf = fig.get_size_inches() * 25.4
    return fig.add_axes([x / Wf, 1 - (y + h) / Hf, w / Wf, h / Hf], **kw)


def hs_canvas_mm(fig, x, y, w, h):
    """an invisible axes whose data units are millimetres (origin bottom-left), for schematics"""
    ax = hs_axes_mm(fig, x, y, w, h)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect('equal', adjustable='box'); ax.axis('off')
    return ax


def hs_letter(fig, x_mm, y_mm, ch):
    """bold lower-case panel letter at an absolute position (mm from the top-left corner)"""
    Wf, Hf = fig.get_size_inches() * 25.4
    fig.text(x_mm / Wf, 1 - y_mm / Hf, ch, fontsize=HS_LETTER_PT, fontweight='bold', ha='left', va='top')


def hs_rbox(ax, x, y, w, h, fc='white', ec='#9A9A9A', lw=1.0, r=1.0, z=1, ls='-'):
    from matplotlib.patches import FancyBboxPatch
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)
    ax.add_patch(p)
    return p


def hs_arrow(ax, x0, y0, x1, y1, color='#555555', lw=1.0, ms=6, style='-|>', rad=0.0, z=3):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f'arc3,rad={rad}', zorder=z, shrinkA=0, shrinkB=0))


def hs_thinnest_strokes(fig):
    """smallest visible stroke width (pt) among lines, spines, ticks, patch edges and collection edges"""
    import matplotlib as mpl
    w = []
    for ln in fig.findobj(mpl.lines.Line2D):
        if ln.get_visible() and ln.get_linestyle() not in ('None', '', ' ') and ln.get_linewidth() > 0:
            xy = ln.get_xydata()
            if len(xy) > 1:
                w.append(ln.get_linewidth())
        if ln.get_visible() and ln.get_marker() not in ('None', None, '', ' ') and ln.get_markeredgewidth() > 0:
            w.append(ln.get_markeredgewidth())
    bg = {fig.patch} | {ax.patch for ax in fig.axes}
    for p in fig.findobj(mpl.patches.Patch):
        if p in bg or not p.get_visible():
            continue
        ec = p.get_edgecolor()
        if p.get_linewidth() > 0 and ec is not None and ec[3] > 0:
            w.append(p.get_linewidth())
    for c in fig.findobj(mpl.collections.Collection):
        lw = np.atleast_1d(c.get_linewidths()); ec = c.get_edgecolor()
        if c.get_visible() and len(lw) and len(ec) and (np.asarray(ec)[:, 3] > 0).any():
            w.extend([x for x in lw if x > 0])
    return min(w) if w else float('nan')


def hs_apply_line_floor(fig, floor=1.0, include_markers=True):
    """raise every stroke thinner than `floor` (pt): lines, spines, ticks, patch edges, scatter/collection edges"""
    import matplotlib as mpl
    for ln in fig.findobj(mpl.lines.Line2D):
        if 0 < ln.get_linewidth() < floor:
            ln.set_linewidth(floor)
        if ln.get_marker() not in ('None', None, '', ' ') and 0 < ln.get_markeredgewidth() < floor:
            ln.set_markeredgewidth(floor)
    for ax in fig.axes:
        for sp in ax.spines.values():
            if sp.get_visible() and sp.get_linewidth() < floor:
                sp.set_linewidth(floor)
        ax.tick_params(which='both', width=max(floor, HS_LW['axis']))
    for p in fig.findobj(mpl.patches.Patch):
        ec = p.get_edgecolor()
        if p.get_linewidth() and 0 < p.get_linewidth() < floor and ec is not None and ec[3] > 0:
            p.set_linewidth(floor)
    if include_markers:
        for c in fig.findobj(mpl.collections.Collection):
            lw = np.atleast_1d(c.get_linewidths())
            if len(lw) and (lw > 0).any():
                c.set_linewidths(np.where((lw > 0) & (lw < floor), floor, lw))


def hs_check_fig(fig, name='', min_pt=6.0, ignore=()):
    """overlapping visible text, text outside the canvas, smallest font size, fonts, thinnest stroke"""
    import matplotlib.colors as mcolors
    import matplotlib as mpl
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    skip = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim); eps = 1e-9 + 1e-6 * (hi - lo)
            for tk in axis.get_major_ticks():
                if not (lo - eps <= tk.get_loc() <= hi + eps):
                    skip.add(tk.label1); skip.add(tk.label2)
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
             if t.get_text().strip() and t.get_visible() and t not in skip and t.get_text() not in ignore]
    ov = []
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1:]:
            if ba.overlaps(bb):
                ov.append((a.get_text()[:30], b.get_text()[:30]))
    W, H = fig.bbox.width, fig.bbox.height
    out = [t.get_text()[:30] for t, bb in texts if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1]
    sizes = sorted({round(t.get_fontsize(), 2) for t, _ in texts})
    small = [t.get_text()[:30] for t, _ in texts if t.get_fontsize() < min_pt - 1e-6]
    fams = sorted({t.get_fontfamily()[0] if isinstance(t.get_fontfamily(), list) else t.get_fontfamily() for t, _ in texts})
    nonblack = [t.get_text()[:20] for t, _ in texts if mcolors.to_hex(t.get_color()) != '#000000']
    thin = hs_thinnest_strokes(fig)
    # text over data points (labels no longer sit on white boxes)
    on_pts = []
    for ax in fig.axes:
        pts = [c.get_offset_transform().transform(c.get_offsets()) for c in ax.collections
               if isinstance(c, mpl.collections.PathCollection) and len(c.get_offsets())]
        if not pts:
            continue
        P = np.vstack(pts)
        for t in ax.texts:
            if t.get_text().strip() and t.get_visible():
                bb = t.get_window_extent(r)
                if np.any((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) & (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1)):
                    on_pts.append(t.get_text()[:30])
    print(f'[{name}] texts={len(texts)} overlaps={len(ov)} outside={len(out)} below_{min_pt}pt={len(small)} '
          f'sizes={sizes} fonts={fams} nonblack={len(nonblack)} thinnest_stroke={thin:.2f}pt text_on_points={len(on_pts)}')
    for o in on_pts[:10]:
        print('   text on points:', o)
    for o in ov[:20]:
        print('   overlap:', o)
    for o in out[:10]:
        print('   outside:', o)
    for o in small[:10]:
        print('   small:', o)
    return ov, out, small


def hs_apply_style(font='Arial'):
    """house rcParams: one sans font (Arial, else Liberation Sans / DejaVu Sans), 6-7 pt, all text black, 1-pt axes and
    ticks, no top/right spines, TrueType fonts in PDF; returns the font actually used"""
    import matplotlib as mpl
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    if font not in have:
        font = next((f for f in ('Arial', 'Liberation Sans', 'DejaVu Sans') if f in have), 'DejaVu Sans')
    b, s, t = HS_SIZES
    lw = HS_LW
    mpl.rcParams.update({
        'font.family': [font, 'DejaVu Sans'], 'font.size': b,
        'axes.labelsize': b, 'axes.titlesize': b, 'legend.fontsize': s, 'legend.title_fontsize': s,
        'xtick.labelsize': t, 'ytick.labelsize': t,
        'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
        'axes.edgecolor': 'black', 'axes.linewidth': lw['axis'], 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titlelocation': 'left', 'axes.titlepad': 3, 'axes.labelpad': 2.5,
        'xtick.major.width': lw['axis'], 'ytick.major.width': lw['axis'], 'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'xtick.minor.width': lw['axis'], 'ytick.minor.width': lw['axis'], 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'lines.linewidth': lw['data'], 'lines.markersize': 4.0, 'lines.markeredgewidth': 1.0, 'patch.linewidth': lw['edge'],
        'hatch.linewidth': 1.0, 'grid.linewidth': 1.0,
        'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.handletextpad': 0.4, 'legend.borderaxespad': 0.2,
        'legend.labelspacing': 0.3, 'legend.columnspacing': 0.9,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 300, 'figure.dpi': 150, 'savefig.bbox': 'standard', 'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
        'mathtext.fontset': 'custom', 'mathtext.rm': font, 'mathtext.it': font + ':italic', 'mathtext.bf': font + ':bold',
        'mathtext.sf': font, 'mathtext.tt': font, 'mathtext.default': 'it'})
    return font


def hs_newfig(h_mm, w_mm=180.0):
    """figure of w_mm x h_mm; warns above the 170-mm page height"""
    import matplotlib.pyplot as plt
    if h_mm > HS_MAX_H:
        print(f'note: {h_mm} mm is above {HS_MAX_H} mm (only acceptable with a legend under 300 words, max ~185 mm)')
    return plt.figure(figsize=(w_mm * HS_MM, h_mm * HS_MM))


def hs_text_mm(ax, s, fontsize, weight='normal', style='normal', linespacing=1.2, font=None):
    """(width, height) in mm of a text as it will be drawn (mathtext included)"""
    import matplotlib as mpl
    fig = ax.figure
    r = fig.canvas.get_renderer()
    if font is None:
        font = mpl.rcParams['font.family'][0]
    t = ax.text(0, 0, s, fontsize=fontsize, fontweight=weight, style=style, linespacing=linespacing, fontfamily=font)
    bb = t.get_window_extent(renderer=r)
    t.remove()
    return bb.width / fig.dpi * 25.4, bb.height / fig.dpi * 25.4


def hs_box_width(ax, texts, fontsize, pad=2.6, weight='normal', linespacing=1.2, extra=0.0):
    """width (mm) of a schematic box fitted to the widest of `texts`, equal padding both sides, plus `extra`
    (e.g. an icon or swatch and its gap)"""
    return max(hs_text_mm(ax, t, fontsize, weight=weight, linespacing=linespacing)[0] for t in texts) + 2 * pad + extra


def hs_strip_x(widths, gaps, total=180.0):
    """left x (mm) of each box in a row so that boxes plus gaps are centred on a strip `total` mm wide"""
    if len(gaps) != len(widths) - 1:
        raise ValueError('need len(widths) - 1 gaps')
    x = (total - (sum(widths) + sum(gaps))) / 2
    out = []
    for i, w in enumerate(widths):
        out.append(x)
        x += w + (gaps[i] if i < len(gaps) else 0.0)
    return out


def hs_lighten_for_black_text(colour, target=4.5, step=0.5, max_dL=25.0):
    """smallest L* increase (same hue and chroma) that gives black text a contrast >= target;
    returns (hex, L*, contrast) or None. Re-run hs_cvd_report afterwards."""
    L, C, h = hs_to_lch(colour)
    dL = 0.0
    while dL <= max_dL + 1e-9:
        c = hs_lch(L + dL, C, h)
        k = hs_contrast_with_black(c)
        if k >= target:
            return c, round(float(L + dL), 1), round(float(k), 2)
        dL += step
    return None


def hs_cvd_report(sets, threshold=10.0):
    """sets: {set name: {label: colour}} for colours a reader must tell apart in one panel.
    Minimum CIEDE2000 under normal, deuteranopic and protanopic vision, minimum greyscale dL*, pass flag"""
    rows = []
    for name, cols in sets.items():
        p = hs_cvd_pairs(cols)
        r = {'set': name, 'n_colours': len(cols)}
        for kind in ('normal', 'deutan', 'protan'):
            r['min_dE00_' + kind] = round(p[kind][0], 1)
            r['closest_' + kind] = p[kind][1] + ' / ' + p[kind][2]
        r['min_dL_greyscale'] = round(p['greyscale_dL'][0], 1)
        r['meets'] = min(r['min_dE00_' + k] for k in ('normal', 'deutan', 'protan')) >= threshold
        rows.append(r)
    try:
        import pandas as pd
        return pd.DataFrame(rows)
    except ImportError:
        return rows


def hs_finalize_text(fig, font=None, strip_white_boxes=True):
    """every text black (and in `font` if given; CJK text keeps its font); white or near-white label boxes behind
    text are removed -- the house style never puts numbers on white boxes"""
    import matplotlib as mpl
    for t in fig.findobj(mpl.text.Text):
        if not t.get_text().strip():
            continue
        if font is not None and not any(ord(ch) >= 0x2E80 for ch in t.get_text()):
            t.set_fontfamily(font)
        p = t.get_bbox_patch()
        if strip_white_boxes and p is not None:
            r, g, b, a = p.get_facecolor()
            if a > 0 and 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.9:
                t.set_bbox(None)
        t.set_color('black')


def hs_save(fig, name, outdir='out', font=None, png_dpi=600):
    """finalise text, raise strokes to the 1-pt floor, run hs_check_fig, write PDF and PNG; returns the check result"""
    hs_finalize_text(fig, font=font)
    hs_apply_line_floor(fig, HS_LINE_FLOOR)
    res = hs_check_fig(fig, name)
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, name + '.pdf'))
    fig.savefig(os.path.join(outdir, name + '.png'), dpi=png_dpi)
    return res


def hs_ledger_new():
    """empty number ledger: every number printed on a figure is recorded with its source and rule"""
    return {'rows': []}


def hs_rec(ledger, fig_no, panel, element, value, sheet, column, sel=None, how='cell', text=None):
    """record a printed number (returns `value` so it can be used inline); `sheet` is the Source Data sheet,
    `column` one column or 'x|y', `sel` a {column: value or list} row filter, `how` the rule for hs_ledger_verify"""
    ledger['rows'].append({'figure': fig_no, 'panel': panel, 'element': element, 'value': value, 'sheet': sheet,
                           'column': column, 'selection': dict(sel or {}), 'rule': how, 'printed_text': text})
    return value


def hs_ledger_verify(ledger, tables, rtol=1e-9):
    """re-derive every recorded number from `tables` ({sheet: DataFrame}). Rules: cell (exactly one row), count,
    nunique, notna_count, sum, mean, median, min, max, pearson ('x|y'). Returns a DataFrame with a status column"""
    import pandas as pd
    out = []
    for r in ledger['rows']:
        got, status = None, 'ok'
        df = tables.get(r['sheet'])
        if df is None:
            status = 'no table'
        else:
            d = df
            for k, v in r['selection'].items():
                d = d[d[k].isin(list(v))] if isinstance(v, (list, tuple, set)) else d[d[k] == v]
            cols = str(r['column']).split('|')
            how = r['rule']
            if how == 'cell':
                if len(d) == 1:
                    got = d[cols[0]].iloc[0]
                else:
                    status = f'{len(d)} rows match'
            elif how == 'count':
                got = len(d)
            elif how == 'nunique':
                got = int(d[cols[0]].nunique())
            elif how == 'notna_count':
                got = int(d[cols[0]].notna().sum())
            elif how in ('sum', 'mean', 'median', 'min', 'max'):
                got = getattr(d[cols[0]], how)()
            elif how == 'pearson':
                got = float(np.corrcoef(d[cols[0]].astype(float), d[cols[1]].astype(float))[0, 1])
            else:
                status = 'rule not supported here'
            if status == 'ok':
                v = r['value']
                if isinstance(v, (int, float, np.number)) and isinstance(got, (int, float, np.number)):
                    if not np.isclose(float(v), float(got), rtol=rtol, atol=rtol):
                        status = 'MISMATCH'
                elif str(v) != str(got):
                    status = 'MISMATCH'
        row = {k: r[k] for k in ('figure', 'panel', 'element', 'sheet', 'column', 'rule', 'printed_text')}
        row.update({'value': r['value'], 'recomputed': got, 'status': status})
        out.append(row)
    return pd.DataFrame(out)
