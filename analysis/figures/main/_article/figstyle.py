"""Drawing settings for the article figures."""
import os
import itertools
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle, Polygon, Ellipse, PathPatch
from matplotlib.path import Path

PALETTE_MODE = 'macaron'    # <- palette switch: 'macaron' (new default) or 'okabe' (first palette)
FONT_MODE = 'sans'          # <- font switch: 'sans' (Arial) or 'serif' (Times New Roman)

MM = 1 / 25.4               # inches per mm
W_DOUBLE = 180.0            # mm, double-column width
W_SINGLE = 88.0             # mm, single-column width
SIZES = (7.0, 6.5, 6.0)     # base (axis labels, titles), secondary (legends, annotations), ticks
LETTER_PT = 7.0             # panel letters: same size as the labels (journal: 'same type size as elsewhere')
LINE_FLOOR = 1.0            # pt; Nature Communications: 'thinnest lines no smaller than one point wide'

# ---------------------------------------------------------------- colour science
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WP = np.array([0.95047, 1.0, 1.08883])
_MACHADO = {   # Machado, Oliveira & Fernandes (2009), severity 1.0, applied to linear RGB
    'protan': np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    'deutan': np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    'tritan': np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])}


def _s2l(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _l2s(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def lab(colour):
    """CIE L*a*b* (D65) of an sRGB colour"""
    rgb = np.array(mcolors.to_rgb(colour)) if not isinstance(colour, np.ndarray) else colour
    xyz = _M @ _s2l(rgb) / _WP
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def lch(L, C, h):
    """sRGB hex from CIE LCh(ab); chroma is reduced until the colour is inside the sRGB gamut"""
    for k in range(201):
        Cc = C * (1 - k / 200)
        a, b = Cc * np.cos(np.radians(h)), Cc * np.sin(np.radians(h))
        fy = (L + 16) / 116; f = np.array([fy + a / 500, fy, fy - b / 200])
        xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WP
        lin = np.linalg.solve(_M, xyz)
        if (lin >= -1e-6).all() and (lin <= 1 + 1e-6).all():
            return mcolors.to_hex(_l2s(lin))
    return mcolors.to_hex(_l2s(np.clip(lin, 0, 1)))


def to_lch(colour):
    L, a, b = lab(colour)
    return L, float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)


def simulate(colour, kind):
    """sRGB triple as seen with simulated deuteranopia / protanopia / tritanopia (Machado 2009, severity 1)"""
    rgb = np.array(mcolors.to_rgb(colour))
    return rgb if kind == 'normal' else _l2s(_MACHADO[kind] @ _s2l(rgb))


def ciede2000(lab1, lab2):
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


def edge(colour, dL=30.0):
    """darker edge of the same hue: L* - 30, chroma x 1.25 + 6 (used for 1-pt outlines, lines and error bars)"""
    if colour in ('none', None):
        return colour
    L, C, h = to_lch(colour)
    if C < 4:                                   # neutral greys: plain darker grey
        v = max(0.0, (L - dL)) / 100
        return mcolors.to_hex(_l2s(np.full(3, ((v * 100 + 16) / 116) ** 3 if v * 100 > 8 else v * 100 / 903.3)))
    return lch(max(28.0, L - dL), C * 1.25 + 6, h)


def contrast_with_black(colour):
    """WCAG contrast ratio of black text on the colour (>= 4.5 is legible)"""
    Y = float((_M @ _s2l(np.array(mcolors.to_rgb(colour))))[1])
    return (Y + 0.05) / 0.05


# ---------------------------------------------------------------- palettes
_PALETTES = {
    'macaron': dict(
        CROP={'maize': '#FACD97', 'rice': '#7CB1DC', 'canola': '#72A177'},
        LAYER={'G': '#C9D0F6', 'T': '#F5A5B7', 'GT': '#836E9F'},   # GT: L* 50.1 so black text on it reaches 4.7:1
        SPLIT={'random': '#F2E08B', 'relatedness': '#B5885D'},
        VERDICT3={'improved': '#56A8A9', 'no clear change': '#D4D4D4', 'worse': '#E78E85'},
        CLASS={'primary': '#4C8681', 'other specialised': '#F5BAEC', 'flavonoid': '#EDD994'},
        GLS={'aliphatic': '#4F7C54', 'indolic': '#7FAE83', 'aromatic': '#B7E2BA'},
        FAMILY={'LIN-G': '#C9D0F6', 'LIN-GT': '#836E9F', 'ENET': '#72A49F', 'WK': '#CAEADA', 'KRR': '#E7BA7F'},
        GROUP={'linear': '#9DB3E3', 'nonlinear': '#E7BA7F'},
        ALARM='#A4675D', META='#558B82', HILITE='#F2E08B', TRAIN='#E3E8EE'),   # ALARM: muted brick
    'okabe': dict(
        CROP={'maize': '#E69F00', 'rice': '#0072B2', 'canola': '#009E73'},
        LAYER={'G': '#7F7F7F', 'T': '#D687B8', 'GT': '#332288'},
        SPLIT={'random': '#7F7F7F', 'relatedness': '#FFFFFF'},
        VERDICT3={'improved': '#FFFFFF', 'no clear change': '#BDBDBD', 'worse': '#333333'},
        CLASS={'primary': '#222222', 'other specialised': '#8A8A8A', 'flavonoid': '#D9D9D9'},
        GLS={'aliphatic': '#00573F', 'indolic': '#4CB890', 'aromatic': '#BFE5D6'},
        FAMILY={'LIN-G': '#7F7F7F', 'LIN-GT': '#332288', 'ENET': '#A6761D', 'WK': '#E6C98A', 'KRR': '#2B2B2B'},
        GROUP={'linear': '#3D3D3D', 'nonlinear': '#8E73C2'},
        ALARM='#D55E00', META='#FFFFFF', HILITE='#F0E442', TRAIN='#DDE3E8'),
}
# dataset shades inside the crop hue (CIE L* steps), used where datasets themselves need colours (Fig. 3b)
# (L* levels chosen so that the five datasets of Fig. 3b stay >= 13 CIEDE2000 apart in normal, deutan and protan vision)
_DS_L = {'CUBIC_leaf': 74, 'CUBIC_kernel': 40, 'WiDiv': 84, 'AMP_kernel': 58,
         'Rice210': 44, 'HZAU_leaf': 64, 'HZAU_grain': 30, 'IPK': 56, 'Canola_RIPR': 74}

CROP_LAB = {'maize': 'Maize', 'rice': 'Rice', 'canola': 'Canola'}
CROP_LATIN = {'maize': 'Zea mays', 'rice': 'Oryza sativa', 'canola': 'Brassica napus'}
LAYER_LAB = {'G': 'G', 'T': 'T', 'GT': 'G+T'}
LAYER_MK = {'G': 'o', 'T': 's', 'GT': 'D'}
SPLIT_LAB = {'random': 'random split', 'relatedness': 'relatedness-based split'}
FAMILY_LAB = {'LIN-G': 'Linear G (GBLUP)', 'LIN-GT': 'Linear G+T', 'ENET': 'Elastic net (sparse linear)',
              'WK': 'Weighted kernel (linear G and T kernels)', 'KRR': 'Kernel ridge (RBF)'}
# functional form of every model family (from r30p_models.py and the release model cards)
FAMILY_FORM = {'LIN': 'linear', 'LIN-G': 'linear', 'LIN-GT': 'linear', 'ENET': 'linear', 'WK': 'linear',
               'KRR': 'nonlinear', 'RF': 'nonlinear', 'GBM': 'nonlinear', 'MLP': 'nonlinear', 'STACK': 'nonlinear'}
DS_ORDER = ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel', 'Rice210', 'HZAU_leaf', 'HZAU_grain', 'IPK', 'Canola_RIPR']
DS_LAB = {'CUBIC_leaf': 'CUBIC leaf', 'CUBIC_kernel': 'CUBIC kernel', 'WiDiv': 'WiDiv', 'AMP_kernel': 'AMP kernel',
          'Rice210': 'Rice210', 'HZAU_leaf': 'HZAU leaf', 'HZAU_grain': 'HZAU grain', 'IPK': 'IPK', 'Canola_RIPR': 'RIPR'}
DS_CROP = {'CUBIC_leaf': 'maize', 'CUBIC_kernel': 'maize', 'WiDiv': 'maize', 'AMP_kernel': 'maize', 'Rice210': 'rice',
           'HZAU_leaf': 'rice', 'HZAU_grain': 'rice', 'IPK': 'canola', 'Canola_RIPR': 'canola'}
DS_MK = {'CUBIC_leaf': 'o', 'CUBIC_kernel': 's', 'WiDiv': '^', 'AMP_kernel': 'D', 'Rice210': 'o', 'HZAU_leaf': 's',
         'HZAU_grain': '^', 'IPK': 'o', 'Canola_RIPR': 's'}

# neutral greys (reference lines, 'no clear change', background bands only)
GRID = '#E6E6E6'; BAND = '#F3F3F1'; REF = '#6E6E6E'; NEUTRAL = '#9A9A9A'


def set_palette(mode=None):
    """(re)build every colour constant from the chosen palette"""
    global PALETTE_MODE, CROP, CROP_EDGE, CROP_TINT, CROP_DARK, LAYER, LAYER_EDGE, SPLIT, SPLIT_EDGE, VERDICT, \
        VERDICT_EDGE, CLASS, CLASS_EDGE, GLS, GLS_EDGE, FAMILY, FAMILY_EDGE, GROUP, GROUP_EDGE, ALARM, HILITE, TRAIN, \
        DS_COL, DS_EDGE, META, META_EDGE
    PALETTE_MODE = mode or PALETTE_MODE
    P = _PALETTES[PALETTE_MODE]
    CROP = dict(P['CROP']); CROP_EDGE = {k: edge(v) for k, v in CROP.items()}; CROP_DARK = CROP_EDGE
    CROP_TINT = {k: lch(95.5, min(10.0, to_lch(v)[1] * 0.3), to_lch(v)[2]) for k, v in CROP.items()}
    LAYER = dict(P['LAYER']); LAYER_EDGE = {k: edge(v) for k, v in LAYER.items()}
    SPLIT = dict(P['SPLIT']); SPLIT_EDGE = {k: edge(v) if v.upper() != '#FFFFFF' else '#555555' for k, v in SPLIT.items()}
    v3 = P['VERDICT3']
    VERDICT = dict(v3)
    VERDICT.update({'nonlinear_better': v3['improved'], 'no_clear': v3['no clear change'], 'linear_better': v3['worse']})
    VERDICT_EDGE = {k: (edge(v) if v.upper() != '#FFFFFF' else '#333333') for k, v in VERDICT.items()}
    CLASS = dict(P['CLASS']); CLASS_EDGE = {k: edge(v) for k, v in CLASS.items()}
    GLS = dict(P['GLS']); GLS_EDGE = {k: edge(GLS['indolic']) for k in GLS}   # one dark edge: the classes differ by fill
    FAMILY = dict(P['FAMILY']); FAMILY_EDGE = {k: edge(v) for k, v in FAMILY.items()}
    GROUP = dict(P['GROUP']); GROUP_EDGE = {k: edge(v) for k, v in GROUP.items()}
    ALARM, HILITE, TRAIN = P['ALARM'], P['HILITE'], P['TRAIN']
    META = P['META']; META_EDGE = edge(META) if META.upper() != '#FFFFFF' else '#2E2E2E'   # metabolite (M) blocks
    if PALETTE_MODE == 'okabe':
        DS_COL = {'CUBIC_leaf': '#E69F00', 'CUBIC_kernel': '#A86A00', 'WiDiv': '#F3C45C', 'AMP_kernel': '#6E4600',
                  'Rice210': '#0072B2', 'HZAU_leaf': '#56B4E9', 'HZAU_grain': '#003A60', 'IPK': '#009E73',
                  'Canola_RIPR': '#62CCA6'}
    else:
        DS_COL = {d: lch(_DS_L[d], to_lch(CROP[DS_CROP[d]])[1] + 4, to_lch(CROP[DS_CROP[d]])[2]) for d in DS_ORDER}
    DS_EDGE = {k: edge(v, 22) for k, v in DS_COL.items()}
    return PALETTE_MODE


set_palette()


# ---------------------------------------------------------------- colour maps built from the palette
def seq_cmap(name='violet', n=256):
    """sequential map with strictly decreasing L* from 97 to 50 (black text stays legible on every value)"""
    hues = {'violet': (285, 308), 'blue': (250, 262), 'teal': (190, 200), 'apricot': (80, 60)}[name]
    Ls = np.linspace(97, 50, n); t = np.linspace(0, 1, n)
    cols = [lch(L, 6 + 30 * tt ** 0.8, hues[0] + (hues[1] - hues[0]) * tt) for L, tt in zip(Ls, t)]
    return mcolors.ListedColormap(cols, name=f'seq_{name}')


def div_cmap(n=256):
    """diverging map: coral ('worse') - near white - teal ('improved'); L* 55 at both ends, 97 in the middle"""
    h_lo, h_hi = to_lch(VERDICT['worse'])[2], to_lch(VERDICT['improved'])[2]
    half = n // 2; out = []
    for k in range(n):
        t = abs(k - (n - 1) / 2) / ((n - 1) / 2)
        L = 97 - 42 * t; C = 4 + 30 * t ** 0.9
        out.append(lch(L, C, h_lo if k < half else h_hi))
    return mcolors.ListedColormap(out, name='div_verdict')


def cmap_lightness(cmap, n=64):
    return np.array([lab(np.array(cmap(x)[:3]))[0] for x in np.linspace(0, 1, n)])


# ---------------------------------------------------------------- colour-vision check
def cvd_pairs(colours):
    """for a dict name -> colour: minimum CIEDE2000 (normal, deutan, protan) and minimum |dL*| (greyscale)"""
    out = {}
    names = list(colours)
    for kind in ('normal', 'deutan', 'protan'):
        labs = {k: lab(simulate(colours[k], kind)) for k in names}
        out[kind] = min((ciede2000(labs[a], labs[b]), a, b) for a, b in itertools.combinations(names, 2))
    Ls = {k: lab(colours[k])[0] for k in names}
    out['greyscale_dL'] = min((abs(Ls[a] - Ls[b]), a, b) for a, b in itertools.combinations(names, 2))
    return out


def cvd_sets():
    """colour sets that a reader has to tell apart inside one panel, with the second cue used when needed"""
    return [
        ('Crops (all figures)', CROP, 'crop names on bands / row labels'),
        ('Predictor layers G, T, G+T (Fig. 1a, 1b, 6d)', LAYER, 'letters G / T / G+T on the swatches, legend'),
        ('CV splits (Fig. 1a, 1c)', SPLIT, 'legend'),
        ('Data blocks G, T, G+T, M (Fig. 1a matrix)', {'G': LAYER['G'], 'T': LAYER['T'], 'G+T': LAYER['GT'], 'M': META},
         'block letters G / T / M'),
        ('Verdicts (Fig. 3a, 3d)', {k: VERDICT[k] for k in ('improved', 'no clear change', 'worse')}, 'count glyphs, legend'),
        ('Model-family form (Fig. 1a, 3a header, 3c)', GROUP, 'header text linear / non-linear'),
        ('Deployed families + no signal (Fig. 6a)', {**FAMILY, 'no signal': ALARM}, 'segment counts, legend; G-only fallbacks hatched'),
        ('Metabolite classes (Fig. 4)', CLASS, 'x position, labels'),
        ('Glucosinolate classes (Fig. 5c)', GLS, 'legend; rows grouped'),
        ('Datasets in the learning curves (Fig. 3b)', {DS_LAB[d]: DS_COL[d] for d in
                                                        ('CUBIC_kernel', 'CUBIC_leaf', 'Rice210', 'HZAU_leaf', 'IPK')},
         'legend; G and T curves differ by line style and marker shape'),
    ]


def cvd_table(threshold=10.0):
    rows = []
    for name, cols, cue in cvd_sets():
        fills = cvd_pairs(cols)
        edges = cvd_pairs({k: edge(v) for k, v in cols.items()}) if name.startswith(('Crops', 'Predictor', 'CV', 'Verdicts')) else None
        r = {'set': name, 'n_colours': len(cols), 'colours': ', '.join(f'{k} {v}' for k, v in cols.items())}
        for kind in ('normal', 'deutan', 'protan'):
            r[f'min_dE00_{kind}'] = round(fills[kind][0], 1)
            r[f'closest_{kind}'] = f'{fills[kind][1]} / {fills[kind][2]}'
        r['min_dL_greyscale'] = round(fills['greyscale_dL'][0], 1)
        r['min_dE00_edges'] = round(min(edges[k][0] for k in ('normal', 'deutan', 'protan')), 1) if edges else np.nan
        worst = min(r[f'min_dE00_{k}'] for k in ('normal', 'deutan', 'protan'))
        r['meets_10'] = 'yes' if worst >= threshold else 'no'
        r['second_cue'] = cue
        rows.append(r)
    return pd.DataFrame(rows)


cvd_min_distance = cvd_pairs     # backward-compatible name (now CIEDE2000)

# ---------------------------------------------------------------- lines and markers (points)
LW = dict(axis=1.0, data=1.2, thin=1.0, ref=1.0, errbar=1.0, median=1.8, edge=1.0, schematic=1.0)
MS = dict(point=18, dense=7, summary=34, summary_large=46)   # scatter sizes in pt^2 (edged points >= 18)


def resolve_font(mode=None):
    """font family for the chosen mode; Arial falls back to Liberation Sans"""
    mode = mode or FONT_MODE
    have = {f.name for f in mpl.font_manager.fontManager.ttflist}
    if mode == 'arial' and 'Arial' in have:
        return 'Arial'
    if mode == 'serif':
        return 'Times New Roman' if 'Times New Roman' in have else 'Liberation Serif'
    for f in ('Liberation Sans', 'Arial', 'DejaVu Sans'):
        if f in have:
            return f
    return 'DejaVu Sans'


FONT = resolve_font()


def finalize_text(fig):
    """every text black and in FONT, never on a label box (no white boxes behind numbers);
    fills that carry text are kept light enough for black text (contrast_with_black >= 4.5, checked in verify_samples)"""
    for t in fig.findobj(mpl.text.Text):
        if not t.get_text().strip():
            continue
        if not any(ord(ch) >= 0x2E80 for ch in t.get_text()):      # CJK text (proof sheet only) keeps its own font
            t.set_fontfamily(FONT)
        t.set_color('black')


def text_mm(ax, s, fontsize, weight='normal', style='normal', linespacing=1.2):
    """(width, height) in mm of a text as it will be drawn (for fitting schematic boxes to their text)"""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    t = ax.text(0, 0, s, fontsize=fontsize, fontweight=weight, style=style, linespacing=linespacing, fontfamily=FONT)
    bb = t.get_window_extent(renderer=r)
    t.remove()
    return bb.width / fig.dpi * 25.4, bb.height / fig.dpi * 25.4


def _install_hook():
    from matplotlib.figure import Figure as _F
    if getattr(_F.savefig, '_bw', False):
        return
    _orig = _F.savefig

    def _sv(self, *a, **k):
        finalize_text(self)
        return _orig(self, *a, **k)
    _sv._bw = True
    _F.savefig = _sv


def style(font_mode=None, palette_mode=None):
    """apply the paper style; font_mode='serif' restores Times New Roman, palette_mode='okabe' the first colours"""
    global FONT
    if palette_mode:
        set_palette(palette_mode)
    FONT = resolve_font(font_mode)
    b, s, t = SIZES
    mpl.rcParams.update({
        'font.family': [FONT, 'DejaVu Sans'], 'font.size': b,
        'axes.labelsize': b, 'axes.titlesize': b, 'legend.fontsize': s, 'legend.title_fontsize': s,
        'xtick.labelsize': t, 'ytick.labelsize': t,
        'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
        'axes.edgecolor': 'black', 'axes.linewidth': LW['axis'], 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titlelocation': 'left', 'axes.titlepad': 3, 'axes.labelpad': 2.5,
        'xtick.major.width': LW['axis'], 'ytick.major.width': LW['axis'], 'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'xtick.minor.width': LW['axis'], 'ytick.minor.width': LW['axis'],
        'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6, 'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'lines.linewidth': LW['data'], 'lines.markersize': 4.0, 'lines.markeredgewidth': 1.0, 'patch.linewidth': LW['edge'],
        'hatch.linewidth': 1.0, 'grid.linewidth': 1.0,
        'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.handletextpad': 0.4, 'legend.borderaxespad': 0.2,
        'legend.labelspacing': 0.3, 'legend.columnspacing': 0.9,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 300, 'figure.dpi': 150, 'savefig.bbox': 'standard', 'savefig.facecolor': 'white', 'figure.facecolor': 'white',
        'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
        'mathtext.sf': FONT, 'mathtext.tt': FONT, 'mathtext.default': 'it'})
    _install_hook()
    return FONT


# ---------------------------------------------------------------- source data and the value registry
_SD_CACHE = {}
REC = []        # every plotted or printed value: (figure, panel, element, value, sheet, column, selector, how)
FLAGS = []      # elements that could not be traced to the source data and were therefore not drawn


def sd(fig_no, sheet):
    """Read the Source Data worksheet from the CSV copy distributed with the figure code."""
    if sheet not in _SD_CACHE:
        folder = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'source_tables'))
        if not os.path.isdir(folder):
            folder = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'source_tables'))
        filename = {
            'S80_rice_KEGG_pathway_vs_ran': 'S80_rice_KEGG_pathway_vs_random',
            'S81_class_matched_associatio': 'S81_class_matched_association',
            'S97_canola_subgenome_contras': 'S97_canola_subgenome_contrasts',
            'S98_canola_subgenome_varianc': 'S98_canola_subgenome_variance_share',
            'S72_class_submodel_verdict_c': 'S72_class_submodel_verdict_counts',
            'S74_expression_h2_by_populat': 'S74_expression_h2_by_population',
            'S77_tissue_matching_gain_r.c': 'S77_tissue_matching_gain_r',
            'S110_h2_uniform_estimator': 'S110_expression_h2_uniform_estimator',
            'S101_dataset_gain_vs_h2': 'S101_R3_dataset_level_gain_vs_expression_h2',
            'S102_within_dataset_rho': 'S102_R3_within_dataset_rho_h2_top50',
            'S103_per_metabolite': 'S103_R3_per_metabolite_gain_vs_h2_top50',
            'S104_gene_h2_summary': 'S104_R3_gene_h2_summary',
            'S105_cross_dataset_tests': 'S105_R3_cross_dataset_tests',
            'S79_IPK_random_vs_relatednes': 'S79_IPK_random_vs_relatedness_R2',
            'b_S01_per_target_r': 'S01_per_target_r',
            'c_S07_random_vs_relatedness': 'S07_random_vs_relatedness_medians',
            'd_S04_oof_examples': 'S04_oof_examples',
            'e_S03_best_named_top4': 'S03_best_named_top4',
            'S66_per_metabolite_r': 'S66_per_metabolite_r_by_partition',
            '11a_final_models': 'S67_production_r_by_family',
            'S100_heldout_scatter': 'S100_heldout_all_tests_scatter',
            'S92_sweetcorn_cv_expectation': 'S92_sweetcorn_cv_expectation_G',
            'S83_glucosinolate_gene_compo': 'S83_glucosinolate_gene_compound_coef',
            'S84_glucosinolate_gene_compo': 'S84_glucosinolate_gene_compound_significance',
            'S86_large_locus_vs_accuracy.': 'S86_large_locus_vs_accuracy',
            'S106_LD_decay': 'S106_R4_LD_decay',
            'S107_proximity': 'S107_R4_locus_enzyme_proximity',
            'S108_matrix': 'S108_R4_cross_crop_conditions_matrix',
            'S109_conditions_full': 'S109_R4_cross_crop_conditions_full',
            'S95_sweetcorn_summary': 'S95_sweetcorn_summary_by_seed_layer',
            'model_index_v10': 'S89_model_index',
            'S89_example_card_v10': 'S89_example_model_card',
        }.get(sheet, sheet) + '.csv'
        data = pd.read_csv(os.path.join(folder, filename), float_precision='round_trip')
        if sheet == 'S89_example_card_v10':
            numeric_keys = data.key.isin(['R2_random', 'R2_random_repeat_low', 'R2_random_repeat_high', 'r_random',
                                          'R2_genetic', 'r_genetic', 'interval_level', 'interval_halfwidth',
                                          'interval_coverage', 'interval_n', 'coverage_refuse_below', 'coverage_warn_below',
                                          'T_coverage_refuse_below', 'T_coverage_warn_below', 'relatedness_percentile',
                                          'relatedness_threshold', 'no_predictive_signal'])
            data.loc[numeric_keys, 'value'] = pd.to_numeric(data.loc[numeric_keys, 'value']).astype(object)
        _SD_CACHE[sheet] = data
    return _SD_CACHE[sheet].copy()


def rec(fig_no, panel, element, value, sheet, column, sel=None, how='cell', text=None, fmt=None, wb=None, note=''):
    """register a plotted value for the source-data check and return it unchanged.
    how: 'cell' (one row), 'array' (all selected rows, in order), 'median', 'count', 'sum', 'min', 'max',
         'nunique', 'share_round' ; text/fmt: the printed label and the format used to print the value"""
    REC.append(dict(figure=fig_no, panel=panel, element=element, value=value, sheet=sheet, column=column,
                    sel=dict(sel or {}), how=how, text=text, fmt=fmt, workbook=wb, note=note))
    return value


def flag(fig_no, panel, element, reason):
    FLAGS.append(dict(figure=fig_no, panel=panel, element=element, reason=reason))


def select(df, sel):
    m = np.ones(len(df), bool)
    for k, v in (sel or {}).items():
        if isinstance(v, (list, tuple, set)):
            m &= df[k].isin(list(v)).values
        else:
            m &= (df[k] == v).values
    return df[m]


def fmt_num(v, fmt):
    """format and use a true minus sign"""
    return format(v, fmt).replace('-', '\u2212')


# ---------------------------------------------------------------- layout in millimetres
def newfig(h_mm, w_mm=W_DOUBLE):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def A(fig, x, y, w, h, **kw):
    """axes from mm: x, y = left, top (mm from the figure's top-left corner); w, h in mm"""
    Wf, Hf = fig.get_size_inches() * 25.4
    return fig.add_axes([x / Wf, 1 - (y + h) / Hf, w / Wf, h / Hf], **kw)


def canvas(fig, x, y, w, h):
    """an invisible axes whose data units are millimetres (origin bottom-left), for schematics"""
    ax = A(fig, x, y, w, h)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect('equal', adjustable='box'); ax.axis('off')
    return ax


def letter(fig, x_mm, y_mm, ch):
    """bold lower-case panel letter at an absolute position (mm from the top-left corner)"""
    Wf, Hf = fig.get_size_inches() * 25.4
    fig.text(x_mm / Wf, 1 - y_mm / Hf, ch, fontsize=LETTER_PT, fontweight='bold', ha='left', va='top')


def band(ax, x0, x1, text, fc, y=1.02, h=0.075, ec='none', fs=None, weight='bold', transform='x'):
    """header band above an axes (GEG2P style): data x-range, axes-fraction y; black text centred"""
    tr = ax.get_xaxis_transform() if transform == 'x' else ax.transAxes
    ax.add_patch(Rectangle((x0, y), x1 - x0, h, transform=tr, fc=fc, ec=ec, lw=LW['edge'] if ec != 'none' else 0,
                           clip_on=False, zorder=1))
    ax.text((x0 + x1) / 2, y + h / 2, text, transform=tr, ha='center', va='center', fontsize=fs or SIZES[1],
            fontweight=weight, clip_on=False, zorder=2)


def box_legend(ax, items, loc='upper right', ncol=1, bbox=None, fs=None, handlelength=1.3, handleheight=0.9, **kw):
    """colour-box legend (GEG2P style): items = [(label, fill, edge), ...]; hatch via (label, fill, edge, hatch)"""
    hs = []
    for it in items:
        l, f, e = it[:3]
        hs.append(mpl.patches.Patch(fc=f, ec=e, lw=LW['edge'], label=l, hatch=it[3] if len(it) > 3 else None))
    return ax.legend(handles=hs, loc=loc, ncol=ncol, bbox_to_anchor=bbox, fontsize=fs or SIZES[1],
                     handlelength=handlelength, handleheight=handleheight, **kw)


def rbox(ax, x, y, w, h, fc='white', ec='#9A9A9A', lw=1.0, r=1.0, z=1, ls='-'):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color='#555555', lw=1.0, ms=6, style='-|>', rad=0.0, z=3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f'arc3,rad={rad}', zorder=z, shrinkA=0, shrinkB=0))


def tidy(ax, grid_axis=None):
    """light guide lines behind the data"""
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, lw=1.0, zorder=0)
        ax.set_axisbelow(True)


def jitter(*key, w=0.28):
    """deterministic jitter from a text key (identical on every run)"""
    import zlib
    return np.random.RandomState(zlib.crc32('|'.join(map(str, key)).encode()) % 2 ** 31).uniform(-w, w)


# ---------------------------------------------------------------- checks
def check_fig(fig, name='', min_pt=6.0, ignore=()):
    """overlapping visible text, text outside the canvas, smallest font size, fonts, thinnest stroke"""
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
    thin = thinnest_strokes(fig)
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


def thinnest_strokes(fig):
    """smallest visible stroke width (pt) among lines, spines, ticks, patch edges and collection edges"""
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


def apply_line_floor(fig, floor=1.0, include_markers=True):
    """raise every stroke thinner than `floor` (pt): lines, spines, ticks, patch edges, scatter/collection edges"""
    for ln in fig.findobj(mpl.lines.Line2D):
        if 0 < ln.get_linewidth() < floor:
            ln.set_linewidth(floor)
        if ln.get_marker() not in ('None', None, '', ' ') and 0 < ln.get_markeredgewidth() < floor:
            ln.set_markeredgewidth(floor)
    for ax in fig.axes:
        for sp in ax.spines.values():
            if sp.get_visible() and sp.get_linewidth() < floor:
                sp.set_linewidth(floor)
        ax.tick_params(which='both', width=max(floor, LW['axis']))
    for p in fig.findobj(mpl.patches.Patch):
        ec = p.get_edgecolor()
        if p.get_linewidth() and 0 < p.get_linewidth() < floor and ec is not None and ec[3] > 0:
            p.set_linewidth(floor)
    if include_markers:
        for c in fig.findobj(mpl.collections.Collection):
            lw = np.atleast_1d(c.get_linewidths())
            if len(lw) and (lw > 0).any():
                c.set_linewidths(np.where((lw > 0) & (lw < floor), floor, lw))


def save(fig, name, outdir='out'):
    if LINE_FLOOR:
        apply_line_floor(fig, LINE_FLOOR)
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f'{outdir}/{name}.png', dpi=int(os.environ.get('FIG_PNG_DPI', '600')))
    fig.savefig(f'{outdir}/{name}.pdf')
    return f'{outdir}/{name}.png', f'{outdir}/{name}.pdf'
