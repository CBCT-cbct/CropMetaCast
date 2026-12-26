# s17lib.py -- colours and labels of Supplementary Figure S17 (transferability), on top of figstyle.py (paper-1 palette).
import numpy as np
import matplotlib.colors as mcolors
import figstyle as fs

# ---- a: genetic correlation r_g between tissues, a low-saturation sequential scale (sand -> sage -> teal).
# L* falls strictly from 92 to 34 (readable in greyscale and under colour-vision deficiency); chroma 20-30; hue 85 -> 200.
# (chosen so that the colours at r_g = -0.5, 0, 0.5, 1 and the white of 'no r_g' stay >= 12 CIEDE2000 apart in normal, deutan, protan vision)
RG_VMIN, RG_VMAX = -0.6, 1.0          # r_g of the 107 compounds with h2 >= 0.05 in both tissues lies inside this range


def rg_colour(v):
    t = float(np.clip((v - RG_VMIN) / (RG_VMAX - RG_VMIN), 0, 1))
    return fs.lch(92 - 58 * t, 20 + 10 * t, 85 + 115 * t)


RG_CMAP = mcolors.ListedColormap([rg_colour(RG_VMIN + (RG_VMAX - RG_VMIN) * k / 255) for k in range(256)], name='rg_sand_teal')
RG_NORM = mcolors.Normalize(RG_VMIN, RG_VMAX)
NA_FILL, NA_EDGE = 'white', fs.REF            # compounds without r_g (h2 < 0.05 in a tissue): open marker, neutral edge
RING = '#2E2E2E'                              # ring around compounds with r_g >= 0.5
DIR_MK = {'leaf_to_grain': 'o', 'grain_to_leaf': '^'}

# ---- b: crops (paper palette) with a second cue (marker shape)
CROP_MK = {'rice': 'o', 'maize': 's'}

# ---- c: layers (paper palette: lavender G, pink T, purple G+T; marker shapes as figstyle.LAYER_MK)
PAIR_LINE = '#D9D9D9'                         # paired lines between columns of the same compound

# ---- d: within-target CV (open, maize edge) vs transferred model (filled maize), as Supplementary Fig. S16a
MAIZE, MAIZE_EDGE = fs.CROP['maize'], fs.CROP_EDGE['maize']
D_LINE = fs.lch(82, 14, fs.to_lch(fs.CROP['maize'])[2])     # paired lines (light maize)
MUTED_ALPHA = 0.45                                          # L1 (CUBIC leaf - WiDiv, exploratory)
FLAG = fs.lch(70, 22, fs.to_lch(fs.ALARM)[2])               # share of lines flagged by the relatedness rule (light brick)
FLAG_EDGE = fs.edge(FLAG)
