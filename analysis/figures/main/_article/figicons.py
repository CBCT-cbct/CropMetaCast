# v2: plant_row() gives every plant its own box (common baseline, equal drawn height, measured gaps);
#     flatten() removes sub-1-pt detail strokes so that the 1-pt line floor never thickens fine artwork.
# Every shape is built from matplotlib patches in millimetre coordinates (see figstyle.canvas).
import numpy as np
import matplotlib as mpl
from matplotlib.patches import Polygon, Ellipse, Circle, Rectangle, FancyBboxPatch, PathPatch
from matplotlib.path import Path

# natural, muted plant colours (illustration only; crop identity is carried by the crop colours of the labels)
LEAF, LEAF_DK, STEM = '#86B566', '#4E7F38', '#74A456'
TASSEL, TASSEL_DK = '#D6C27E', '#A88F3C'
KERNEL, KERNEL_DK, HUSK = '#F2C94C', '#B98F14', '#A9CB8E'
RLEAF, RGRAIN, RGRAIN_DK = '#93BE6C', '#DDBB62', '#A6852E'
CLEAF, CLEAF_DK, FLOWER, FLOWER_DK, POD = '#86AE96', '#4C7A60', '#F4D43A', '#BD9B05', '#A2C383'
SOIL, SOIL_DK, ROOT = '#E3D6C4', '#B9A385', '#A88F72'
INK = '#3A3A3A'


def _bezier(p0, p1, p2, n=40):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def _ribbon(c, w):
    """polygon around centre line c (n x 2) with full widths w (n)"""
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    nrm = np.c_[-d[:, 1], d[:, 0]]
    left = c + nrm * (w[:, None] / 2)
    right = c - nrm * (w[:, None] / 2)
    return np.vstack([left, right[::-1]])


def leaf(ax, base, ctrl, tip, wmax, fc=LEAF, ec=LEAF_DK, lw=0.35, midrib=True, z=3, base_frac=0.35, n=40):
    c = _bezier(base, ctrl, tip, n)
    t = np.linspace(0, 1, n)
    # sheath-like base, widest at about a quarter of the length, long taper to a pointed tip
    w = wmax * (1 - t) ** 1.15 * (base_frac + (1 - base_frac) * np.minimum(t / 0.22, 1) ** 0.6)
    w[-1] = 0
    ax.add_patch(Polygon(_ribbon(c, w), closed=True, fc=fc, ec=ec, lw=lw, zorder=z, joinstyle='round'))
    if midrib:
        ax.plot(c[:-3, 0], c[:-3, 1], color=ec, lw=0.25, zorder=z + 0.1, solid_capstyle='round')
    return c


def stem(ax, x, y0, y1, w0, w1, bend=0.0, fc=STEM, ec=LEAF_DK, lw=0.3, z=2):
    c = _bezier((x, y0), (x + bend, (y0 + y1) / 2), (x, y1), 30)
    w = np.linspace(w0, w1, len(c))
    ax.add_patch(Polygon(_ribbon(c, w), closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
    return c


def soil(ax, x0, x1, y, depth):
    ax.add_patch(FancyBboxPatch((x0, y - depth), x1 - x0, depth, boxstyle='round,pad=0,rounding_size=1.2',
                                fc=SOIL, ec='none', zorder=1))
    ax.plot([x0 + 0.6, x1 - 0.6], [y, y], color=SOIL_DK, lw=0.7, zorder=1.2, solid_capstyle='round')


def roots(ax, x, y, depth, spread, n=7, seed=0, lw=0.45):
    rng = np.random.RandomState(seed)
    for k in range(n):
        a = -spread + 2 * spread * k / (n - 1)
        L = depth * (0.65 + 0.35 * rng.rand())
        c = _bezier((x, y), (x + a * 0.5, y - L * 0.5), (x + a, y - L), 20)
        ax.plot(c[:, 0], c[:, 1], color=ROOT, lw=lw, zorder=1.5, solid_capstyle='round')
        for f in (0.45, 0.7):
            i = int(f * (len(c) - 1)); s = 1 if k % 2 else -1
            ax.plot([c[i, 0], c[i, 0] + s * 0.9], [c[i, 1], c[i, 1] - 0.7], color=ROOT, lw=lw * 0.6, zorder=1.5)


def maize(ax, x, y, H):
    """maize plant standing at (x, y), height H (mm). Returns anchor points for tissue call-outs."""
    top = y + 0.80 * H
    sc = stem(ax, x, y, top, 0.040 * H, 0.016 * H, bend=0.01 * H)
    nodes = [0.06, 0.15, 0.25, 0.36, 0.48, 0.59, 0.69, 0.78]
    lens = [0.36, 0.46, 0.52, 0.53, 0.48, 0.42, 0.33, 0.24]
    anchors = {}
    for i, (f, L) in enumerate(zip(nodes, lens)):
        s = 1 if i % 2 == 0 else -1
        by = y + f * 0.80 * H; bx = x + 0.004 * H * s
        L = L * H
        droop = 0.30 + 0.25 * (1 - f)                # lower leaves droop more
        tip = (bx + s * 0.66 * L, max(by + 0.30 * L - droop * L, y + 0.04 * H))
        ctrl = (bx + s * 0.26 * L, by + 0.62 * L)
        c = leaf(ax, (bx, by), ctrl, tip, 0.052 * H, z=3 + i * 0.01, base_frac=0.45)
        if i == 4:
            anchors['leaf'] = tuple(c[int(0.42 * len(c))])
    # ear (cob) on the left at the 4th node, husk around a visible kernel tip
    ey = y + 0.36 * 0.80 * H
    ang = 28
    cx, cy = x - 0.065 * H, ey + 0.05 * H
    ax.add_patch(Ellipse((cx, cy), 0.07 * H, 0.17 * H, angle=ang, fc=KERNEL, ec=KERNEL_DK, lw=0.35, zorder=4))
    rr = np.radians(ang)
    for u in np.linspace(-0.05, 0.065, 6):
        for v in (-0.018, 0.0, 0.018):
            px = cx + (v * np.cos(rr) - u * np.sin(rr)) * H
            py = cy + (v * np.sin(rr) + u * np.cos(rr)) * H
            ax.add_patch(Circle((px, py), 0.0065 * H, fc='#F7DC85', ec=KERNEL_DK, lw=0.2, zorder=4.2))
    for side in (-1, 1):
        hb = (cx + 0.02 * H * np.sin(rr), cy - 0.07 * H)
        ht = (cx - 0.045 * H * np.sin(rr) + side * 0.03 * H, cy + 0.03 * H)
        leaf(ax, hb, (cx + side * 0.04 * H, cy - 0.02 * H), ht, 0.045 * H, fc=HUSK, ec=LEAF_DK, z=4.4, midrib=False)
    for k in range(5):   # silk
        sx = cx - 0.035 * H * np.sin(rr); sy = cy + 0.085 * H
        ax.plot([sx, sx - 0.02 * H + 0.008 * H * k], [sy, sy + 0.035 * H], color='#C9A86A', lw=0.3, zorder=4.5)
    anchors['kernel'] = (cx - 0.012 * H, cy + 0.01 * H)
    ax.plot([x - 0.004 * H, cx + 0.01 * H], [ey, cy - 0.06 * H], color=STEM, lw=1.0, zorder=3.9)
    # tassel
    ty0 = top - 0.02 * H
    ax.plot([x, x], [ty0, y + H], color=TASSEL_DK, lw=0.9, zorder=5, solid_capstyle='round')
    for k, (dx, h) in enumerate([(-0.10, 0.10), (-0.07, 0.14), (0.07, 0.13), (0.10, 0.09), (-0.04, 0.16), (0.045, 0.165)]):
        bx, by = x, ty0 + 0.02 * H + 0.012 * H * (k % 3)
        c = _bezier((bx, by), (bx + dx * H * 0.5, by + h * H * 0.9), (bx + dx * H, by + h * H * 0.55), 20)
        ax.plot(c[:, 0], c[:, 1], color=TASSEL, lw=0.8, zorder=5, solid_capstyle='round')
        for j in range(4, 20, 3):
            ax.add_patch(Ellipse((c[j, 0], c[j, 1]), 0.010 * H, 0.020 * H, angle=np.degrees(np.arctan2(*(c[j] - c[j - 1])[::-1])) - 90,
                                 fc=TASSEL, ec=TASSEL_DK, lw=0.15, zorder=5.1))
    for j in np.linspace(ty0 + 0.03 * H, y + H - 0.01 * H, 6):
        ax.add_patch(Ellipse((x, j), 0.012 * H, 0.022 * H, fc=TASSEL, ec=TASSEL_DK, lw=0.15, zorder=5.2))
    anchors['top'] = (x, y + H)
    # brace roots
    for s in (-1, 1):
        ax.plot([x + s * 0.01 * H, x + s * 0.045 * H], [y + 0.05 * H, y], color=STEM, lw=0.6, zorder=2.5)
    return anchors


def rice(ax, x, y, H):
    """rice plant (tufted culms, drooping panicles). Returns anchors for leaf, flag leaf and grain."""
    anchors = {}
    angs = np.radians([-13, -7, -2, 3, 8, 13])
    tops = []
    for k, a in enumerate(angs):
        L = H * (0.74 + 0.04 * np.cos(3 * k))
        tx, ty = x + L * np.sin(a), y + L * np.cos(a)
        c = _bezier((x + 0.012 * H * np.sin(a), y), (x + 0.40 * L * np.sin(a), y + 0.5 * L), (tx, ty), 25)
        ax.plot(c[:, 0], c[:, 1], color=STEM, lw=0.9, zorder=3, solid_capstyle='round')
        tops.append((c, a))
    # leaves arching outward from the lower culms
    spec = [(-40, 0.46, 0.02), (-30, 0.56, 0.06), (-20, 0.50, 0.12), (-9, 0.42, 0.20),
            (10, 0.44, 0.18), (21, 0.52, 0.10), (31, 0.56, 0.05), (41, 0.44, 0.02)]
    for k, (ad, L, h0) in enumerate(spec):
        a = np.radians(ad); L *= H; s = np.sign(a)
        b = (x + 0.012 * H * s, y + h0 * H)
        tip = (b[0] + L * np.sin(a) * 1.05, b[1] + L * np.cos(a) * 0.45)
        ctrl = (b[0] + L * np.sin(a) * 0.30, b[1] + L * 0.85)
        c = leaf(ax, b, ctrl, tip, 0.030 * H, fc=RLEAF, z=2.6 + 0.01 * k, base_frac=0.5)
        if k == 6:
            anchors['leaf'] = tuple(c[int(0.55 * len(c))])
    # flag leaves (upright blade just below the panicle) and drooping panicles
    for k, (c, a) in enumerate(tops):
        i = int(0.74 * len(c)); b = c[i]
        s = 1 if a >= 0 else -1
        if k in (1, 4):
            ft = (b[0] + s * 0.07 * H, b[1] + 0.26 * H)
            cc = leaf(ax, tuple(b), (b[0] + s * 0.005 * H, b[1] + 0.16 * H), ft, 0.030 * H, fc=RLEAF, z=3.5, base_frac=0.5)
            if k == 4:
                anchors['flag'] = tuple(cc[int(0.55 * len(cc))])
        tx, ty = c[-1]
        d = 1 if a >= 0 else -1
        p = _bezier((tx, ty), (tx + d * 0.10 * H, ty + 0.08 * H), (tx + d * 0.15 * H, ty - 0.12 * H), 34)
        ax.plot(p[:, 0], p[:, 1], color=RGRAIN_DK, lw=0.5, zorder=4)
        for j in range(6, 34, 3):
            ang = np.degrees(np.arctan2(*(p[j] - p[j - 1])[::-1]))
            for off in (-1, 1):
                gx = p[j, 0] + off * 0.011 * H * np.cos(np.radians(ang + 90))
                gy = p[j, 1] + off * 0.011 * H * np.sin(np.radians(ang + 90))
                ax.add_patch(Ellipse((gx, gy), 0.022 * H, 0.011 * H, angle=ang + off * 28, fc=RGRAIN, ec=RGRAIN_DK, lw=0.15, zorder=4.2))
        if k == 5:
            anchors['grain'] = tuple(p[24])
    return anchors


def _lobed_leaf(ax, cx, cy, L, W, ang, fc=CLEAF, ec=CLEAF_DK, lobes=4, z=3):
    t = np.linspace(0, 2 * np.pi, 160)
    rx = L / 2 * (1 + 0.0 * t); ry = W / 2
    # lyrate leaf: broad rounded tip, narrower base with gentle lobes
    widen = 0.72 + 0.28 * (1 + np.cos(t)) / 2
    xs = rx * np.cos(t); ys = ry * np.sin(t) * widen * (1 + 0.10 * np.sin(lobes * 1.5 * t) ** 2)
    r = np.radians(ang)
    X = cx + xs * np.cos(r) - ys * np.sin(r); Y = cy + xs * np.sin(r) + ys * np.cos(r)
    ax.add_patch(Polygon(np.c_[X, Y], closed=True, fc=fc, ec=ec, lw=0.35, zorder=z))
    x0, y0 = cx - L / 2 * np.cos(r), cy - L / 2 * np.sin(r); x1, y1 = cx + L / 2 * 0.9 * np.cos(r), cy + L / 2 * 0.9 * np.sin(r)
    ax.plot([x0, x1], [y0, y1], color=ec, lw=0.25, zorder=z + 0.1)
    return (cx + 0.15 * L * np.cos(r), cy + 0.15 * L * np.sin(r))


def _flower(ax, x, y, s, z=6):
    for k in range(4):
        a = np.radians(45 + 90 * k)
        ax.add_patch(Ellipse((x + 0.55 * s * np.cos(a), y + 0.55 * s * np.sin(a)), 1.0 * s, 0.75 * s, angle=np.degrees(a),
                             fc=FLOWER, ec=FLOWER_DK, lw=0.15, zorder=z))
    ax.add_patch(Circle((x, y), 0.25 * s, fc='#E0B40E', ec='none', zorder=z + 0.1))


def canola(ax, x, y, H):
    """flowering canola plant; returns anchors for leaf and flowers"""
    anchors = {}
    SC = '#86AE77'
    c = stem(ax, x, y, y + 0.82 * H, 0.034 * H, 0.014 * H, bend=-0.015 * H, fc=SC, ec=CLEAF_DK)
    # side branches (racemes)
    brs = []
    for f, s, L, sp in ((0.46, 1, 0.36, 0.22), (0.54, -1, 0.33, 0.20), (0.63, 1, 0.24, 0.13), (0.70, -1, 0.20, 0.11)):
        i = int(f * (len(c) - 1)); b = c[i]
        e = (b[0] + s * sp * H, b[1] + L * H)
        bc = _bezier(tuple(b), (b[0] + s * 0.6 * sp * H, b[1] + 0.25 * L * H), e, 20)
        ax.plot(bc[:, 0], bc[:, 1], color=SC, lw=0.85, zorder=2.5, solid_capstyle='round')
        brs.append(bc)
    # basal lobed leaves and clasping stem leaves
    pts = [(-0.14, 0.08, 0.32, 0.14, 165), (0.14, 0.07, 0.32, 0.14, 15), (-0.10, 0.17, 0.26, 0.11, 140),
           (0.11, 0.18, 0.25, 0.10, 40)]
    for k, (dx, dy, L, W, ang) in enumerate(pts):
        a = _lobed_leaf(ax, x + dx * H, y + dy * H, L * H, W * H, ang, z=3 + 0.01 * k)
        if k == 1:
            anchors['leaf'] = a
    anchors['shoot'] = tuple(c[int(0.47 * (len(c) - 1))])
    for f, s in ((0.30, -1), (0.38, 1)):
        i = int(f * (len(c) - 1)); b = c[i]
        leaf(ax, tuple(b), (b[0] + s * 0.07 * H, b[1] + 0.07 * H), (b[0] + s * 0.15 * H, b[1] + 0.06 * H), 0.055 * H,
             fc=CLEAF, ec=CLEAF_DK, z=3.2, base_frac=0.7)
    # racemes: siliques along the axis, a cluster of four-petal flowers at each tip
    tips = [c] + brs
    for k, tc in enumerate(tips):
        tx, ty = tc[-1]
        nb = 4 if k == 0 else 3
        for j in range(nb):
            jj = max(2, len(tc) - 3 - 3 * j); px, py = tc[jj]; s = 1 if j % 2 else -1
            ax.plot([px, px + s * 0.032 * H], [py, py + 0.04 * H], color=POD, lw=0.9, zorder=5, solid_capstyle='round')
        for (fx, fy) in ((0, 0.018), (-0.024, 0.002), (0.024, 0.006), (-0.012, 0.036), (0.014, 0.038), (0.0, 0.054)):
            _flower(ax, tx + fx * H, ty + fy * H, 0.021 * H)
        if k == 0:
            anchors['flower'] = (tx, ty + 0.03 * H)
    return anchors


def seedling(ax, x, y, H):
    """young canola shoot: hypocotyl, two cotyledons and a first true leaf"""
    stem(ax, x, y, y + 0.50 * H, 0.07 * H, 0.05 * H, bend=0.02 * H, fc='#9CC58A', ec=CLEAF_DK)
    for s in (-1, 1):
        ax.add_patch(Ellipse((x + s * 0.24 * H, y + 0.58 * H), 0.46 * H, 0.26 * H, angle=s * 20, fc=CLEAF, ec=CLEAF_DK, lw=0.35, zorder=3))
    leaf(ax, (x, y + 0.52 * H), (x + 0.14 * H, y + 0.80 * H), (x + 0.04 * H, y + 1.0 * H), 0.26 * H, fc='#9CC58A', ec=CLEAF_DK, z=3.5, base_frac=0.6)
    return {'shoot': (x + 0.05 * H, y + 0.75 * H)}


def tissue(ax, pt, text, color, dx=1.2, dy=0.0, ha='left', fs=6.0, r=0.9, z=8, ec=None):
    """crop-coloured marker on a sampled tissue with a short black label (white halo keeps it legible on leaves).
    Returns (marker, text) so that the caller can include both in the plant's bounding box."""
    import matplotlib.patheffects as pe
    c = Circle(pt, r, fc=color, ec=ec or '#2E2E2E', lw=1.0, zorder=z)
    ax.add_patch(c)
    t = ax.text(pt[0] + dx, pt[1] + dy, text, ha=ha, va='center', fontsize=fs, zorder=z + 0.1)
    t.set_path_effects([pe.withStroke(linewidth=1.8, foreground='white')])
    return c, t


def callout(ax, pt, txt_xy, text, color, ha='left', fs=6.0, r=0.75, lw=0.4, z=8, va='center'):
    """crop-coloured marker on a tissue, thin leader to a black label"""
    ax.add_patch(Circle(pt, r, fc=color, ec='black', lw=0.4, zorder=z))
    ax.plot([pt[0], txt_xy[0]], [pt[1], txt_xy[1]], color='#4D4D4D', lw=lw, zorder=z - 0.5)
    ax.text(txt_xy[0] + (0.5 if ha == 'left' else -0.5), txt_xy[1], text, ha=ha, va=va, fontsize=fs, zorder=z)


# ---------------------------------------------------------------- small line-art icons (black / grey)
def icon_dna(ax, x, y, w, h, col='#555555', lw=0.6, z=5):
    t = np.linspace(0, 2 * np.pi * 1.5, 80)
    xs = x + w * t / t.max()
    for ph in (0, np.pi):
        ax.plot(xs, y + h / 2 + h / 2 * np.sin(t + ph), color=col, lw=lw, zorder=z)
    for k in np.linspace(0.06, 0.94, 9):
        tt = k * t.max()
        ax.plot([x + w * k] * 2, [y + h / 2 + h / 2 * np.sin(tt), y + h / 2 + h / 2 * np.sin(tt + np.pi)], color=col, lw=lw * 0.5, zorder=z)


def icon_peaks(ax, x, y, w, h, col='#333333', lw=0.6, z=5):
    hs = [0.35, 0.8, 0.25, 1.0, 0.45, 0.6, 0.2, 0.7]
    for k, f in enumerate(hs):
        xx = x + w * (k + 0.5) / len(hs)
        ax.plot([xx, xx], [y, y + h * f], color=col, lw=lw, zorder=z, solid_capstyle='butt')
    ax.plot([x, x + w], [y, y], color=col, lw=lw * 0.7, zorder=z)


def icon_wave(ax, x, y, w, h, col='#CC79A7', lw=0.8, z=5):
    t = np.linspace(0, 1, 60)
    ax.plot(x + w * t, y + h / 2 + h / 2 * np.sin(2 * np.pi * 2.2 * t) * (0.6 + 0.4 * t), color=col, lw=lw, zorder=z)


def icon_linear(ax, x, y, s, col='#333333', z=5):
    rng = np.random.RandomState(3); xs = np.linspace(0.12, 0.88, 7); ys = 0.1 + 0.8 * xs + rng.normal(0, 0.06, 7)
    ax.scatter(x + s * xs, y + s * np.clip(ys, 0.05, 0.95), s=1.6, color=col, lw=0, zorder=z)
    ax.plot([x + 0.05 * s, x + 0.95 * s], [y + 0.12 * s, y + 0.88 * s], color=col, lw=0.7, zorder=z)
    ax.plot([x, x, x + s], [y + s, y, y], color=col, lw=0.4, zorder=z)


def icon_curve(ax, x, y, s, col='#333333', z=5):
    xs = np.linspace(0.05, 0.95, 40); ys = 0.15 + 0.7 / (1 + np.exp(-10 * (xs - 0.5)))
    ax.plot(x + s * xs, y + s * ys, color=col, lw=0.7, zorder=z)
    ax.plot([x, x, x + s], [y + s, y, y], color=col, lw=0.4, zorder=z)


def icon_tree(ax, x, y, s, col='#333333', z=5):
    P = {'r': (0.5, 0.9), 'a': (0.25, 0.5), 'b': (0.75, 0.5), 'c': (0.1, 0.1), 'd': (0.4, 0.1), 'e': (0.62, 0.1), 'f': (0.9, 0.1)}
    for u, v in (('r', 'a'), ('r', 'b'), ('a', 'c'), ('a', 'd'), ('b', 'e'), ('b', 'f')):
        ax.plot([x + s * P[u][0], x + s * P[v][0]], [y + s * P[u][1], y + s * P[v][1]], color=col, lw=0.5, zorder=z)
    for k, (px, py) in P.items():
        ax.add_patch(Circle((x + s * px, y + s * py), 0.07 * s, fc='white', ec=col, lw=0.5, zorder=z + 0.1))


def icon_nn(ax, x, y, s, col='#333333', z=5):
    L = [[0.2, 0.5, 0.8], [0.12, 0.37, 0.63, 0.88], [0.5]]
    xs = [0.08, 0.5, 0.92]
    for i in range(2):
        for a in L[i]:
            for b in L[i + 1]:
                ax.plot([x + s * xs[i], x + s * xs[i + 1]], [y + s * a, y + s * b], color='#9A9A9A', lw=0.25, zorder=z)
    for i, col_ in enumerate(L):
        for a in col_:
            ax.add_patch(Circle((x + s * xs[i], y + s * a), 0.065 * s, fc='white', ec=col, lw=0.5, zorder=z + 0.1))


def icon_stack(ax, x, y, s, col='#333333', z=5):
    for k in range(3):
        ax.add_patch(Rectangle((x + 0.1 * s + 0.08 * s * k, y + 0.12 * s + 0.2 * s * k), 0.62 * s, 0.32 * s, fc='white', ec=col, lw=0.5, zorder=z + k * 0.1))


def icon_tiles(ax, x, y, w, h, cols, nrow=4, ncol=3, seed=2, z=5):
    rng = np.random.RandomState(seed)
    cw, ch = w / ncol, h / nrow
    for j in range(ncol):
        for i in range(nrow):
            a = 0.35 + 0.65 * rng.rand()
            ax.add_patch(Rectangle((x + j * cw + 0.15, y + i * ch + 0.15), cw - 0.3, ch - 0.3, fc=cols[j], alpha=a, ec='none', zorder=z))


def icon_card(ax, x, y, w, h, z=5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.6', fc='white', ec='#555555', lw=0.6, zorder=z))
    rng = np.random.RandomState(1)
    for k in range(4):
        xx = x + w * (0.2 + 0.2 * k); m = y + h * (0.32 + 0.12 * k); e = h * (0.12 + 0.02 * rng.rand())
        ax.plot([xx, xx], [m - e, m + e], color='#555555', lw=0.5, zorder=z + 0.1)
        ax.plot([xx - 0.35, xx + 0.35], [m - e] * 2, color='#555555', lw=0.5, zorder=z + 0.1)
        ax.plot([xx - 0.35, xx + 0.35], [m + e] * 2, color='#555555', lw=0.5, zorder=z + 0.1)
        ax.add_patch(Circle((xx, m), 0.32, fc='#333333', ec='none', zorder=z + 0.2))


def icon_scatter(ax, x, y, s, col='#333333', z=5):
    rng = np.random.RandomState(5); xs = rng.rand(14) * 0.8 + 0.1; ys = np.clip(xs + rng.normal(0, 0.1, 14), 0.05, 0.95)
    ax.scatter(x + s * xs, y + s * ys, s=1.4, color=col, lw=0, zorder=z)
    ax.plot([x + 0.05 * s, x + 0.95 * s], [y + 0.05 * s, y + 0.95 * s], color=col, lw=0.4, ls=(0, (2, 1.5)), zorder=z)
    ax.plot([x, x, x + s], [y + s, y, y], color=col, lw=0.4, zorder=z)


# ---------------------------------------------------------------- v2: plant layout without overlap
from matplotlib.transforms import Affine2D as _Aff


def _drawables(ax):
    return [a for a in ax.get_children()
            if isinstance(a, (mpl.patches.Patch, mpl.lines.Line2D, mpl.collections.Collection)) and a is not ax.patch
            and not isinstance(a, mpl.spines.Spine)]


def _xy(a):
    if isinstance(a, mpl.lines.Line2D):
        return np.asarray(a.get_xydata(), float)
    if isinstance(a, mpl.patches.Patch):
        return a.get_path().transformed(a.get_patch_transform()).vertices
    if isinstance(a, mpl.collections.Collection):
        return np.asarray(a.get_offsets(), float)
    return np.zeros((0, 2))


def _extent(arts):
    xy = np.vstack([_xy(a) for a in arts if len(_xy(a))])
    return xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()


def flatten(arts, sx=1.0, sy=1.0, floor=1.0, small_mm=2.5, drop_below=0.5):
    """make illustration strokes compatible with the 1-pt line floor without thickening fine detail:
    edges of small shapes (< small_mm) are removed, other edges and lines are raised to `floor`,
    hair-lines thinner than `drop_below` pt (midribs, silks, rootlets) are removed"""
    for a in list(arts):
        if isinstance(a, mpl.patches.Patch):
            lw = a.get_linewidth()
            if 0 < lw < floor:
                x0, x1, y0, y1 = _extent([a])
                if max((x1 - x0) * sx, (y1 - y0) * sy) < small_mm:
                    a.set_linewidth(0); a.set_edgecolor('none')
                else:
                    a.set_linewidth(floor)
        elif isinstance(a, mpl.lines.Line2D):
            lw = a.get_linewidth()
            if 0 < lw < drop_below:
                a.remove(); arts.remove(a)
            elif 0 < lw < floor:
                a.set_linewidth(floor)


def measure(fn, H=1.0):
    """extent of a plant drawn at (0, 0) with height H: (xmin, xmax, ymin, ymax)"""
    import matplotlib.pyplot as _plt
    f = _plt.figure(); a = f.add_axes([0, 0, 1, 1])
    fn(a, 0.0, 0.0, H)
    e = _extent(_drawables(a))
    _plt.close(f)
    return e


def place(ax, fn, x0, y0, H, sx=1.0):
    """draw plant `fn` with its left edge at x0 and its base on y0, squeezed horizontally by sx.
    Returns (anchors, artists, bbox) in the axes' data units (mm)."""
    before = {id(a) for a in _drawables(ax)}
    anchors = fn(ax, 0.0, 0.0, H)
    arts = [a for a in _drawables(ax) if id(a) not in before]
    xmin, xmax, ymin, ymax = _extent(arts)
    T = _Aff().translate(-xmin, 0).scale(sx, 1.0).translate(x0, y0)
    for a in arts:
        a.set_transform(T + ax.transData)
    flatten(arts, sx=sx)
    anchors = {k: tuple(T.transform(v)) for k, v in anchors.items()}
    return anchors, arts, (x0, x0 + sx * (xmax - xmin), y0 + ymin, y0 + ymax)


def plant_row(ax, x0, x1, y0, Hmax, fns=None, sx=0.86, gap_min=3.0):
    """lay plants side by side in [x0, x1] on a common baseline y0 with equal drawn heights (<= Hmax).
    Each plant gets its own box; the boxes are separated by >= gap_min mm."""
    fns = fns or (maize, rice, canola)
    ext = [measure(f) for f in fns]
    w = [(e[1] - e[0]) * sx for e in ext]; h = [e[3] for e in ext]
    k = sum(wi / hi for wi, hi in zip(w, h))
    Hb = min(Hmax, (x1 - x0 - gap_min * (len(fns) - 1)) / k)
    widths = [wi / hi * Hb for wi, hi in zip(w, h)]
    gap = (x1 - x0 - sum(widths)) / (len(fns) - 1)
    out, cur = [], x0
    for f, hi, wd in zip(fns, h, widths):
        anchors, arts, bb = place(ax, f, cur, y0, Hb / hi, sx)
        out.append(dict(anchors=anchors, artists=arts, bbox=bb, H=Hb / hi, drawn_height=Hb))
        cur += wd + gap
    return out


def group_boxes_mm(ax, groups):
    """data-unit (mm) bounding box of each group of artists, text included (needs a drawn canvas)"""
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    boxes = []
    for g in groups:
        xs, ys = [], []
        for a in g:
            if a is None or not a.get_visible():
                continue
            bb = a.get_window_extent(r)
            (bx0, by0), (bx1, by1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
            xs += [bx0, bx1]; ys += [by0, by1]
        boxes.append((min(xs), max(xs), min(ys), max(ys)))
    return boxes


def min_gap_mm(boxes):
    """smallest horizontal gap between consecutive boxes (negative = overlap)"""
    return min(b[0] - a[1] for a, b in zip(boxes[:-1], boxes[1:]))
