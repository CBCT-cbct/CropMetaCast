
# figlib.py -- shared palette, labels and helpers for the six paper-1 figures
import os, json, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle
import sys as _sys
_sys.path.insert(0, 'figwork')
from figure_style import apply_figure_style
SRC = 'figwork/source_tables'
MM = 1/25.4
W2 = 180*MM                         # two-column width (inches)
# colour-blind-safe palette (Okabe-Ito / Tol). Crops and layers each keep one colour in every figure.
CROP = {'maize':'#E69F00','rice':'#0072B2','canola':'#009E73'}
LAYER = {'G':'#7F7F7F','T':'#CC79A7','GT':'#332288'}
LAYER_LAB = {'G':'G','T':'T','GT':'G+T'}
LAYER_MK = {'G':'o','T':'s','GT':'D'}
CLASS = {'primary':'#222222','specialised':'#BDBDBD'}
ALARM = '#D55E00'
DS_ORDER = ['CUBIC_leaf','CUBIC_kernel','WiDiv','AMP_kernel','Rice210','HZAU_leaf','HZAU_grain','IPK','Canola_RIPR']
DS_LAB = {'CUBIC_leaf':'CUBIC leaf','CUBIC_kernel':'CUBIC kernel','WiDiv':'WiDiv','AMP_kernel':'AMP kernel','Rice210':'Rice210','HZAU_leaf':'HZAU leaf',
          'HZAU_grain':'HZAU grain','IPK':'IPK','Canola_RIPR':'RIPR'}
DS_CROP = {'CUBIC_leaf':'maize','CUBIC_kernel':'maize','WiDiv':'maize','AMP_kernel':'maize','Rice210':'rice','HZAU_leaf':'rice','HZAU_grain':'rice','IPK':'canola','Canola_RIPR':'canola'}
FONT = 'Times New Roman'
def finalize_text(fig):
    """all figure text black and Times New Roman; white text that sits on dark fills becomes black on a white label"""
    import matplotlib.colors as _mc
    for t in fig.findobj(mpl.text.Text):
        if not t.get_text().strip(): continue
        c = _mc.to_rgb(t.get_color())
        t.set_fontfamily(FONT)
        if 0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2] > 0.8 and t.get_bbox_patch() is None:
            t.set_bbox(dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=1.0))
        t.set_color('black')
def _install_hook():
    from matplotlib.figure import Figure as _F
    if getattr(_F.savefig, '_bw', False): return
    _orig_sv = _F.savefig
    def _sv(self, *a, **k):
        finalize_text(self); return _orig_sv(self, *a, **k)
    _sv._bw = True; _F.savefig = _sv
def style():
    apply_figure_style(frame='open', font=FONT, sizes=(7,6.5,6))
    mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,
                         'xtick.major.size':2.5,'ytick.major.size':2.5,'lines.linewidth':0.9,'savefig.dpi':300,'figure.dpi':150,'savefig.bbox':'standard',
                         'font.family':[FONT,'DejaVu Sans'],'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
                         'mathtext.fontset':'custom','mathtext.rm':FONT,'mathtext.it':FONT+':italic','mathtext.bf':FONT+':bold','mathtext.sf':FONT,
                         'mathtext.tt':FONT,'mathtext.default':'it'})
    import matplotlib._mathtext as _mt; _mt.SHRINK_FACTOR=0.92
    _install_hook()
def letter(fig, ax, ch, dx=-0.0, dy=0.0, x=None, y=None):
    """bold lower-case panel letter, positioned in figure coordinates just outside the axes' top-left corner"""
    bb = ax.get_position()
    fig.text(bb.x0 + dx if x is None else x, bb.y1 + 0.004 + dy if y is None else y, ch, fontsize=8, fontweight='bold', ha='right', va='bottom')
def crop_strip(ax, x0, x1, crop, y=1.02, h=0.04):
    """thin crop-coloured bar above an axes (data coords on x, axes coords on y)"""
    ax.add_patch(Rectangle((x0, y), x1-x0, h, transform=ax.get_xaxis_transform(), color=CROP[crop], clip_on=False, lw=0))
def box(ax, x, y, w, h, text='', fc='white', ec='#444444', lw=0.6, fs=6.5, tc='black', ha='center', va='center', weight='normal', style='round,pad=0.01,rounding_size=0.8', z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw, zorder=z); ax.add_patch(p)
    if text: ax.text(x + (w/2 if ha=='center' else 0.8), y + h/2, text, ha=ha, va=va, fontsize=fs, color=tc, fontweight=weight, zorder=z+1)
    return p
def arrow(ax, x0, y0, x1, y1, color='#444444', lw=0.8, ms=6, style='-|>', rad=0.0):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw, connectionstyle=f'arc3,rad={rad}', zorder=3))
def check_fig(fig, name=''):
    """geometric check (layout self-check): overlapping visible text, text outside the canvas; tick labels outside axis limits are ignored"""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    skip = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim); eps = 1e-9 + 1e-6*(hi-lo)
            for tk in axis.get_major_ticks():
                if not (lo-eps <= tk.get_loc() <= hi+eps):
                    skip.add(tk.label1); skip.add(tk.label2)
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible() and t not in skip]
    ov = []
    for i,(a,ba) in enumerate(texts):
        for b,bb in texts[i+1:]:
            if ba.overlaps(bb): ov.append((a.get_text()[:30], b.get_text()[:30]))
    W,H = fig.bbox.width, fig.bbox.height
    out = [t.get_text()[:30] for t,bb in texts if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W+1 or bb.y1 > H+1]
    small = sorted({round(t.get_fontsize(),1) for t,_ in texts})
    print(f'[{name}] text n={len(texts)} overlaps={len(ov)} outside={len(out)} font sizes={small}')
    for o in ov[:12]: print('   overlap:', o)
    for o in out[:8]: print('   outside:', o)
    return ov, out

def A(fig, x, y, w, h, **kw):
    """axes from mm coordinates: x,y = left,top (mm from the figure's top-left corner), w,h in mm"""
    Wf, Hf = fig.get_size_inches()*25.4
    return fig.add_axes([x/Wf, 1-(y+h)/Hf, w/Wf, h/Hf], **kw)
def newfig(h_mm):
    return plt.figure(figsize=(180/25.4, h_mm/25.4))
def savefig(fig, name, outdir='figwork/out'):
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f'{outdir}/{name}.png', dpi=300); fig.savefig(f'{outdir}/{name}.pdf')
