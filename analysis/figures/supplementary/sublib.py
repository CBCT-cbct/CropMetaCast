
exec(open('figwork/figlib.py',encoding='utf-8').read()); style()
mpl.rcParams.update({'font.size':6,'axes.labelsize':6.5,'axes.titlesize':6.5,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':6,'figure.facecolor':'white','savefig.facecolor':'white'})
def letter(fig, ax, ch, dx=-0.0, dy=0.0, x=None, y=None):
    bb = ax.get_position()
    fig.text(bb.x0 + dx if x is None else x, bb.y1 + 0.004 + dy if y is None else y, ch, fontsize=8, fontweight='bold', ha='right', va='bottom')
GREY='#555555'
import os
os.makedirs('sub/out',exist_ok=True)
def save_sup(fig, name):
    fig.savefig(f'sub/out/{name}.pdf'); fig.savefig(f'sub/out/{name}.png', dpi=300)
