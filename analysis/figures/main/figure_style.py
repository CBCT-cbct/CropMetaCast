"""Matplotlib house style used by the figure scripts (font sizes, spines, line widths, embedded TrueType fonts)."""
import matplotlib as mpl


def apply_figure_style(*, frame="open", font=None, sizes=(8, 7, 6), grid=False):
    """frame: 'open' (left and bottom spines), 'boxed' (all four) or 'none'; sizes: (base, legend, tick) in pt."""
    if frame not in ("open", "boxed", "none"):
        raise ValueError("frame must be 'open', 'boxed' or 'none'")
    base, legend, tick = sizes
    boxed = frame == "boxed"
    rc = {"font.family": "sans-serif", "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
          "legend.fontsize": legend, "xtick.labelsize": tick, "ytick.labelsize": tick,
          "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
          "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
          "axes.spines.top": boxed, "axes.spines.right": boxed,
          "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
          "axes.grid": bool(grid), "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 300,
          "savefig.bbox": "tight", "axes.titleweight": "normal", "axes.titlelocation": "left",
          "axes.labelweight": "normal", "lines.linewidth": 1.2, "patch.linewidth": 0.6,
          "pdf.fonttype": 42, "ps.fonttype": 42}
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)


def panel_letter(ax, letter, dx=-0.1, dy=1.05, size=8):
    """Bold lower-case panel letter at (dx, dy) in axes-fraction coordinates."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=size, fontweight="bold", ha="left", va="top")
