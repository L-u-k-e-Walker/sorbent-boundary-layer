"""Shared figure style.  Categorical slots follow a fixed, CVD-checked order;
each model / entity keeps the same colour in every figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

# categorical slots (fixed order)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

# one colour per model, used everywhere
MODEL = {
    "2d": TEXT,              # full conjugate simulation (reference)
    "solid_exact": BLUE,     # exact solid diffusion, surface at equilibrium with bulk air
    "ldf_solid": ORANGE,     # classic LDF, no gas side
    "ldf_series": AQUA,      # LDF + laminar film in series
    "strip": MAGENTA,        # local k(x) strips, no conjugate interaction
    "slab_kavg": YELLOW,     # exact slab + plate-averaged film
}
MODEL_LABEL = {
    "2d": "2-D conjugate simulation",
    "solid_exact": "solid diffusion only (no boundary layer)",
    "ldf_solid": "LDF, solid only (15D/R² type)",
    "ldf_series": "LDF + film resistance in series",
    "strip": "local k(x) strips (no conjugate coupling)",
    "slab_kavg": "1-D slab + plate-avg. film k",
}

# sequential blue ramp (light -> dark)
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
             "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
ORANGE_RAMP = ["#fde4d4", "#fbc9a8", "#f8ad7c", "#f69155", "#f47230", "#d95f22", "#b84e1a"]
CMAP_C = LinearSegmentedColormap.from_list("conc", ["#ffffff"] + BLUE_RAMP)
CMAP_Q = LinearSegmentedColormap.from_list("load", ["#ffffff"] + ORANGE_RAMP)


def ordinal_blues(n: int):
    """n ordinal steps from ramp step 250 to 700 (clears 2:1 on white)."""
    steps = BLUE_RAMP[3:]
    if n == 1:
        return [steps[-1]]
    return [steps[round(k * (len(steps) - 1) / (n - 1))] for k in range(n)]


def setup():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#b3b3b3",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.labelcolor": TEXT2,
        "ytick.labelcolor": TEXT2,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "text.color": TEXT,
    })
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)


def save(fig, name: str):
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def label_ends(ax, x, ys, labels, min_gap=None, **kw):
    """Direct labels at line ends, nudged apart vertically so they never overlap."""
    import numpy as np
    ys = np.asarray(ys, dtype=float)
    lo, hi = ax.get_ylim()
    gap = min_gap if min_gap is not None else 0.045 * (hi - lo)
    order = np.argsort(ys)
    placed = ys[order].copy()
    for k in range(1, len(placed)):
        placed[k] = max(placed[k], placed[k - 1] + gap)
    style = dict(fontsize=8, color=TEXT2, va="center", ha="left")
    style.update(kw)
    xs = np.broadcast_to(np.asarray(x, dtype=float), ys.shape)
    for k, idx in enumerate(order):
        ax.text(xs[idx], placed[k], labels[idx], **style)
