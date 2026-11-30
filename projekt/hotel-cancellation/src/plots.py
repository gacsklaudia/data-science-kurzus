"""Shared figure style: claim titles, axis labels with units, a source line, recessive grid."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .hotel import HOTEL_COLORS, SOURCE

FIG_DIR = "figures"
GREY = "#9c9c9c"
TEXT_2 = "#666666"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1f63b4", "#e6e6e6", "#c8383a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#257de0", "#0b2f5c"])
_counter = {"n": 0}


def setup():
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "axes.grid": True,
        "grid.color": "#e9e9e9", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.labelcolor": "#333333", "figure.titlesize": 13, "figure.titleweight": "bold",
    })


def finish(fig, name: str, title: str | None = None, source: bool = True, note: str | None = None):
    """Add the claim title and the source line, save to figures/NN_name.png and show."""
    _counter["n"] += 1
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    footer = " · ".join(t for t in [note, SOURCE if source else None] if t)
    if footer:
        fig.text(0.01, -0.02, footer, fontsize=7.5, color=TEXT_2, ha="left", va="top")
    path = os.path.join(FIG_DIR, f"{_counter['n']:02d}_{name}.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.show()
    return path


def hotel_legend(ax, loc="best"):
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=c, lw=2, label=h) for h, c in HOTEL_COLORS.items()]
    ax.legend(handles=handles, loc=loc)


def pct_axis(ax, axis="y"):
    from matplotlib.ticker import PercentFormatter
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0, decimals=0))


def grouped_rate_bars(ax, frame, col, order=None, min_n=100, target="is_canceled", label_n=True):
    """Horizontal bars: cancellation rate per category, the two hotels side by side."""
    g = frame.groupby([col, "hotel"])[target].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= min_n]
    if order is None:
        order = g.groupby(col)["mean"].mean().sort_values().index.tolist()
    order = [o for o in order if o in set(g[col])]
    y = np.arange(len(order))
    h = 0.38
    for i, (hotel, color) in enumerate(HOTEL_COLORS.items()):
        sub = g[g["hotel"] == hotel].set_index(col).reindex(order)
        pos = y + (i - 0.5) * h
        ax.barh(pos, sub["mean"], height=h - 0.04, color=color, label=hotel)
        if label_n:
            for p_, m_, n_ in zip(pos, sub["mean"], sub["size"]):
                if np.isfinite(m_):
                    ax.text(m_ + 0.01, p_, f"{m_:.0%}  (n={int(n_):,})", va="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(y, [str(o) for o in order])
    ax.set_xlim(0, 1.18)
    pct_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    return order
