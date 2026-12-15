"""The user's paper figure style for matplotlib (see SKILL.md and reference.png).

Usage in a figure script (Python 3, matplotlib):

    import paper_style as ps
    ps.apply()                                   # fonts, frame, grid, ticks
    fig, axes = plt.subplots(1, 2, figsize=ps.DOUBLE)
    ps.grouped_bars(axes[0], ["Sudden", "Gradual"], {"Proposed": [0.8, 0.7],
                    "Best baseline": [0.9, 0.8]})
    ps.reference_line(axes[1], 0.02, "Nominal alpha")
    ps.bottom_legend(fig, axes)                  # one frameless legend below all panels
    ps.save(fig, "figures/fig_name")             # vector PDF + PNG preview

"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------------ palette
RED = "#d62728"         # the proposed method, always
BLUE = "#1f77b4"        # the strongest or main baseline, always
GRAY = "#7f7f7f"        # reference lines (dashed) and minor baselines
LIGHT_RED = "#f08c8c"   # an ablation or variant of the proposed method
LIGHT_BLUE = "#8fbbe0"  # a variant of the baseline
EXTRA = ["#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]   # further series, in this fixed order
GRID = "#e3e3e3"
# one hatch pattern per bar series (same order as the colors), so bars stay apart in gray print
HATCHES = ["///", "\\\\\\", "...", "xxx", "---", "+++"]

# ------------------------------------------------------------------ sizes (inches)
# Draw every figure at the printed width of the journal and include the PDF at its natural
# size (no width=\textwidth scaling), so the set font size is the printed size in every figure.
TEXT_WIDTH = {"ieee": 7.16, "elsevier": 6.84}     # full text width; Elsevier cas-dc = 173.8 mm
SINGLE = (3.5, 2.6)     # one journal column
DOUBLE = (7.16, 3.0)    # full page width, two panels side by side
DOUBLE_TALL = (7.16, 4.6)


def apply(base: float = 9.0) -> None:
    """Serif fonts, one size for every text (titles, axis labels, tick labels, legend), all
    text black, full black frame, light horizontal grid, outward ticks."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base,
        "axes.titlesize": base,
        "axes.titleweight": "normal",
        "axes.titlepad": 6,
        "axes.labelsize": base,
        "xtick.labelsize": base,
        "ytick.labelsize": base,
        "legend.fontsize": base,
        "figure.titlesize": base,
        "figure.labelsize": base,        # fig.supxlabel / fig.supylabel
        "text.color": "black",
        "axes.titlecolor": "black",
        "axes.labelcolor": "black",
        "xtick.labelcolor": "black",
        "ytick.labelcolor": "black",
        "legend.labelcolor": "black",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.frameon": False,
        "hatch.linewidth": 0.6,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,          # embed TrueType: editable text in the PDF
        "ps.fonttype": 42,
    })


def shade(color, f: float = 0.55):
    """Darker shade of a color (hatch lines drawn on top of the bar)."""
    return tuple(f * c for c in mpl.colors.to_rgb(color))


def grouped_bars(ax, categories, series: dict, colors=None, hatches=None, width: float = 0.72,
                 rotate: int = 25) -> None:
    """Grouped bars without edges, each series with its own hatch pattern in a darker shade
    of its color; series = {label: values}. First series = proposed (red), second = baseline
    (blue) unless colors are given."""
    k = len(series)
    colors = colors or ([RED, BLUE] + EXTRA)[:k]
    hatches = hatches or HATCHES[:k]
    w = width / k
    x = np.arange(len(categories))
    for i, ((lab, vals), col, hat) in enumerate(zip(series.items(), colors, hatches)):
        ax.bar(x + (i - (k - 1) / 2) * w, vals, w, color=col, label=lab, linewidth=0,
               hatch=hat, hatchcolor=shade(col))
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=rotate, ha="right" if rotate else "center",
                       rotation_mode="anchor")


def panel_title(ax, i: int, text: str) -> None:
    """Title of panel i of a multi-panel figure with its letter: "(a) Load". The caption
    refers to the panels as (a), (b), (c)."""
    ax.set_title(f"({'abcdefghij'[i]}) {text}")


def reference_line(ax, y: float, label: str | None = None) -> None:
    """Gray dashed reference (nominal level, baseline value)."""
    ax.axhline(y, color=GRAY, lw=1.6, ls=(0, (4, 2.5)), label=label, zorder=3)


def bottom_legend(fig, axes, ncol: int | None = None, y: float = -0.02) -> None:
    """One frameless legend centered below all panels, reference lines first."""
    axes = np.atleast_1d(axes).ravel()
    seen, handles, labels = set(), [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in seen:
                seen.add(lab)
                handles.append(h)
                labels.append(lab)
    order = sorted(range(len(handles)), key=lambda i: 0 if hasattr(handles[i], "get_linestyle")
                   and not hasattr(handles[i], "patches") else 1)
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol or len(handles), frameon=False, handlelength=2.2, columnspacing=2.4)


def save(fig, stem, dpi: int = 300) -> None:
    """Vector PDF for the paper and a PNG preview, tight but with a small margin."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
