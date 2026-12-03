"""Shared styling for generated report figures."""
from contextlib import contextmanager

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

# Report figures. DejaVu Sans ships with Matplotlib.
FIGURE_TITLE_SIZE = 15
FIGURE_TITLE_WEIGHT = "bold"
FIGURE_LEGEND_MARGIN = .15
FIGURE_HEATMAP_EDGE = "white"
FIGURE_HEATMAP_LINEWIDTH = .36
FIGURE_MODELS = ("#505d67", "#0072a8", "#007954", "#aa491b", "#773b8a", "#936600")
FIGURE_LANDMARKS = ("#193751", "#007a72", "#a34a26", "#795197")
FIGURE_LINESTYLES = ("-", "--", "-.", ":")
FIGURE_COVERAGE = ("#f4f8fa", "#c2dce4", "#639eb4", "#193751")
FIGURE_MASKING = ("#a34a26", "#f7f8f8", "#193751")
FIGURE_REFERENCE = "#64717a"
FIGURE_RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": "#20262b",
    "axes.edgecolor": "#7d898f",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "text.color": "#20262b",
    "xtick.color": "#20262b",
    "ytick.color": "#20262b",
    "grid.color": "#e8edef",
    "grid.linewidth": 0.65,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
    "legend.fontsize": 8.3,
    "savefig.dpi": 180,
}


@contextmanager
def figure_style():
    with mpl.rc_context(FIGURE_RC):
        yield


def heatmap(ax, values, colors, low, high, rows, columns):
    palette = LinearSegmentedColormap.from_list("report", colors)
    image = ax.pcolormesh(values, cmap=palette, vmin=low, vmax=high, edgecolors=FIGURE_HEATMAP_EDGE,
                         linewidth=FIGURE_HEATMAP_LINEWIDTH)
    ax.set(xticks=[i + .5 for i in range(len(columns))], xticklabels=columns,
           yticks=[i + .5 for i in range(len(rows))], yticklabels=rows, xlabel="Landmark (days)")
    ax.set_ylim(len(rows), 0)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def lab_labels(labs):
    names = {"bun": "BUN", "ldh": "LDH", "crp": "CRP", "b2m": "B2M", "m_protein": "M protein",
             "kappa_flc": "Kappa FLC", "lambda_flc": "Lambda FLC", "igg": "IgG", "iga": "IgA", "igm": "IgM"}
    return [names.get(lab, lab.replace("_", " ").capitalize()) for lab in labs]


def colorbar(fig, image, axes, label, percent=False):
    options = {"ticks": (0, .25, .5, .75, 1), "format": PercentFormatter(1)} if percent else {}
    bar = fig.colorbar(image, ax=axes, label=label, **options)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
