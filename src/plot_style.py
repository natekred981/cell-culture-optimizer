"""One palette and a few axis habits, shared by every figure in `figures/`.

Split out of `plot_search` when a second plotting module appeared. Nothing here
knows anything about the problem -- it is colour and whitespace only -- so it
carries no risk of the figures and the harness drifting apart on anything that
matters.

Colour choices worth stating, since figures get copied:

  * Fold change is a magnitude, so it gets a sequential blue ramp.
  * Uncertainty is a different kind of quantity and gets a ramp of its own,
    light to warm, so that "high" never reads as "more growth".
  * One accent for things a method chose, one ink for conclusions.
"""

from matplotlib.colors import LinearSegmentedColormap

# Sequential blue ramp, light -> dark, for fold change (a magnitude).
BLUE_STEPS = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
              "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
BLUES = LinearSegmentedColormap.from_list("blues", BLUE_STEPS)

# Sequential warm ramp for posterior standard deviation. Deliberately not the
# blues: a figure of uncertainty beside a figure of growth should not invite
# the reader to compare their shades.
SAND_STEPS = ["#fdf4ec", "#fbe6d3", "#f8d3b2", "#f5bd8c", "#f2a566", "#ef8d45",
              "#e9762c", "#d4631f", "#b55218", "#8f4012"]
SAND = LinearSegmentedColormap.from_list("sand", SAND_STEPS)

ACCENT = "#f47230"     # what a method chose
SECOND = "#2370cd"     # the second arm in a comparison
NEUTRAL = "#666666"    # secondary text, starting wells
INK = "#191919"        # primary text, conclusions
SURFACE = "#ffffff"


def bare(ax, x_label=None, y_label=None):
    """Strip the frame and set the axis labels in the shared register."""
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=NEUTRAL, labelsize=9)
    if x_label:
        ax.set_xlabel(x_label, fontsize=10, color=NEUTRAL, labelpad=8)
    if y_label:
        ax.set_ylabel(y_label, fontsize=10, color=NEUTRAL, labelpad=8)
    return ax


def colorbar(fig, mesh, ax, label):
    bar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.02)
    bar.set_label(label, fontsize=9.5, color=NEUTRAL)
    bar.ax.tick_params(colors=NEUTRAL, labelsize=8.5)
    bar.outline.set_visible(False)
    return bar


def save(fig, path):
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {path}")
