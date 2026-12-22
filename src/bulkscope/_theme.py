"""Shared plotting palette, theme settings, and axis styling for bulkscope figures."""

from contextlib import contextmanager

from ._core import dependency

PALETTE = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#8C564B",
    "#7F7F7F",
)
SEQUENTIAL = ("#F4F8FB", "#B9D6EA", "#6FA8CC", "#2E7CA8", "#0D4A6B")
DIVERGING = ("#0072B2", "#9BB7C9", "#F7F8FA", "#E8B4A2", "#D55E00")
ACCENT = {"up": "#D55E00", "down": "#0072B2", "ns": "#B9C0C7", "neutral": "#9AA0A6"}
TEXT = "#2F3740"
MUTED = "#5C6773"
GRID = "#E4E8EC"
AXIS = "#B8C0C8"
BRACKET = "#4A5560"

_DEFAULTS = {
    "palette": PALETTE,
    "sequential": SEQUENTIAL,
    "diverging": DIVERGING,
    "up_color": ACCENT["up"],
    "down_color": ACCENT["down"],
    "ns_color": ACCENT["ns"],
    "grid_color": GRID,
    "text_color": TEXT,
    "muted_color": MUTED,
    "axis_color": AXIS,
    "significance_color": BRACKET,
    "font_size": 10.0,
    "title_size": 11.0,
    "label_size": 10.0,
    "tick_size": 9.0,
    "dpi": 150,
    "grid": False,
    "despine": True,
}
_THEME = dict(_DEFAULTS)


def get_theme():
    """Return a copy of the active plotting theme."""
    return dict(_THEME)


def reset_theme():
    """Restore the default theme."""
    _THEME.clear()
    _THEME.update(_DEFAULTS)
    return dict(_THEME)


def set_theme(**kwargs):
    """Update the active plotting theme used by every ``bs.pl`` function.

    Recognized keys include palette, sequential, diverging, up_color,
    down_color, ns_color, grid_color, text_color, muted_color, axis_color,
    significance_color, font_size, title_size, label_size, tick_size, dpi,
    grid, and despine. Unknown keys raise KeyError.
    """
    unknown = sorted(set(kwargs) - set(_DEFAULTS))
    if unknown:
        raise KeyError(f"Unknown theme setting(s): {unknown}.")
    if "palette" in kwargs and not len(kwargs["palette"]):
        raise ValueError("palette must contain at least one colour.")
    if "sequential" in kwargs and len(kwargs["sequential"]) < 2:
        raise ValueError("sequential must contain at least two colours.")
    _THEME.update(kwargs)
    return dict(_THEME)


@contextmanager
def use_theme(**kwargs):
    """Temporarily apply theme overrides inside a with block."""
    saved = dict(_THEME)
    try:
        yield set_theme(**kwargs)
    finally:
        _THEME.clear()
        _THEME.update(saved)


def color_cycle(n, palette=None):
    """Repeat the active palette deterministically for n categories."""
    if n < 0:
        raise ValueError("n must be nonnegative.")
    colors = list(_THEME["palette"] if palette is None else palette)
    if not colors:
        raise ValueError("palette must contain at least one colour.")
    return [colors[index % len(colors)] for index in range(n)]


def sequential_cmap():
    """Continuous colour map for significance or magnitude encodings."""
    colors = dependency("matplotlib.colors", "plot")
    return colors.LinearSegmentedColormap.from_list(
        "bulkscope_sequential", list(_THEME["sequential"])
    )


def diverging_cmap():
    """Continuous diverging colour map (low = blue, high = orange)."""
    colors = dependency("matplotlib.colors", "plot")
    return colors.LinearSegmentedColormap.from_list(
        "bulkscope_diverging", list(_THEME["diverging"])
    )


def theme_value(key):
    if key not in _THEME:
        raise KeyError(f"Unknown theme setting: {key!r}.")
    return _THEME[key]


def apply_axes_style(ax, *, grid=None, despine=None):
    """Apply theme typography, spines, ticks, and optional grid to one Axes."""
    theme = _THEME
    ax.tick_params(
        axis="both",
        labelsize=theme["tick_size"],
        colors=theme["muted_color"],
        length=3,
        width=0.8,
    )
    hide = theme["despine"] if despine is None else despine
    for side, spine in ax.spines.items():
        if hide and side in {"top", "right"}:
            spine.set_visible(False)
        spine.set_color(theme["axis_color"])
        spine.set_linewidth(0.9)
    ax.xaxis.label.set_color(theme["text_color"])
    ax.yaxis.label.set_color(theme["text_color"])
    ax.xaxis.label.set_size(theme["label_size"])
    ax.yaxis.label.set_size(theme["label_size"])
    if ax.get_title():
        ax.title.set_color(theme["text_color"])
        ax.title.set_size(theme["title_size"])
    if grid is False:
        ax.grid(False)
    elif grid is None:
        if theme["grid"]:
            ax.grid(True, axis="both", color=theme["grid_color"], linewidth=0.7)
            ax.set_axisbelow(True)
    else:
        axis = "both" if grid is True else grid
        ax.grid(True, axis=axis, color=theme["grid_color"], linewidth=0.7)
        ax.set_axisbelow(True)
    return ax


def wrap_terms(terms, wrap_width=35):
    """Wrap long term labels onto at most two lines at spaces or underscores."""
    from .pl import _gsea_labels

    return _gsea_labels(terms, wrap_width)
