"""Shared plotting palette and axis styling for mRNA figures."""

import numpy as np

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
DIVERGING = ("#0072B2", "#9BB7C9", "#F2F2F2", "#E8B4A2", "#D55E00")
ACCENT = {"up": "#D55E00", "down": "#0072B2", "ns": "#9AA0A6", "neutral": "#9AA0A6"}
TEXT = "#2F3740"
MUTED = "#5C6773"
GRID = "#E4E8EC"
AXIS = "#B8C0C8"
BRACKET = "#4A5560"

_THEME = {
    "palette": PALETTE,
    "font_size": 10.0,
    "axes_titlesize": 11.0,
    "dpi": 150,
    "grid": False,
    "despine": True,
    "significance_color": BRACKET,
}


def color_cycle(n):
    """Repeat the package palette deterministically for n categories."""
    if n < 0:
        raise ValueError("n must be nonnegative.")
    palette = _THEME["palette"]
    return [palette[i % len(palette)] for i in range(n)]


def theme_value(key):
    if key not in _THEME:
        raise KeyError(f"Unknown theme setting: {key!r}.")
    return _THEME[key]
