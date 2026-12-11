"""Shared print colors for the effectiveness and ablation panels."""
from matplotlib.text import Text

from .plot_utils import COLORS, setup_style

DUSTY_BLUE = "#90A8C8"
ROSE = "#D3A1AE"
PEACH = "#E5C6AB"
TEAL = "#A3C2BE"
SLATE = "#70869F"
INK = "#202D44"

# Darker tones for text printed on white, in the same hue as the marks.
LABEL_INK = {
    DUSTY_BLUE: "#3E5677",
    ROSE: "#864B60",
    PEACH: "#765742",
    TEAL: "#416660",
    SLATE: "#455975",
    "white": INK,
    "#000000": INK,
    "black": INK,
}


def setup_result_colors():
    setup_style(palette=[ROSE, DUSTY_BLUE, PEACH, TEAL, SLATE, PEACH])
    COLORS.update(dark=INK, text="#38475A", grid="#D3DCE4", bg_box="#F1F4F7")


def finish_result_labels(fig):
    for label in fig.findobj(Text):
        ink = LABEL_INK.get(label.get_color())
        if ink is not None:
            label.set_color(ink)
