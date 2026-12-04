"""Minimal Matplotlib style for figures placed at their final A4 print size.

Call apply_style once per notebook/process. Defaults then apply to new plots,
including Seaborn plots unless a later theme or explicit keyword overrides them.
Existing artists and Plotly/Sweetviz reports are not restyled. Use subplots for
square plotting panels; rcParams alone cannot enforce an axes box aspect.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


MM_PER_INCH = 25.4
PAGE_WIDTH_MM = 210
MARGIN_MM = 15
GAP_MM = 10
CONTENT_WIDTH_MM = PAGE_WIDTH_MM - 2 * MARGIN_MM
FIGURE_WIDTH_MM = (CONTENT_WIDTH_MM - GAP_MM) / 2
COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000')
READABLE_FIGSIZE = (180 / MM_PER_INCH, 200 / MM_PER_INCH)
MAX_STRATA_PER_PAGE = 6


def apply_style():
    """Set 18 pt text/ticks, bold 20 pt titles and accessible colors.

    The default readable figure is 180 x 200 mm, fitting A4 portrait.
    The compact subplots helper also supports 85 mm panels. Place exports at their native width to retain font sizes;
    scaling an image in a document scales its text too. The extra figure height
    reserves room for labels around a square panel. Dense tables/heatmaps should
    use full-width figures or pagination rather than shrinking their text.
    Does not select a backend, close figures, or reset unrelated rcParams.
    """
    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 18,
        'axes.labelsize': 18, 'axes.titlesize': 20, 'axes.titleweight': 'bold',
        'figure.titlesize': 20, 'figure.titleweight': 'bold',
        'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 18,
        'legend.title_fontsize': 18,
        'axes.prop_cycle': mpl.cycler(color=COLORS),
        'figure.figsize': READABLE_FIGSIZE,
        'figure.dpi': 110, 'savefig.dpi': 300,
        'figure.constrained_layout.use': True,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'savefig.bbox': None,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    })


def subplots(nrows=1, ncols=1, *, full_width=False, square=True, **kwargs):
    """Create up to two columns with square axes and constrained label layout.

    One column defaults to 85 mm; two columns or full_width use 180 mm.
    square controls physical panel shape, not equal x/y data-unit scaling.
    figsize and layout can be overridden for exceptional dense plots. Returned
    (figure, axes) and squeeze behavior match matplotlib.pyplot.subplots.
    """
    if not isinstance(nrows, int) or nrows < 1 or ncols not in (1, 2):
        raise ValueError('Use positive integer rows and one or two columns')
    width = CONTENT_WIDTH_MM if full_width or ncols == 2 else FIGURE_WIDTH_MM
    panel = (width - GAP_MM * (ncols - 1)) / ncols
    kwargs.setdefault('figsize', (width / MM_PER_INCH, nrows * (panel + 20) / MM_PER_INCH))
    kwargs.setdefault('layout', 'constrained')
    fig, axes = plt.subplots(nrows, ncols, **kwargs)
    if square:
        for ax in fig.axes:
            ax.set_box_aspect(1)
    return fig, axes


def readable_panel():
    """Fixed 180 x 200 mm page with one square panel and global typography.

    Use separate pages for additional panels or more than six two-line strata.
    Do not shrink fonts or stretch the page to fit content. Keep native export
    dimensions: scaling the entire image also scales its text.
    """
    apply_style()
    return subplots(full_width=True, figsize=READABLE_FIGSIZE)


def correlation_cmap():
    """Blue-white-orange diverging map; grey denotes undefined correlations."""
    return LinearSegmentedColormap.from_list(
        'correlation', [COLORS[0], 'white', COLORS[1]]).with_extremes(bad='#dddddd')


__all__ = ['apply_style', 'subplots', 'readable_panel', 'correlation_cmap',
           'COLORS', 'READABLE_FIGSIZE', 'MAX_STRATA_PER_PAGE']