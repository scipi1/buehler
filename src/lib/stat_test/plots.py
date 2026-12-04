"""Reusable statistical plots; no global backend or style changes."""

from textwrap import fill
import numpy as np
import seaborn as sns
from matplotlib.patches import Patch

from src.lib.plots import COLORS, correlation_cmap, subplots


def plot_target_histogram(frame, feature, title=None, bins=30, unit='', target='y'):
    """Plot side-by-side Seaborn histograms on shared bins in original units.

    Each class sums to 100 percent across bins; heights are not failure rates.
    Only finite feature-target pairs are used. No clipping or rescaling of x.
    """
    if feature == target or feature not in frame.select_dtypes('number'):
        raise ValueError(f'Numeric measurement not available: {feature}')
    if target not in frame:
        raise ValueError(f'Target not available: {target}')
    pair = frame[[feature, target]].replace([np.inf, -np.inf], np.nan).dropna()
    if pair.empty:
        raise ValueError('No finite feature-target pairs to plot')
    if not pair[target].isin([0, 1]).all():
        raise ValueError('Target must contain only 0/1 labels')
    values = pair[feature].to_numpy(dtype=float)
    edges = np.histogram_bin_edges(values, bins=bins)
    if edges[0] > values.min() or edges[-1] < values.max():
        raise ValueError('Bin edges must cover every finite feature value')
    fig, ax = subplots(figsize=(85 / 25.4, 135 / 25.4))
    sns.histplot(data=pair, x=feature, hue=target, hue_order=[0, 1], bins=edges,
                 stat='percent', common_norm=False, common_bins=True,
                 multiple='dodge', shrink=0.9, palette={0: COLORS[0], 1: COLORS[1]},
                 legend=False, ax=ax)
    handles = []
    for label, color in enumerate(COLORS[:2]):
        count = int((pair[target] == label).sum())
        text = f'{target}={label} (n={count})' if count else f'{target}={label}: absent (n=0)'
        handles.append(Patch(facecolor=color, label=text))
    low, high = values.min(), values.max()
    ax.set_xlim((low, high) if low < high else (edges[0], edges[-1]))
    ax.set_xlabel(fill(f'{feature} [{unit}]' if unit else feature, 28))
    ax.set_ylabel('Within-class observations\nper bin [%]')
    ax.set_title(fill(title or f'{feature}: distributions by target', 20))
    ax.set_box_aspect(1)
    ax.legend(handles=handles, loc='best', framealpha=0.9)
    excluded = len(frame) - len(pair)
    if excluded:
        ax.text(0.02, 0.98, f'Nonfinite pairs\nexcluded: {excluded}', transform=ax.transAxes,
                va='top')
    return fig, ax


def attach_test_panel(fig, values, labels, *, title='Distribution tests'):
    """Add a bottom info panel without changing an existing histogram.

    values is an ordered (code, text) sequence and labels maps codes to names.
    The original histogram axes are left unchanged. The returned axes also
    gives constrained layout a dedicated artist for the side panel; callers
    must not add annotation text to the histogram axes.
    """
    if fig.get_layout_engine() is None:
        raise ValueError('Use a constrained-layout figure for the side panel')
    panel = fig.add_axes([0.03, 0.01, 0.94, 0.10], label='distribution_test_panel')
    panel.set_axis_off()
    panel.set_zorder(-10)
    lines = [f'{code} ({labels[code]}): {text}' for code, text in values]
    text = '\n'.join(lines)
    fig.text(0.03, 0.095, title, fontsize=9, fontweight='bold')
    fig.text(0.03, 0.055, text, fontsize=8, va='center')
    return panel


def plot_marginal(scores, title, per_page=16):
    """Paginated A4-sized heatmaps; all finite-score features remain in the report."""
    if per_page < 1:
        raise ValueError('per_page must be positive')
    matrix = scores.dropna(how='all')
    cmap = correlation_cmap()
    figures = []
    for start in range(0, len(matrix), per_page):
        page = matrix.iloc[start:start + per_page]
        fig, ax = subplots(full_width=True, square=False, figsize=(180 / 25.4, 260 / 25.4))
        image = ax.imshow(np.ma.masked_invalid(page.to_numpy(float)), cmap=cmap,
                          vmin=-1, vmax=1, aspect='auto', interpolation='none')
        ax.set_xticks(range(len(page.columns)), page.columns, rotation=90)
        ax.set_yticks(range(len(page)), page.index)
        ax.set_xlabel('Stratum [block]')
        ax.set_ylabel('Feature')
        ax.set_title(f'{title} - page {start // per_page + 1}')
        fig.colorbar(image, ax=ax, fraction=0.04).set_label('Pearson r [-]')
        figures.append(fig)
    return figures

def plot_pairs(matrix, title, kind='pearson'):
    """Heatmap of pairs x strata; grey cells are undefined (constant or absent)."""
    if kind != 'pearson':
        raise ValueError('Only Pearson pair plots are supported')
    cmap = correlation_cmap()
    height = min(11.0, 2.5 + 0.3 * len(matrix))
    fig, ax = subplots(full_width=True, square=False, figsize=(180 / 25.4, height))
    image = ax.imshow(np.ma.masked_invalid(matrix.to_numpy(float)), cmap=cmap,
                      vmin=-1, vmax=1, aspect='auto', interpolation='none')
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=45, ha='right')
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_xlabel('Stratum [block]')
    ax.set_title(title)
    bar = fig.colorbar(image, ax=ax, fraction=0.04)
    bar.set_label('Pearson r [-]')
    return fig
