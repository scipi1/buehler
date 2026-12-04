"""Descriptive correlations without IID significance claims."""

import numpy as np


def pearson(x, y, min_pairs=3):
    """Return (r, finite_pair_count, status) for signed linear association.

    Pearson r is covariance normalized by marginal standard deviations, in
    [-1, 1]. Against a binary target it is point-biserial correlation. Numeric
    differences must be meaningful; arbitrary category IDs are inappropriate.
    Zero r does not imply independence, and high r does not establish causation
    or a computed relationship. Outliers and complete-case selection can bias r.

    Aligned 1-D arrays are filtered pairwise for NaN/infinity. Fewer than
    min_pairs or a constant input yields NaN and a diagnostic status. No p-value
    is computed, so no IID/normality inference is claimed. min_pairs is explicit
    because callers may impose different descriptive sample-count policies.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError('x and y must be aligned one-dimensional arrays')
    if not isinstance(min_pairs, (int, np.integer)) or min_pairs < 2:
        raise ValueError('min_pairs must be an integer >= 2')
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < min_pairs:
        return np.nan, n, 'insufficient_pairs'
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, n, 'constant'
    r = float(np.corrcoef(x, y)[0, 1])
    return r, n, 'ok' if np.isfinite(r) else 'numerically undefined'