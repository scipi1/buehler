"""Descriptive class distribution distances and observed rates."""

import numpy as np
import pandas as pd

from .distribution import ks_statistic, total_variation


def distribution_score(x, y, categorical=False, min_class=5):
    """KS for ordered values; total variation for nominal categories.

    Both scores range from zero to one but are not interchangeable rankings.
    Finite feature-target pairs only; target must be binary 0/1. The returned
    distance is descriptive, with no exchangeability or significance claim.
    KS requires meaningful ordering; TV is invariant to nominal recoding but
    can be inflated by sparse categories. See the statistic function docstrings.
    """
    x, y = np.asarray(x, float), np.asarray(y)
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.isin(y[mask], [0, 1]).all():
        raise ValueError('Target must be binary 0/1')
    x, y = x[mask], y[mask]
    a, b = np.sort(x[y == 0]), np.sort(x[y == 1])
    result = dict(statistic='total_variation' if categorical else 'ks',
                  score=np.nan, n_0=len(a), n_1=len(b), status='ok')
    if min(len(a), len(b)) < min_class:
        return dict(result, status='insufficient_class_count')
    values = np.unique(x)
    if len(values) < 2:
        return dict(result, status='constant')
    score = total_variation(a, b) if categorical else ks_statistic(a, b)
    return dict(result, score=float(score))


def rate_table(x, y, bins=8, categorical=False):
    """Observed binary outcome rates by levels or pooled quantile bins.

    Finite complete pairs only, without imputation. Rates are descriptive;
    neither confidence intervals nor independence/causality are claimed.
    Sparse bins (<30 rows or <5 positive outcomes) are flagged. Binning affects
    appearance and can hide within-bin structure; bins are not discovered strata.
    """
    x, y = np.asarray(x, float), np.asarray(y)
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.isin(y[mask], [0, 1]).all():
        raise ValueError('Target must be binary 0/1')
    data = pd.DataFrame({'value': x[mask], 'Y': y[mask]})
    if categorical or data.value.nunique() <= bins:
        data['bin'] = data.value
    else:
        data['bin'] = pd.qcut(data.value, bins, duplicates='drop')
    grouped = data.groupby('bin', observed=True, sort=True)
    result = grouped.agg(n=('Y', 'size'), nok=('Y', 'sum'),
                         minimum=('value', 'min'), maximum=('value', 'max')).reset_index()
    result['nok_percent'] = result.nok / result.n * 100
    result['sparse'] = (result.n < 30) | (result.nok < 5)
    return result


