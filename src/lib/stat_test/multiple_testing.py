"""False-discovery-rate adjustment for an explicitly supplied testing family."""

import numpy as np


def adjust_pvalues(values, method='by'):
    """Return BH/BY adjusted p-values (q-values), preserving NaN positions.

    BH controls false discovery rate under independence or suitable positive
    dependence; BY applies a harmonic penalty for arbitrary dependence. Both
    require valid input p-values: neither repairs nonexchangeable permutations.
    Supply the entire intended family together, before selecting/plotting rows.
    Overlapping strata and multiple statistics belong to that family here.
    Adjusted values are not posterior probabilities that hypotheses are true.
    """
    if method not in ('bh', 'by'):
        raise ValueError('method must be bh or by')
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or np.isinf(values).any() or ((values < 0) | (values > 1)).any():
        raise ValueError('p-values must be a 1-D array in [0, 1], or NaN')
    result = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    order = valid[np.argsort(values[valid], kind='stable')]
    n = len(order)
    if n:
        factor = np.sum(1 / np.arange(1, n + 1)) if method == 'by' else 1.
        scaled = values[order] * n * factor / np.arange(1, n + 1)
        result[order] = np.minimum(1., np.minimum.accumulate(scaled[::-1])[::-1])
    return result