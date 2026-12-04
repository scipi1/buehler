"""General permutation calibration, independent of the notebook and datasets."""

import numpy as np
from scipy.stats import permutation_test as _permutation_test


def permutation_test(data, statistic, *, permutation_type='independent',
                     alternative='greater', n_resamples=999, rng=None, batch=64):
    """Calibrate a scalar statistic using SciPy permutations of finite 1-D samples.

    Independent permutations pool observations and preserve group sizes under
    the null of exchangeable group assignments. 'samples' swaps paired sample
    labels; 'pairings' shuffles associations within samples. The caller must
    justify the selected scheme: unrestricted permutations do not preserve
    temporal runs, clusters, or other dependence. No missing values are removed
    implicitly. A statistic callable receives the samples as positional arguments.

    'greater' counts large statistics, 'less' small ones, and 'two-sided' uses
    twice the smaller one-sided p-value (capped at one). Monte Carlo p-values
    include the observed arrangement via the plus-one correction. SciPy instead
    enumerates all distinct arrangements when the requested count is sufficient;
    exact p-values use the exact proportion without a plus-one correction.
    Thus 1/(B+1) is a Monte Carlo resolution, not an exact-test lower bound.

    rng accepts a seed or NumPy Generator. batch bounds resampling workspace;
    SciPy retains the scalar null distribution in the returned result. The result
    exposes statistic, pvalue and null_distribution. Settings remain caller-owned.
    """
    if not isinstance(n_resamples, (int, np.integer)) or isinstance(n_resamples, bool) or n_resamples < 1:
        raise ValueError('n_resamples must be a positive integer')
    if not isinstance(batch, (int, np.integer)) or batch < 1:
        raise ValueError('batch must be a positive integer')
    arrays = tuple(np.asarray(a, dtype=float) for a in data)
    if not arrays or any(a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Samples must be finite one-dimensional arrays with at least two observations')
    return _permutation_test(arrays, statistic, permutation_type=permutation_type,
                             alternative=alternative, n_resamples=n_resamples,
                             vectorized=False, batch=batch, rng=np.random.default_rng(rng))