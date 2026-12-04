"""Two-sample distribution statistics and common permutation calibration."""

import warnings

import numpy as np
from scipy.stats import anderson_ksamp, rankdata

from .resampling import permutation_test


def _samples(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if any(x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() for x in (a, b)):
        raise ValueError('Two finite 1-D samples with at least two observations required')
    return a, b


def ks_statistic(a, b):
    """Two-sided KS distance: sup_x |F_a(x)-F_b(x)|, between zero and one.

    Measures the largest empirical CDF discrepancy for ordered measurements.
    Detects location, spread and shape differences, but does not emphasize tails.
    Ties are supported; arbitrary nominal codes are not meaningful. Returns only
    the statistic, not the continuous-null KS p-value. Use distribution_test for
    permutation calibration under exchangeability and equality of distributions.
    """
    a, b = _samples(a, b)
    values = np.unique(np.r_[a, b])
    return float(np.max(np.abs(np.searchsorted(np.sort(a), values, side='right') / len(a)
                               - np.searchsorted(np.sort(b), values, side='right') / len(b))))


def cvm_statistic(a, b):
    """Two-sample Cramer-von Mises statistic using pooled midranks for ties.

    Integrates squared empirical distribution discrepancies rather than taking
    their maximum. Sensitive to location, scale and shape, not just mean shifts.
    The statistic depends on sample sizes and is not a normalized effect size.
    Values must have meaningful ordering. No asymptotic p-value is returned;
    permutation inference tests equal distributions under exchangeable labels.
    """
    a, b = _samples(a, b)
    n, m = len(a), len(b)
    ranks = rankdata(np.r_[np.sort(a), np.sort(b)], method='average')
    u = n * np.square(ranks[:n] - np.arange(1, n + 1)).sum()
    u += m * np.square(ranks[n:] - np.arange(1, m + 1)).sum()
    return float(u / (n * m * (n + m)) - (4 * n * m - 1) / (6 * (n + m)))


def ad_statistic(a, b):
    """Normalized two-sample Anderson-Darling statistic, midrank variant.

    Weights empirical distribution discrepancies more heavily in the tails
    than CvM. Midranks support continuous and discrete ordered data with ties;
    arbitrary category codes are inappropriate. SciPy's normalized statistic
    may be negative and is not an effect size. Pooled constants are undefined.
    The tabulated p-value is deliberately ignored: distribution_test calibrates
    this statistic by permutation under equality of distributions and label
    exchangeability. Sparse tails and temporal dependence require caution.
    Requires SciPy >= 1.17 for the public variant parameter.
    """
    a, b = _samples(a, b)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='p-value (capped|floored).*', category=UserWarning)
        return float(anderson_ksamp([a, b], variant='midrank').statistic)


def total_variation(a, b):
    """Empirical total variation: half the L1 distance of category frequencies.

    In [0, 1], invariant to one-to-one recoding of nominal numeric categories.
    Zero means identical empirical frequencies; one means disjoint support.
    Many rare categories inflate the empirical distance. This is descriptive,
    not a bias-corrected effect estimate or a p-value; continuous measurements
    with mostly unique values should not be treated as categories.
    """
    a, b = _samples(a, b)
    levels = np.unique(np.r_[a, b])
    return float(sum(abs(np.mean(a == v) - np.mean(b == v)) for v in levels) / 2)


STATISTICS = {'ks': ks_statistic, 'cvm': cvm_statistic, 'ad': ad_statistic,
              'tv': total_variation}


def distribution_test(a, b, test='cvm', *, n_resamples=999, rng=None, batch=64):
    """Test equality of two distributions via an upper-tail permutation test.

    test is 'ks', 'cvm', 'ad', or 'tv' (nominal categories). Group sizes are fixed;
    larger statistics mean stronger disagreement. Discrete ties are preserved.
    Inputs must be finite; missingness filtering belongs to the caller and can
    change the population being compared. No temporal/cluster correction is
    implied. Returns SciPy's statistic, pvalue and scalar null_distribution.
    See permutation_test for exact versus randomized p-value conventions.
    """
    if test not in STATISTICS:
        raise ValueError(f'Unknown test {test!r}; choose from {tuple(STATISTICS)}')
    a, b = _samples(a, b)
    if np.unique(np.r_[a, b]).size < 2:
        raise ValueError('Pooled constant samples are not informative')
    return permutation_test((a, b), STATISTICS[test], n_resamples=n_resamples,
                            rng=rng, batch=batch, alternative='greater')