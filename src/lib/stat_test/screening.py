"""Dataset-independent screening and side-by-side display tables."""

import numpy as np
import pandas as pd

from .distribution import STATISTICS, distribution_test
from .multiple_testing import adjust_pvalues


def distribution_screen(tables, tests=('ks', 'cvm', 'ad'), *, target='y',
                        n_resamples=999, seed=42, correction='by', min_class_warning=10):
    """Return tidy results for every selected test/table/stratum/feature.

    tables maps table names to mappings of stratum names to DataFrames containing
    only the selected numeric measurements and target. No identifier inference
    or feature removal is performed. Each feature uses finite complete pairs;
    the binary target must be coded 0/1. Tests require two observations per class
    and a nonconstant pooled feature. Small classes are flagged, not discarded.

    All selected methods test equality of class-conditional distributions using
    independent-group permutations within each stratum. This assumes label
    exchangeability, not justified merely by selecting a stratum. Temporal runs
    are not preserved. Discrete ties are retained; 'tv' alone is suitable for
    nominal categories. Missingness can bias complete-case results.

    One BH/BY adjustment covers every finite p-value across methods, features,
    tables and overlapping strata. Invalid/low-information status and effective
    n/n0/n1 are retained. Settings are stored in DataFrame.attrs. A seeded stream
    is reproducible for the same inputs and iteration order; changing selected
    methods may change Monte Carlo draws. No automatic feature selection occurs.
    """
    tests = tuple(tests)
    if not tests or len(set(tests)) != len(tests) or set(tests) - STATISTICS.keys():
        raise ValueError(f'tests must be a nonempty unique selection from {tuple(STATISTICS)}')
    if not isinstance(n_resamples, (int, np.integer)) or isinstance(n_resamples, bool) or n_resamples < 1:
        raise ValueError('n_resamples must be a positive integer')
    adjust_pvalues([], correction)
    if min_class_warning < 2:
        raise ValueError('min_class_warning must be >= 2')
    rng = np.random.default_rng(seed)
    records = []
    for table, strata in tables.items():
        for stratum, frame in strata.items():
            features = frame.drop(columns=[target], errors='ignore')
            if len(features.select_dtypes('number').columns) != len(features.columns):
                raise ValueError('Pass numeric measurements only, excluding context columns')
            if target in frame:
                labels = frame[target].replace([np.inf, -np.inf], np.nan).dropna()
                if not labels.isin([0, 1]).all():
                    raise ValueError(f'{table}/{stratum}: target must be binary 0/1')
            for feature in features:
                base = dict(table=table, stratum=stratum, feature=feature,
                            n=0, n0=0, n1=0, status='ok')
                if target not in frame:
                    base['status'] = 'target absent'
                else:
                    pair = frame[[feature, target]].replace([np.inf, -np.inf], np.nan).dropna()
                    a = pair.loc[pair[target] == 0, feature].to_numpy(float)
                    b = pair.loc[pair[target] == 1, feature].to_numpy(float)
                    base.update(n=len(pair), n0=len(a), n1=len(b))
                    if min(len(a), len(b)) < 2:
                        base['status'] = 'insufficient class counts (<2)'
                    elif pair[feature].nunique() <= 1:
                        base['status'] = 'constant feature'
                    elif min(len(a), len(b)) < min_class_warning:
                        base['status'] = f'low information (<{min_class_warning} in a class)'
                for test in tests:
                    row = dict(base, test=test, statistic=np.nan, p_value=np.nan)
                    if base['status'] == 'ok' or base['status'].startswith('low information'):
                        result = distribution_test(a, b, test, n_resamples=n_resamples, rng=rng)
                        row.update(statistic=float(result.statistic), p_value=float(result.pvalue))
                    records.append(row)
    report = pd.DataFrame(records, columns=[
        'table', 'stratum', 'feature', 'n', 'n0', 'n1', 'status', 'test', 'statistic', 'p_value'])
    report['q_value'] = adjust_pvalues(report.p_value.to_numpy(), correction)
    report.attrs.update(tests=tests, n_resamples=n_resamples, seed=seed, correction=correction,
                        permutation_type='independent', alternative='greater')
    return report


def unified_report(report):
    """Return side-by-side statistic/p/q/status columns, ranked for display only.

    Rows identify table/stratum/feature. Within each table/stratum/test, average
    tied percentile ranks of -log10(p) give stronger evidence higher ranks.
    Mean ranks across available methods form display_score, NOT a combined
    p-value, effect size, or selection criterion. Correlated methods can reward
    the same signal repeatedly; finite permutation resolution creates ties.
    Scores are comparable only within their table/stratum display group.

    Rows with all selected tests defined precede incomplete rows, then descend
    by score. Coverage and per-test status expose missing/low-information tests.
    Adjusted p-values must already cover the full family; no correction is
    recomputed after sorting. Raw statistics from different tests are not mixed.
    """
    if report.empty:
        return pd.DataFrame()
    keys = ['table', 'stratum', 'feature']
    tests = list(report.attrs.get('tests', report.test.unique()))
    data = report.copy()
    data['evidence'] = -np.log10(data.p_value.clip(lower=np.finfo(float).tiny))
    data['rank'] = data.groupby(['table', 'stratum', 'test'], sort=False).evidence.rank(
        method='average', pct=True)
    groups = data.groupby(keys, sort=False)
    summary = groups.agg(n=('n', 'first'), n0=('n0', 'first'), n1=('n1', 'first'),
                         coverage=('p_value', 'count'), display_score=('rank', 'mean'))
    summary['complete'] = summary.coverage == len(tests)
    order = summary.reset_index().sort_values(
        ['table', 'stratum', 'complete', 'display_score', 'feature'],
        ascending=[True, True, False, False, True], kind='stable').set_index(keys).index
    summary = summary.drop(columns='complete')
    summary.columns = pd.MultiIndex.from_product([['summary'], summary.columns])
    values = data.pivot(index=keys, columns='test', values=['statistic', 'p_value', 'q_value', 'status'])
    values = values.swaplevel(axis=1).reindex(columns=pd.MultiIndex.from_product(
        [tests, ['statistic', 'p_value', 'q_value', 'status']]))
    return summary.join(values).reindex(order)