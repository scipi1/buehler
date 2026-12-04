"""Small numerical regression and reporting tests, without full-data resampling."""

import unittest

import numpy as np
import pandas as pd
from scipy import stats

from src.lib.stat_test import (
    ad_statistic, adjust_pvalues, cvm_statistic, distribution_screen,
    distribution_test, ks_statistic, pearson, permutation_test, unified_report,
)


class StatisticsTests(unittest.TestCase):
    def test_statistics_match_scipy_with_ties(self):
        a, b = [0, 0, 1, 3], [0, 2, 2, 5]
        self.assertAlmostEqual(ks_statistic(a, b), stats.ks_2samp(a, b).statistic)
        self.assertAlmostEqual(cvm_statistic(a, b), stats.cramervonmises_2samp(a, b).statistic)
        self.assertAlmostEqual(ad_statistic(a, b), stats.anderson_ksamp(
            [a, b], variant='midrank').statistic)
        for name in ('ks', 'cvm', 'ad', 'tv'):
            first = distribution_test(a, b, name, n_resamples=19, rng=42)
            second = distribution_test(a, b, name, n_resamples=19, rng=42)
            self.assertEqual(first.pvalue, second.pvalue)
            self.assertGreaterEqual(first.pvalue, 1 / 20)
            self.assertLessEqual(first.pvalue, 1)

    def test_general_exact_and_paired_permutations(self):
        def difference(a, b):
            return np.mean(a) - np.mean(b)
        result = permutation_test(([3, 4], [1, 2]), difference, n_resamples=99)
        self.assertEqual(len(result.null_distribution), 6)
        self.assertAlmostEqual(result.pvalue, 1 / 6)
        result = permutation_test(([2, 3], [0, 1]), difference,
                                  permutation_type='samples', n_resamples=99)
        self.assertEqual(len(result.null_distribution), 4)
        self.assertAlmostEqual(result.pvalue, 1 / 4)
        for count in (0, True, 1.5):
            with self.assertRaises(ValueError):
                permutation_test(([1, 2], [3, 4]), difference, n_resamples=count)

    def test_pearson_and_correction(self):
        self.assertAlmostEqual(pearson([1, 2, 3], [3, 2, 1])[0], -1)
        self.assertEqual(pearson([1, 1, 1], [1, 2, 3])[2], 'constant')
        self.assertEqual(pearson([1, np.inf, 3], [1, 2, 3])[1], 2)
        np.testing.assert_allclose(adjust_pvalues([.01, .04, .03], 'bh'), [.03, .04, .04])
        for values in ([1.2], [np.inf], [[.2]]):
            with self.assertRaises(ValueError):
                adjust_pvalues(values)

    def test_screen_family_and_selection(self):
        frame = pd.DataFrame({'x': range(8), 'constant': 1, 'y': [0] * 4 + [1] * 4})
        report = distribution_screen({'shot': {'B1': frame}, 'trend': {'B1': frame}},
                                     ['ks', 'ad'], n_resamples=9)
        self.assertEqual(len(report), 8)
        self.assertEqual(report.p_value.notna().sum(), 4)
        np.testing.assert_allclose(report.q_value, adjust_pvalues(report.p_value), equal_nan=True)
        wide = unified_report(report)
        self.assertEqual(wide.shape[0], 4)
        self.assertIn(('ks', 'p_value'), wide.columns)
        self.assertIn(('ad', 'q_value'), wide.columns)
        self.assertNotIn(('cvm', 'p_value'), wide.columns)
        self.assertTrue(report.status.str.contains('low information').any())
        self.assertTrue(unified_report(distribution_screen({})).empty)
        for tests in ([], ['ks', 'ks'], ['unknown']):
            with self.assertRaises(ValueError):
                distribution_screen({}, tests)
        with self.assertRaises(ValueError):
            distribution_screen({'a': {'B1': frame.assign(y=2)}})

    def test_ranking_ties_and_incomplete_coverage(self):
        rows = []
        for feature, ps in [('weak', [.9, .8]), ('strong', [.01, .02]),
                            ('tied', [.01, .02]), ('incomplete', [.001, np.nan])]:
            for test, p in zip(['ks', 'ad'], ps):
                rows.append(dict(table='shot', stratum='B1', feature=feature, test=test,
                                 n=20, n0=10, n1=10, statistic=1., p_value=p,
                                 q_value=p, status='ok'))
        wide = unified_report(pd.DataFrame(rows))
        self.assertEqual(list(wide.index.get_level_values('feature')),
                         ['strong', 'tied', 'weak', 'incomplete'])
        self.assertEqual(wide[('summary', 'display_score')].iloc[0],
                         wide[('summary', 'display_score')].iloc[1])

    def test_nonlinear_signal_without_pearson(self):
        a, b = np.tile([-1., 1.], 20), np.tile([-5., 5.], 20)
        self.assertAlmostEqual(pearson(np.r_[a, b], np.repeat([0, 1], 40))[0], 0)
        for test in ('cvm', 'ad'):
            self.assertLessEqual(distribution_test(a, b, test, n_resamples=49, rng=1).pvalue, .04)


if __name__ == '__main__':
    unittest.main()