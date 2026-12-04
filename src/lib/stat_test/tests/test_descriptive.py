"""Fast tests for tied, missing, categorical and nonlinear distributions."""
import unittest
import numpy as np

from src.lib.stat_test.descriptive import distribution_score, rate_table


class DistributionTests(unittest.TestCase):
    def test_separated(self):
        self.assertEqual(distribution_score([0, 0, 1, 1], [0, 0, 1, 1], min_class=2)['score'], 1)

    def test_identical_tied(self):
        self.assertEqual(distribution_score([0, 1, 0, 1], [0, 0, 1, 1], min_class=2)['score'], 0)

    def test_missing(self):
        result = distribution_score([0, np.nan, 1, np.inf], [0, 0, 1, 1], min_class=2)
        self.assertEqual(result['status'], 'insufficient_class_count')
        self.assertEqual(result['n_1'], 1)

    def test_nonlinear(self):
        x, y = [-2, -1, 1, 2], [1, 0, 0, 1]
        self.assertAlmostEqual(np.corrcoef(x, y)[0, 1], 0)
        self.assertEqual(distribution_score(x, y, min_class=2)['score'], 0.5)

    def test_categories(self):
        y = [0, 0, 1, 1]
        a = distribution_score([1, 2, 2, 3], y, True, 2)
        b = distribution_score([90, 10, 10, 30], y, True, 2)
        self.assertEqual(a['score'], b['score'])

    def test_rates(self):
        x = np.arange(100, dtype=float)
        y = (x % 3 == 0).astype(int)
        rates = rate_table(x, y)
        self.assertEqual(rates.n.sum(), 100)
        self.assertEqual(rates.nok.sum(), y.sum())
        self.assertTrue(rates.nok_percent.between(0, 100).all())


if __name__ == '__main__':
    unittest.main()