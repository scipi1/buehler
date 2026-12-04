"""Fast synthetic checks for pair consistency; does not execute the notebook."""

import unittest

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

from src.lib.stat_test.plots import plot_pairs
from src.lib.stat_test.pair_consistency import (
    classify_cells, constant_table, deterministic_pairs, pair_scores, partially_perfect,
    rank_pairs,
)


class PairConsistencyTests(unittest.TestCase):
    def test_scores_rank_and_gaps(self):
        x = np.arange(50.)
        a = pd.DataFrame({'p': x, 'q': 2 * x, 'r': -x, 'k': 1.})
        b = pd.DataFrame({'p': x, 'q': 2 * x, 'r': x})  # r flips sign; k absent.
        scores = pair_scores({'A': a, 'B': b}, ['p', 'q', 'r', 'k'], 'pearson')
        self.assertEqual(list(scores.columns), ['A (n=50)', 'B (n=50)'])
        self.assertTrue(scores.loc['p | k'].isna().all())
        matrix, summary = rank_pairs(scores, threshold=0.9)
        self.assertEqual(summary.index[0], 'p | q')
        self.assertTrue(summary.loc['p | r', 'sign_flip'])
        self.assertEqual(summary.loc['p | r', 'worst'], 0.0)
        self.assertNotIn('p | k', matrix.index)
        self.assertEqual(list(matrix.index), list(summary.index))
        self.assertIsNotNone(plot_pairs(matrix, 'test', 'pearson'))



class DeterminismTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(20.)
        self.strata = {
            'A': pd.DataFrame({'a': x, 'c': 3 * x + 1, 'k': x % 5,
                               'm': (x % 2) * 2, 's': np.r_[np.zeros(10), np.ones(10)],
                               't': np.r_[np.zeros(10), np.ones(10)] * 7,
                               'q': x ** 2, 'y': np.r_[np.zeros(15), np.ones(5)]}),
            'B': pd.DataFrame({'a': x, 'c': 3 * x + 1, 'k': 2 * x,
                               'm': 4., 's': np.ones(20), 't': np.ones(20),
                               'q': -x, 'y': 0}),
        }

    def test_cell_classes(self):
        cls, r = classify_cells(self.strata, ['a', 'c', 'k', 'm', 's', 't'])
        self.assertEqual(cls.loc['a | c'].tolist(), ['perfect', 'perfect'])
        self.assertEqual(cls.loc['a | k'].tolist(), ['partial', 'perfect'])
        self.assertEqual(cls.loc['a | m', 'B'], 'constant')
        self.assertEqual(cls.loc['s | t', 'A'], 'two-valued')
        self.assertTrue(np.isnan(r.loc['a | m', 'B']))
        cls, _ = classify_cells({'A': self.strata['A'][['a']]}, ['a', 'c'])
        self.assertEqual(cls.loc['a | c', 'A'], 'absent')
        cls, _ = classify_cells(self.strata, ['a', 'q'], method='spearman')
        self.assertEqual(cls.loc['a | q', 'A'], 'perfect')  # Nonlinear monotone.
        with self.assertRaises(ValueError):
            classify_cells(self.strata, ['a', 'c'], method='kendall')

    def test_deterministic_and_partial(self):
        cls, _ = classify_cells(self.strata, ['a', 'c', 'k', 'm', 's', 't'])
        det = deterministic_pairs(self.strata, cls)
        self.assertEqual(det.index.name, 'pair (a | b)')
        self.assertEqual(det.loc['a | c', 'verdict'], 'same formula: keep one')
        self.assertEqual(det.loc['a | c', 'formula'], 'b=3*a+1')
        self.assertNotIn('s | t', det.index)  # Two-valued is not proof.
        strata = {'A': pd.DataFrame({'a': np.arange(5.), 'b': np.arange(5.) * 2}),
                  'B': pd.DataFrame({'a': np.arange(5.), 'b': np.arange(5.) * 5})}
        cls2, _ = classify_cells(strata, ['a', 'b'])
        specific = deterministic_pairs(strata, cls2).loc['a | b']
        self.assertEqual(specific['verdict'], 'stratum-specific coefficients')
        self.assertEqual(specific['formula'], 'A: b=2*a+0\nB: b=5*a+0')
        partial = partially_perfect(cls)
        self.assertEqual(partial.loc['a | k', 'breaks_in'], 'A')
        self.assertNotIn('a | c', partial.index)

    def test_constant_table(self):
        table = constant_table(self.strata, ['a', 'm', 's', 'z'], 'y')
        self.assertEqual(list(table.index), ['m', 's'])
        self.assertEqual(table.loc['m'].iloc[1], 'const=4')
        self.assertEqual(table.loc['m'].iloc[0], 'varying (2 unique)')
        self.assertEqual(table.loc['m', 'Constant strata [count]'], 1)
        self.assertEqual(table.columns[0], 'A (n=20, y=1: 5)')
        zero = constant_table({'A': pd.DataFrame({'x': [0, 0]})}, ['x'])
        self.assertEqual(zero.iloc[0, 0], 'const=0')


if __name__ == '__main__':
    unittest.main()
