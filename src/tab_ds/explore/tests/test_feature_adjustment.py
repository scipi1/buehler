"""Fast checks for feature adjustment and marginal target correlations."""

import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.tab_ds.explore.feature_adjustment import marginal_pearson
from src.lib.stat_test.plots import plot_marginal, plot_target_histogram


class TargetDependenceTests(unittest.TestCase):
    def test_target_histogram(self):
        frame = pd.DataFrame({'x': [0., 1., 2., 3., np.nan], 'y': [0, 0, 0, 1, 1]})
        fig, ax = plot_target_histogram(frame, 'x', bins=3, unit='bar')
        self.assertEqual(ax.get_xlim(), (0., 3.))
        self.assertEqual(ax.get_xlabel(), 'x [bar]')
        self.assertEqual([t.get_text() for t in ax.get_legend().get_texts()],
                         ['y=0 (n=3)', 'y=1 (n=1)'])
        self.assertEqual(len(ax.patches), 6)
        for container in ax.containers:
            self.assertAlmostEqual(sum(bar.get_height() for bar in container), 100.)
        left = sorted(ax.containers[0], key=lambda bar: bar.get_x())
        right = sorted(ax.containers[1], key=lambda bar: bar.get_x())
        for a, b in zip(left, right):
            first, second = sorted((a, b), key=lambda bar: bar.get_x())
            self.assertLessEqual(first.get_x() + first.get_width(), second.get_x() + 1e-12)
        fig.canvas.draw()
        plt.close(fig)
        fig, ax = plot_target_histogram(pd.DataFrame({'x': [2., 2.], 'y': [1, 1]}), 'x')
        self.assertIn('absent', ax.get_legend().get_texts()[0].get_text())
        plt.close(fig)
        with self.assertRaises(ValueError):
            plot_target_histogram(frame, 'missing')
        with self.assertRaises(ValueError):
            plot_target_histogram(frame, 'x', bins=[1, 2])

    def test_local_constants_global_drops_and_correlations(self):
        a = pd.DataFrame({'x': [0., 0., 1., 1.], 'local': 5., 'drop': range(4),
                          'day': 'day1', 'y': [0, 0, 1, 1]}, index=[1, 1, 2, 3])
        b = a.copy()
        b['local'] = [0., 0., 1., 1.]
        b['x'] = [1., 1., 0., 0.]
        original = a.copy(deep=True)
        adjusted, audit, scores, status = marginal_pearson({'A': a, 'B': b}, {'drop'})
        self.assertNotIn('local', adjusted['A'])
        self.assertIn('local', adjusted['B'])
        self.assertNotIn('drop', scores.index)
        self.assertIn('y', adjusted['A'])
        self.assertIn('day', adjusted['A'])
        self.assertNotIn('day', scores.index)
        self.assertAlmostEqual(scores.loc['x'].iloc[0], 1.)
        self.assertAlmostEqual(scores.loc['x'].iloc[1], -1.)
        self.assertEqual(status.loc['local'].iloc[0], 'constant feature')
        self.assertEqual(audit.p_after.tolist(), [1, 2])
        pd.testing.assert_frame_equal(a, original)
        self.assertEqual(adjusted['A'].index.tolist(), a.index.tolist())

    def test_undefined_cells_and_empty_inputs(self):
        a = pd.DataFrame({'x': [0., 1., 2.], 'empty': [np.nan] * 3, 'y': 0})
        b = pd.DataFrame({'z': [1., 2.], 'y': [0, 1]})
        _, _, scores, status = marginal_pearson({'A': a, 'B': b})
        self.assertTrue(scores.isna().all().all())
        self.assertEqual(status.loc['x'].iloc[0], 'constant target')
        self.assertEqual(status.loc['x'].iloc[1], 'feature absent')
        self.assertEqual(status.loc['z'].iloc[1], 'fewer than 3 complete rows')
        self.assertTrue(marginal_pearson({})[2].empty)
        self.assertEqual(plot_marginal(scores, 'Empty'), [])

    def test_plot(self):
        scores = pd.DataFrame({'B1': [0.2, -0.4], 'B2': [np.nan, 0.5]}, index=['x', 'z'])
        figures = plot_marginal(scores, 'Test', per_page=1)
        self.assertEqual(len(figures), 2)
        for fig in figures:
            fig.canvas.draw()
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()