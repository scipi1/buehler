"""Fast headless checks of final-size typography and panel geometry."""

import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.lib.plots import apply_style, subplots, COLORS, correlation_cmap, readable_panel


class StyleTests(unittest.TestCase):
    def setUp(self):
        self.context = matplotlib.rc_context()
        self.context.__enter__()
        apply_style()

    def tearDown(self):
        plt.close('all')
        self.context.__exit__(None, None, None)

    def test_print_size_and_fonts(self):
        fig, ax = subplots()
        ax.plot([0, 1], [0, 1])
        ax.set(xlabel='Time [s]', ylabel='Pressure [bar]', title='Test')
        fig.canvas.draw()
        self.assertAlmostEqual(fig.get_figwidth() * 25.4, 85)
        box = ax.get_window_extent()
        self.assertAlmostEqual(box.width, box.height)
        self.assertEqual(ax.xaxis.label.get_fontsize(), 18)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            self.assertEqual(label.get_fontsize(), 18)
        self.assertEqual(ax.title.get_fontsize(), 20)
        self.assertEqual(ax.title.get_fontweight(), 'bold')
        self.assertEqual(ax.lines[0].get_color(), COLORS[0])

    def test_readable_panel(self):
        fig, ax = readable_panel()
        ax.set(xlabel='Delay [ms]', ylabel='Failure risk [%]', title='Risk')
        fig.canvas.draw()
        np.testing.assert_allclose(fig.get_size_inches() * 25.4, [180, 200])
        self.assertEqual(ax.get_box_aspect(), 1)
        self.assertEqual(ax.xaxis.label.get_fontsize(), 18)
        self.assertEqual(ax.title.get_fontsize(), 20)

    def test_two_columns_and_exceptions(self):
        fig, axes = subplots(2, 2)
        fig.canvas.draw()
        self.assertAlmostEqual(fig.get_figwidth() * 25.4, 180)
        self.assertTrue(all(a.get_box_aspect() == 1 for a in axes.flat))
        with self.assertRaises(ValueError):
            subplots(ncols=3)
        _, ax = subplots(full_width=True, square=False)
        self.assertIsNone(ax.get_box_aspect())
        self.assertTrue(np.allclose(correlation_cmap()(0.5)[:3], 1, atol=.01))


if __name__ == '__main__':
    unittest.main()