"""Fast checks of explicit HTML/CSV reuse and signal utilities."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd

from src.tab_ds.explore.utils import (
    saved_table, profile_html, selected_strata, signal_times, signal_overview,
)
from src.lib.stat_test import distribution_screen, unified_report


class SavedOutputTests(unittest.TestCase):
    def test_csv_load_skips_calculation_and_force_refreshes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'distribution_tests.csv'
            expected = pd.DataFrame({'table': ['NA'], 'feature': ['001'], 'p_value': [.25]})
            compute = Mock(return_value=expected)
            saved_table(path, compute)
            loaded = saved_table(path, compute)
            self.assertEqual(compute.call_count, 1)
            pd.testing.assert_frame_equal(loaded, expected)
            compute.return_value = expected.assign(p_value=.5)
            saved_table(path, compute, force=True)
            self.assertEqual(compute.call_count, 2)
            self.assertEqual(pd.read_csv(path).p_value.iloc[0], .5)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ['distribution_tests.csv'])

    def test_profile_reuse_and_force(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'shot_profile.html'
            report = Mock()
            def write_html(filepath, **kwargs):
                Path(filepath).write_text('<html>profile</html>', encoding='utf-8')
            report.show_html.side_effect = write_html
            with patch('sweetviz.analyze', return_value=report) as analyze:
                frame = pd.DataFrame({'x': [1, 2]})
                self.assertIn('profile', profile_html(frame, path))
                self.assertIn('profile', profile_html(frame, path))
                self.assertEqual(analyze.call_count, 1)
                profile_html(frame, path, force=True)
                self.assertEqual(analyze.call_count, 2)

    def test_distribution_csv_rebuilds_same_display(self):
        with tempfile.TemporaryDirectory() as folder:
            frame = pd.DataFrame({'x': range(8), 'constant': 1, 'y': [0]*4 + [1]*4})
            report = distribution_screen({'shot': {'B1': frame}}, ['ks', 'ad'], n_resamples=9)
            compute = Mock(return_value=report)
            path = Path(folder) / 'distribution_tests.csv'
            saved_table(path, compute)
            loaded = saved_table(path, compute)
            self.assertEqual(compute.call_count, 1)
            pd.testing.assert_frame_equal(unified_report(report), unified_report(loaded))

    def test_signal_preparation_and_stratum_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'signals.tsv'
            pd.DataFrame({'curve_id': [1, 1, 2, 3, 4],
                          'time_us': [100, 120, 100, 200, 200]}).to_csv(path, sep='\t', index=False)
            times = signal_times(np.array([[1, 2], [3, 4]]), path)
            self.assertEqual(len(times), 2)
            self.assertEqual(len(list(Path(temporary).iterdir())), 1)
            values = np.array([[[0., 1.], [1000., 2.]], [[0., 3.], [1000., 4.]]])
            indices, curves, stamps = signal_overview(values, times, 0, 2)
            np.testing.assert_array_equal(indices, [0, 1])
            np.testing.assert_array_equal(curves[0][0], [0, 1])
            self.assertEqual(len(stamps), 2)
        with self.assertRaises(ValueError):
            selected_strata(pd.DataFrame(), {}, ['missing'])


if __name__ == '__main__':
    unittest.main()
