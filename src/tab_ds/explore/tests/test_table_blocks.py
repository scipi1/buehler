"""Fast synthetic checks; does not execute the exploration notebook."""

import unittest

import numpy as np
import pandas as pd

from src.tab_ds.explore.table_blocks import (
    block_report, diagnose, invalid_mask, propose_blocks, select_block,
)


class TableBlocksTests(unittest.TestCase):
    def test_block_report(self):
        frame = pd.DataFrame({'off': [0., 5., 6., 7.], 'gap': [1., np.nan, 2., 3.],
                              'ok': [1., 2., 3., 4.], 'cut': [1., 1., 1., 1.], 'y': 0})
        mask = invalid_mask(frame, {'off': [0.0]}, exclude=['cut'])
        proposals, blocks = propose_blocks(mask)
        target = pd.Series([1, 1, 0, 1])
        report = block_report('shot', mask, proposals, {'off': [0.0]}, blocks, target)
        self.assertEqual(report['y=1'].tolist(), [1, 2, 2, 3])
        self.assertEqual(report['Size (n x p)'].tolist(), ['2 x 3', '3 x 2', '3 x 2', '4 x 1'])
        self.assertEqual(report['Block'].tolist(), ['B1', 'B2', 'B3', 'B4'])  # Natural IDs.
        self.assertEqual(sorted(blocks), ['B1', 'B2', 'B3', 'B4'])
        self.assertEqual(proposals.attrs['n_dominated'], 0)
        self.assertEqual(report.iloc[0]['Valid on'], 'off (finite, != 0); gap (finite)')
        self.assertEqual(report.iloc[0]['Dropped for this block'], '-')
        self.assertEqual(report.iloc[-1]['Valid on'], '-')
        text = ' '.join(report['Valid on'] + report['Dropped for this block'])
        self.assertNotIn('cut', text)

    def test_four_cases(self):
        frame = pd.DataFrame({
            'missing': [np.nan] * 11 + list(range(89)),
            'off': np.r_[np.zeros(20), np.linspace(90, 110, 80)],
            'constant': 3., 'almost': np.linspace(99.8, 100.2, 100),
            'day': 1, 'y': 0,
        })
        summary, flags = diagnose(frame)
        self.assertEqual(set(flags.case), {'excessive_missing', 'possible_machine_off_zero',
                                           'constant', 'approximately_constant'})
        self.assertNotIn('day', summary.index)
        self.assertNotIn('y', summary.index)
        self.assertTrue(summary.loc['almost', 'near_constant'])
        self.assertAlmostEqual(summary.loc['almost', 'relative_range'], 0.004)

    def test_missing_boundary_and_infinity(self):
        frame = pd.DataFrame({'boundary': [np.nan] * 10 + list(range(90)),
                              'infinite': [np.inf] * 20 + list(range(80))})
        summary, flags = diagnose(frame)
        self.assertNotIn('excessive_missing', flags.case.tolist())
        self.assertEqual(summary.loc['infinite', 'n_infinite'], 20)

    def test_relative_constancy(self):
        frame = pd.DataFrame({'negative': [-100.2, -99.8], 'physical': [99., 101.],
                              'zero': [-1e-9, 1e-9], 'exact': [0., 0.]})
        summary, flags = diagnose(frame)
        self.assertTrue(summary.loc['negative', 'near_constant'])
        self.assertFalse(summary.loc['physical', 'near_constant'])
        self.assertFalse(summary.loc['zero', 'near_constant'])
        self.assertTrue(summary.loc['exact', 'constant'])
        self.assertTrue(diagnose(frame, absolute_tolerances={'zero': 3e-9})[0].loc['zero', 'near_constant'])
        dominant = pd.DataFrame({'value': [100.] * 99 + [110.]})
        self.assertFalse(diagnose(dominant)[0].loc['value', 'near_constant'])

    def test_zero_separation_and_discrete(self):
        frame = pd.DataFrame({
            'off': np.r_[np.zeros(20), np.linspace(90, 110, 80)],
            'touching_zero': np.r_[np.zeros(20), np.linspace(0.001, 100, 80)],
            'signed': np.r_[np.zeros(20), np.linspace(-100, 100, 80)],
            'binary': [0] * 20 + [1] * 80,
            'nonzero_spike': np.r_[np.repeat(7., 20), np.linspace(1, 5, 80)],
        })
        _, flags = diagnose(frame)
        self.assertEqual(flags.feature.tolist(), ['off'])
        self.assertTrue(diagnose(frame, discrete_features=['off'])[1].empty)
        _, flags = diagnose(frame, continuous_features=['binary'])
        self.assertEqual(set(flags.feature), {'off', 'binary'})
        with self.assertRaises(ValueError):
            diagnose(frame, discrete_features=['binary'], continuous_features=['binary'])

    def test_overlap_and_bounds(self):
        frame = pd.DataFrame({'a': [0., 1., 2., 3.], 'b': [1., 2., 3., 4.],
                              'y': [0, 1, 0, 1]}, index=[5, 5, 7, 8])
        mask = invalid_mask(frame, {'a': [0]}, {'a': (None, 2)})
        proposals, blocks = propose_blocks(mask)
        full = next(b for b in blocks.values() if b['features'] == ['a', 'b'])
        broad = next(b for b in blocks.values() if b['features'] == ['b'])
        self.assertEqual(full['positions'].tolist(), [1, 2])
        self.assertEqual(broad['positions'].tolist(), [0, 1, 2, 3])
        self.assertTrue(set(full['positions']) <= set(broad['positions']))
        self.assertEqual(select_block(frame, full).index.tolist(), [5, 7])
        self.assertIn('y', select_block(frame, full))
        self.assertFalse(proposals.dominated.any())

    def test_nonfinite_and_empty(self):
        frame = pd.DataFrame({'a': [1., np.inf, np.nan], 'b': [2., 3., 4.]})
        self.assertEqual(invalid_mask(frame).a.tolist(), [False, True, True])
        for frame in (pd.DataFrame(), pd.DataFrame({'a': [np.nan]})):
            proposals, blocks = propose_blocks(invalid_mask(frame))
            self.assertTrue(proposals.empty)
            self.assertFalse(blocks)
        with self.assertRaises(ValueError):
            invalid_mask(pd.DataFrame({'a': [1]}), {'typo': [0]})

    def test_different_features_and_bounded_search(self):
        frame = pd.DataFrame({'a': [0., 1., 2.], 'b': [1., 0., 2.]})
        proposals, blocks = propose_blocks(invalid_mask(frame, {'a': [0], 'b': [0]}))
        self.assertEqual(len(proposals[proposals.features == 1]), 2)
        self.assertFalse(proposals.dominated.any())
        mask = pd.DataFrame(np.eye(15, dtype=bool))
        proposals, blocks = propose_blocks(mask, max_candidates=12)
        self.assertLessEqual(len(blocks), 12)
        self.assertEqual(proposals.attrs['search'], 'bounded heuristic')
        for block in blocks.values():
            expected = np.flatnonzero(~mask[block['features']].any(axis=1))
            np.testing.assert_array_equal(block['positions'], expected)


if __name__ == '__main__':
    unittest.main()