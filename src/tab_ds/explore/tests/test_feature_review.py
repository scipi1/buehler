"""Fast headless tests for review widgets and decision persistence."""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.tab_ds.explore.feature_review import FeatureReview, load_decisions
from src.tab_ds.explore.table_blocks import diagnose, invalid_mask, propose_blocks


class FeatureReviewTests(unittest.TestCase):
    def test_nearly_identical_summary(self):
        tables = {'shot': pd.DataFrame({'sensor': [100., 100.1, 100.2]})}
        _, flags = diagnose(tables['shot'])
        review = FeatureReview(tables, {'shot': flags}, Path('unused.json'))
        cells = review.widget.children[0].children
        self.assertEqual(cells[7].value, '<b>Nearly Identical</b>')
        self.assertIn('Unique: 3', cells[8].value)
        self.assertIn('relative range:', cells[8].value)

    def make_review(self, path):
        tables = {'shot': pd.DataFrame({'sensor': [0., 10., 11.], 'constant': [2.] * 3})}
        flags = {'shot': pd.DataFrame([
            dict(feature='sensor', case='possible_machine_off_zero', reason='Separated zeros'),
            dict(feature='constant', case='constant', reason='No variation'),
        ])}
        return FeatureReview(tables, flags, path)

    def test_buttons_roundtrip_and_block_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'decisions.json'
            review = self.make_review(path)
            cells = review.widget.children[0].children
            self.assertTrue(all('review-header' in cell._dom_classes for cell in cells[:5]))
            self.assertTrue(all('review-odd' in cell._dom_classes for cell in cells[5:10]))
            self.assertTrue(all('review-even' in cell._dom_classes for cell in cells[10:15]))
            self.assertEqual(cells[2].value, '<b>Class</b>')
            self.assertEqual(cells[3].value, '<b>Summary</b>')
            self.assertEqual(cells[7].value, '<b>Possible Machine Off</b>')
            review.controls['shot', 'constant'].value = 'drop'
            self.assertEqual(review.snapshot()['tables']['shot']['sensor']['invalid_values'], [0.0])
            review.save_button.click()
            self.assertTrue(path.exists())
            saved = load_decisions(path, review.tables)
            review.controls['shot', 'sensor'].value = 'drop'
            review.load_button.click()
            self.assertEqual(review.controls['shot', 'sensor'].value, 'blocks')
            self.assertEqual(review.snapshot(), saved)
            invalid, ranges, excluded = review.rules()
            mask = invalid_mask(review.tables['shot'], invalid['shot'], ranges['shot'], excluded['shot'])
            self.assertEqual(mask.sensor.tolist(), [True, False, False])
            self.assertNotIn('constant', mask)
            proposals, blocks = propose_blocks(mask)
            self.assertEqual(proposals.rows.tolist(), [2])

    def test_incompatible_load_preserves_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'decisions.json'
            review = self.make_review(path)
            before = review.snapshot()
            path.write_text(json.dumps({'version': 1, 'tables': {}}))
            review.load_button.click()
            self.assertEqual(review.snapshot(), before)
            legacy = review.snapshot()
            legacy['tables']['shot']['sensor']['action'] = 'keep'
            path.write_text(json.dumps(legacy))
            review.load_button.click()
            self.assertEqual(review.snapshot(), before)
            self.assertIn('Not loaded', review.status.value)


if __name__ == '__main__':
    unittest.main()