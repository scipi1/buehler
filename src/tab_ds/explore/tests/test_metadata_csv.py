"""Fast metadata CSV tests using isolated files, not the production database."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[4]
MODULE = ROOT / 'data/01_LMG/04_LMG_Data_Analysis/metadatabase.py'
spec = importlib.util.spec_from_file_location('metadata_csv_test_module', MODULE)
md = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md)


class MetadataCsvTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / 'features.json'
        feature = dict(display_name='Sensor', description='Text, with "quotes"\nand newline',
                       unit='bar', role='measurement', tags=['a,b'], depends_on=[],
                       annotations=[{'text': 'Keep this'}], origin={'table': 'test'},
                       statistics={'mean': 1.25}, custom={'preserve': True})
        self.db = dict(schema_version=1, features={'test.a': feature}, relations=[],
                       notes=['Preserve notes'])
        md.save_database(self.db, self.path)
        self.csv = md.export_csv(self.path)

    def rewrite(self, change):
        with self.csv.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            headers, rows = reader.fieldnames, list(reader)
        change(rows)
        with self.csv.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)

    def test_roundtrip(self):
        result = md.import_csv(self.csv, self.path)
        self.assertEqual(result['features'], self.db['features'])
        self.assertEqual(result['notes'], self.db['notes'])
        self.assertEqual(result['relations'], self.db['relations'])
        self.assertEqual(json.loads(self.path.with_suffix('.json.bak').read_text()), self.db)

    def test_edit_and_clear_preserve_reference_fields(self):
        self.rewrite(lambda rows: rows[0].update(description='', unit='MPa', tags='',
                                               **{'statistics.mean': '999'}))
        result = md.import_csv(self.csv, self.path)['features']['test.a']
        self.assertEqual(result['description'], '')
        self.assertEqual(result['unit'], 'MPa')
        self.assertEqual(result['tags'], [])
        for key in ('statistics', 'origin', 'annotations', 'custom'):
            self.assertEqual(result[key], self.db['features']['test.a'][key])

    def test_invalid_inputs_do_not_write_json(self):
        original = self.path.read_bytes()
        for field, value in [('feature_id', 'unknown'), ('tags', '[1]'),
                             ('tags', 'not JSON'), ('depends_on', '["missing"]'),
                             ('depends_on', '["test.a"]')]:
            with self.subTest(field=field, value=value):
                self.rewrite(lambda rows: rows[0].update(
                    feature_id='test.a', tags='[]', depends_on='[]'))
                self.rewrite(lambda rows: rows[0].update({field: value}))
                with self.assertRaises(ValueError):
                    md.import_csv(self.csv, self.path)
                self.assertEqual(self.path.read_bytes(), original)

    def test_duplicates_rejected(self):
        self.rewrite(lambda rows: rows.append(rows[0].copy()))
        with self.assertRaises(ValueError):
            md.import_csv(self.csv, self.path)

    def test_export_does_not_overwrite_edits(self):
        with self.assertRaises(FileExistsError):
            md.export_csv(self.path)

    def test_partial_import_preserves_omitted_features(self):
        db = md.load_database(self.path)
        db['features']['test.b'] = {'description': 'Keep me', 'depends_on': []}
        md.save_database(db, self.path)
        result = md.import_csv(self.csv, self.path)
        self.assertEqual(result['features']['test.b'], db['features']['test.b'])


if __name__ == '__main__':
    unittest.main()