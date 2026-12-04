"""Notebook feature review controls and validated local decision persistence."""

import json
import math
from html import escape
from pathlib import Path

import ipywidgets as widgets

from src.tab_ds.explore.table_blocks import numeric_features


def validate_decisions(payload, tables):
    """Require the current table/feature schema before applying saved decisions."""
    if not isinstance(payload, dict) or payload.get('version') != 1:
        raise ValueError('Unsupported decision file version')
    decisions = payload.get('tables')
    if not isinstance(decisions, dict) or set(decisions) != set(tables):
        raise ValueError('Decision file tables do not match the loaded tables')
    for name, frame in tables.items():
        entries = decisions[name]
        if not isinstance(entries, dict) or set(entries) != set(numeric_features(frame)):
            raise ValueError(f'{name}: saved feature names do not match the loaded table')
        for feature, entry in entries.items():
            if not isinstance(entry, dict) or entry.get('action') not in ('keep', 'drop', 'blocks'):
                raise ValueError(f'{name}/{feature}: invalid action')
            values, bounds = entry.get('invalid_values'), entry.get('valid_range')
            if not isinstance(values, list) or not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f'{name}/{feature}: invalid values or bounds format')
            for value in values + [b for b in bounds if b is not None]:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f'{name}/{feature}: rules require finite numbers')
            low, high = bounds
            if low is not None and high is not None and low > high:
                raise ValueError(f'{name}/{feature}: lower bound exceeds upper bound')
    return payload


def decision_rules(payload, tables):
    """Translate reviewed choices into inputs for invalid_mask."""
    validate_decisions(payload, tables)
    invalid, ranges, excluded = {}, {}, {}
    for name, entries in payload['tables'].items():
        invalid[name], ranges[name], excluded[name] = {}, {}, []
        for feature, entry in entries.items():
            if entry['action'] == 'drop':
                excluded[name].append(feature)
            elif entry['action'] == 'blocks':
                invalid[name][feature] = entry['invalid_values']
                ranges[name][feature] = entry['valid_range']
    return invalid, ranges, excluded


def save_decisions(path, payload, tables):
    """Validate, then atomically replace the local JSON file."""
    validate_decisions(payload, tables)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_decisions(path, tables):
    """Reject incompatible files without altering current UI choices."""
    return validate_decisions(json.loads(Path(path).read_text(encoding='utf-8')), tables)


class FeatureReview:
    """Spreadsheet-style flagged-feature review with two choices and two buttons."""

    def __init__(self, tables, flags, path):
        self.tables, self.path = tables, Path(path)
        self.decisions = {'version': 1, 'tables': {
            name: {feature: dict(action='keep', invalid_values=[], valid_range=[None, None])
                   for feature in numeric_features(frame)}
            for name, frame in tables.items()
        }}
        self.controls = {}
        labels = {
            'excessive_missing': 'Missing Values',
            'possible_machine_off_zero': 'Possible Machine Off',
            'constant': 'Constant',
            'approximately_constant': 'Nearly Identical',
        }
        cells = [widgets.HTML(f'<b>{label}</b>')
                 for label in ('Table', 'Feature', 'Class', 'Summary', 'Decision')]
        for name, table_flags in flags.items():
            for feature, rows in table_flags.groupby('feature', sort=False):
                entry = self.decisions['tables'][name][feature]
                entry['action'] = 'blocks'
                if (rows.case == 'possible_machine_off_zero').any():
                    entry['invalid_values'] = [0.0]
                control = widgets.Dropdown(
                    options=[('Consider for splitting', 'blocks'), ('Exclude', 'drop')],
                    value='blocks', layout=widgets.Layout(width='210px'))
                control.observe(self._changed, names='value')
                self.controls[name, feature] = control
                cells.extend([
                    widgets.HTML(escape(name)), widgets.HTML(escape(feature)),
                    widgets.HTML('<br>'.join(f'<b>{escape(labels[case])}</b>' for case in rows.case)),
                    widgets.HTML('<br>'.join(escape(reason) for reason in rows.reason)), control,
                ])
        for index, cell in enumerate(cells):
            row = index // 5
            cell.add_class('review-header' if row == 0 else
                           'review-odd' if row % 2 else 'review-even')
            cell.layout.margin = '0'
            cell.layout.padding = '8px 6px'
        grid = widgets.GridBox(cells, layout=widgets.Layout(
            grid_template_columns='80px 170px 170px minmax(300px, 1fr) 220px',
            grid_gap='0', width='100%', border='1px solid #cccccc'))
        grid.add_class('feature-review-grid')
        row_style = widgets.HTML('''<style>
            .feature-review-grid > .review-header { background: #dce4ec; color: #202020; }
            .feature-review-grid > .review-odd { background: #ffffff; color: #202020; }
            .feature-review-grid > .review-even { background: #eef2f6; color: #202020; }
        </style>''')
        self.status = widgets.HTML()
        self.save_button = widgets.Button(description='Save / Update JSON', button_style='success')
        self.load_button = widgets.Button(description='Load JSON')
        self.save_button.on_click(self._save)
        self.load_button.on_click(self._load)
        self.widget = widgets.VBox([
            grid if self.controls else widgets.HTML('No flagged features to review.'),
            widgets.HBox([self.save_button, self.load_button]), self.status, row_style,
        ])

    def _changed(self, change=None):
        self.status.value = 'Unsaved changes. Rerun block creation to apply current choices.'

    def snapshot(self):
        payload = json.loads(json.dumps(self.decisions))
        for (name, feature), control in self.controls.items():
            payload['tables'][name][feature]['action'] = control.value
        return validate_decisions(payload, self.tables)

    def _save(self, button=None):
        try:
            save_decisions(self.path, self.snapshot(), self.tables)
            self.status.value = 'Saved: ' + escape(str(self.path))
        except (OSError, ValueError, TypeError) as error:
            self.status.value = 'Not saved: ' + escape(str(error))

    def _load(self, button=None):
        try:
            payload = load_decisions(self.path, self.tables)
            # Do not silently reinterpret legacy keep choices or hide old custom rules.
            for name, entries in payload['tables'].items():
                for feature, entry in entries.items():
                    expected = self.decisions['tables'][name][feature]
                    actions = ('blocks', 'drop') if (name, feature) in self.controls else ('keep',)
                    if (entry['action'] not in actions
                            or entry['invalid_values'] != expected['invalid_values']
                            or entry['valid_range'] != expected['valid_range']):
                        raise ValueError('Saved rules do not match this two-choice review. '
                                         'Review current choices and save a new file.')
        except (OSError, ValueError, TypeError) as error:
            self.status.value = 'Not loaded: ' + escape(str(error))
            return
        self.decisions = payload
        for (name, feature), control in self.controls.items():
            control.value = payload['tables'][name][feature]['action']
        self.status.value = 'Loaded. Rerun block creation and downstream cells.'

    def rules(self):
        return decision_rules(self.snapshot(), self.tables)
