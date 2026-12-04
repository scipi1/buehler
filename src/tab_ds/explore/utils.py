"""Small notebook helpers; computation is separate from inline display."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.lib.stat_test import pair_consistency
from .table_blocks import select_block


def profile_html(measurements, path, force=False):
    """Load an existing HTML profile, or generate and save it with Sweetviz.

    Existence is the only reuse criterion. Force regeneration after changing
    inputs or profiling settings. No pickle, hashes or image exports are used.
    """
    path = Path(path)
    if path.is_file() and not force:
        print(f'Loaded {path.name}')
        return path.read_text(encoding='utf-8')
    import sweetviz as sv
    if not hasattr(np, 'NaN'):
        np.NaN = np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    report = sv.analyze(measurements, pairwise_analysis='off')
    report.show_html(filepath=str(path), open_browser=False, layout='vertical')
    return path.read_text(encoding='utf-8')


def saved_table(path, compute, *, force=False):
    """Load a named CSV, or call a zero-argument calculation and save its table.

    For flat report tables with ordinary columns and no meaningful row index.
    No settings validation or automatic invalidation: force recomputation after
    changing inputs, strata or tests. CSV is the actual reload format, not an
    inspection copy. DataFrame attrs are intentionally not persisted.
    """
    path = Path(path)
    if path.is_file() and not force:
        print(f'Loaded {path.name}')
        return pd.read_csv(path, keep_default_na=False, na_values=[''],
                           dtype={k: str for k in ('table', 'stratum', 'feature', 'test', 'status')})
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    print(f'Saved {path.name}')
    return result


def selected_strata(frame, blocks, keys):
    """Select requested blocks and reject stale/unknown block identifiers."""
    unknown = set(keys) - set(blocks)
    if unknown:
        raise ValueError(f'Unknown block IDs: {sorted(unknown)}')
    return {key: select_block(frame, blocks[key]) for key in keys}


def determinism_report(strata, features, eps, min_unique, method):
    """Compute reusable deterministic-pair tables without creating figures."""
    classes, r = pair_consistency.classify_cells(strata, features, eps, min_unique, method)
    return dict(classes=classes, r=r,
                deterministic=pair_consistency.deterministic_pairs(strata, classes),
                partial=pair_consistency.partially_perfect(classes),
                constant=pair_consistency.constant_table(strata, features, 'y'))


def feature_unit(root, table, feature):
    """Look up a feature unit without modifying source metadata."""
    path = Path(root) / 'data/01_LMG/04_LMG_Data_Analysis/metadataset/features.json'
    prefixes = {'shot': 'samples_export_test_feat', 'trend': 'trend_data_export_test'}
    entries = json.loads(path.read_text(encoding='utf-8'))['features'] if path.exists() else {}
    return entries.get(f'{prefixes.get(table, table)}.{feature}', {}).get('unit', '')


def signal_series(values, sample, signal):
    """Return time in seconds and values for a zero-based signal, without padding."""
    t, v = values[sample, :, 2 * signal], values[sample, :, 2 * signal + 1]
    finite = ~np.isnan(t)
    return t[finite] / 1000, v[finite]


def signal_times(curve_ids, path):
    """Derive synchronized sample timestamps from CSV starts or raw TSV rows.

    No derived CSV is written by this function.
    """
    path = Path(path)
    if path.suffix == '.csv':
        starts = pd.read_csv(path, index_col=0).iloc[:, 0]
    else:
        starts = pd.read_csv(path, sep='\t', usecols=['curve_id', 'time_us']).groupby('curve_id')['time_us'].min()
    values = starts.loc[curve_ids.ravel()].to_numpy().reshape(curve_ids.shape)
    if not np.all(values.max(axis=1) == values.min(axis=1)):
        raise ValueError('Curves are not synchronous')
    return pd.to_datetime(values[:, 0], unit='us', utc=True).tz_convert('Europe/Zurich')


def signal_metadata(path):
    """Read ordered display names and SET/MEAS roles from signal metadata."""
    meta = (pd.read_csv(path, sep='\t').dropna(subset=['object_number'])
            .drop_duplicates('object_number').set_index('object_number').sort_index())
    names = [f"{r.short_text.strip()} [{r.unit.strip('[]')}]" for r in meta.itertuples()]
    roles = ['SET' if t == 'ANALOG_OUT' else 'MEAS' for t in meta.signal_type]
    return names, roles


def signal_overview(values, absolute_time, signal, limit):
    """Prepare evenly spaced-in-time signal curves; never cache plotting objects."""
    positions = np.linspace(0, len(values) - 1, min(limit, len(values))).astype(int)
    indices = np.unique(np.argsort(absolute_time.asi8)[positions])
    return indices, [signal_series(values, i, signal) for i in indices], np.array(
        [absolute_time[i].value for i in indices])