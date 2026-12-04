"""Extract shot features (velocity/pressure SET vs MEAS) for all samples.

Output: processed/samples_export_test_feat.npz with
    X (n, p) float64, feature_names (p,), units (p,), day, cycvar, y, curve_ids

Usage
    python extract_shot_features.py            # extract and save npz
    python extract_shot_features.py --apply    # also register features in features.json
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .shot_features import FEATURES, NAMES, shot_features
else:
    from shot_features import FEATURES, NAMES, shot_features

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / 'data' / '01_LMG' / '02_LMG_Extracted_Tables' / 'processed'
SRC = PROC / 'samples_export_test.npz'
OUT = PROC / 'samples_export_test_feat.npz'
META = ROOT / 'data' / '01_LMG' / '04_LMG_Data_Analysis' / 'metadataset' / 'features.json'
TABLE = 'samples_export_test_feat'
SCRIPT_ID = 'src/ts_feat_eng/extract_shot_features.py'


def series(X, i, s):
    t, v = X[i, :, 2 * (s - 1)], X[i, :, 2 * (s - 1) + 1]
    m = ~np.isnan(t)
    return t[m].astype(float), v[m].astype(float)


def extract():
    d = np.load(SRC, allow_pickle=True)
    X = d['X']
    F = np.full((X.shape[0], len(NAMES)), np.nan)
    for i in range(X.shape[0]):
        f = shot_features(series(X, i, 14), series(X, i, 13), series(X, i, 10), series(X, i, 11))
        F[i] = [f[k] for k in NAMES]
    units = np.array([FEATURES[k][0] for k in NAMES])
    np.savez_compressed(OUT, X=F, feature_names=np.array(NAMES), units=units,
                        day=d['day'], cycvar=d['cycvar'], y=d['y'], curve_ids=d['curve_ids'])
    df = pd.DataFrame(F, columns=NAMES)
    with pd.option_context('display.width', 200, 'display.max_columns', 10):
        print(df.describe(percentiles=[0.05, 0.5, 0.95]).T.round(3).to_string())
    print(f'\nSaved {OUT}  shape={F.shape}')
    return F


def stats(x):
    f = x[np.isfinite(x)]
    s = dict(total=int(x.size), missing=int(x.size - f.size), finite=int(f.size),
             missing_fraction=float(1 - f.size / x.size))
    if f.size:
        q = np.percentile(f, [1, 25, 50, 75, 99])
        s.update(min=float(f.min()), max=float(f.max()), mean=float(f.mean()), std=float(f.std()),
                 q01=q[0], q25=q[1], median=q[2], q75=q[3], q99=q[4], unique=int(np.unique(f).size))
    return s


# Fields describing the data: always refreshed by this script.
DATA_FIELDS = ('origin', 'source_signature', 'dtype', 'shape', 'statistics',
               'statistics_source', 'statistics_updated_at', 'statistics_stale', 'available')
# Fields a user may edit: only filled when missing or empty, never overwritten.
USER_FIELDS = ('display_name', 'description', 'unit', 'role')
CONSTANT_NOTE = 'Constant over this dataset; kept for compatibility with other datasets.'


def _empty(v):
    return v is None or v == '' or v == []


def apply_meta(F):
    """Merge features and computed_from relations into features.json.

    Never deletes or overwrites user-editable content (descriptions, units, tags,
    annotations, unknown keys, links or relations added by others).
    """
    shutil.copy2(META, META.with_suffix('.json.bak'))
    meta = json.loads(META.read_text(encoding='utf-8'))
    feats = meta['features']
    now = datetime.now(timezone.utc).isoformat()
    sig = {'size': OUT.stat().st_size, 'mtime_ns': OUT.stat().st_mtime_ns}
    n_new, n_upd, conflicts = 0, 0, []

    for j, name in enumerate(NAMES):
        unit, desc, srcs = FEATURES[name]
        key, srcs = f'{TABLE}.{name}', [f'samples_export_test.{s}' for s in srcs]
        col = F[:, j]
        fin = col[np.isfinite(col)]
        # tolerance: SET times are float32, so "equal" values differ by ~1e-3 ms
        constant = bool(fin.size) and float(np.ptp(fin)) <= 1e-3 * max(1.0, abs(float(fin.mean())))
        data = {'origin': {'table': TABLE, 'file': str(OUT), 'array': 'X', 'index': j},
                'source_signature': sig, 'dtype': 'float64', 'shape': [F.shape[0]],
                'statistics': stats(col), 'statistics_source': sig,
                'statistics_updated_at': now, 'statistics_stale': False, 'available': True}
        user = {'display_name': name, 'description': desc, 'unit': unit, 'role': 'measurement'}

        if key not in feats:
            feats[key] = {**user, 'tags': [], 'annotations': [], 'depends_on': [],
                          'dependents': [], **data}
            n_new += 1
        else:
            e = feats[key]
            for f in USER_FIELDS:
                if _empty(e.get(f)):
                    e[f] = user[f]
                elif e[f] != user[f]:
                    conflicts.append(f'{key}.{f}: kept "{e[f]}" (script: "{user[f]}")')
            e.update(data)
            for f in ('tags', 'annotations', 'depends_on', 'dependents'):
                e.setdefault(f, [])
            n_upd += 1

        e = feats[key]
        for t in ['shot_feature'] + (['constant'] if constant else []):
            if t not in e['tags']:
                e['tags'].append(t)
        if constant and CONSTANT_NOTE not in e['annotations']:
            e['annotations'].append(CONSTANT_NOTE)
        for s in srcs:  # add missing links only, never remove
            if s not in e['depends_on']:
                e['depends_on'].append(s)
            if s in feats and key not in feats[s].setdefault('dependents', []):
                feats[s]['dependents'].append(key)

    # features of this table no longer produced by the code: keep, mark unavailable
    gone = [k for k in feats if k.startswith(TABLE + '.') and k.split('.', 1)[1] not in NAMES]
    for k in gone:
        feats[k]['available'] = False

    # replace only the relations written by this script
    rels = [r for r in meta.get('relations', []) if r.get('verified_by') != SCRIPT_ID]
    n_old = len(meta.get('relations', [])) - len(rels)
    for name in NAMES:
        unit, desc, srcs = FEATURES[name]
        rels.append({'type': 'computed_from', 'feature': f'{TABLE}.{name}',
                     'sources': [f'samples_export_test.{s}' for s in srcs], 'formula': desc,
                     'verified_by': SCRIPT_ID, 'verified_at': now})
    meta['relations'] = rels
    meta['updated_at'] = now

    tmp = META.with_suffix('.json.tmp')  # atomic write
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(META)

    print(f'features.json: {n_new} added, {n_upd} refreshed, {len(gone)} marked unavailable, '
          f'{n_old} own relations replaced by {len(NAMES)} (backup: features.json.bak)')
    for c in conflicts:
        print('  conflict', c)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true', help='register features in features.json')
    args = ap.parse_args()
    F = extract()
    if args.apply:
        apply_meta(F)
