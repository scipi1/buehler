"""Assemble the LMG tabular dataset (design matrix X + binary target Y).

Joins the shot-feature table (samples_export_test_feat.npz, base table) with
the trend table (trend_data_export_test.npz) on the ID feature(s), cleans the
features (NaN threshold, exclusions, transforms), normalizes, and saves a
single portable npz plus a human-readable log.

Usage
    python generate_ds.py                          # defaults -> data/LMG_tabular_ds.npz
    python generate_ds.py --nan-threshold 0.2 --normalize minmax11
    python generate_ds.py --transform timestamp:elapsed_days timestamp:hour_of_day
    python generate_ds.py --exclude p_cav3max mf1_q1 --categorical cycvar:drop
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / 'data' / '01_LMG' / '02_LMG_Extracted_Tables' / 'processed'
DEF_SAMPLES = PROC / 'samples_export_test_feat.npz'
DEF_TREND = PROC / 'trend_data_export_test.npz'
DEF_OUT = ROOT / 'data' / 'LMG_tabular_ds.npz'


# ---------------------------------------------------------------------------
# Transform registry: raw array -> new numeric feature.
# Each function gets the raw column (object array) and returns (name, values).
# ---------------------------------------------------------------------------
def _to_ts(col):
    return pd.to_datetime(pd.Series(col), utc=True, format='mixed')


def tf_elapsed_days(col):
    ts = _to_ts(col)
    return 'elapsed_days', (ts - ts.min()).dt.total_seconds().to_numpy() / 86400.0


def tf_hour_of_day(col):
    ts = _to_ts(col)
    return 'hour_of_day', (ts.dt.hour + ts.dt.minute / 60.0).to_numpy()


TRANSFORMS = {'elapsed_days': tf_elapsed_days, 'hour_of_day': tf_hour_of_day}


def parse_kv(items, valid, what):
    """Parse ['col:op', ...] into {col: op}, validating op."""
    out = {}
    for it in items or []:
        col, _, op = it.partition(':')
        if op not in valid:
            raise SystemExit(f'Unknown {what} "{op}" in "{it}". Valid: {sorted(valid)}')
        out[col] = op
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--samples', type=Path, default=DEF_SAMPLES, help='base table npz')
    ap.add_argument('--trend', type=Path, default=DEF_TREND, help='trend table npz')
    ap.add_argument('--out', type=Path, default=DEF_OUT, help='output npz path')
    ap.add_argument('--log', type=Path, default=None,
                    help='log file (default: <out> with .log suffix)')
    ap.add_argument('--join-keys', default='day,cycvar',
                    help='comma-separated ID features chaining the tables (not included in X)')
    ap.add_argument('--target', default='y', help='target array name in the base table')
    ap.add_argument('--nan-threshold', type=float, default=0.10,
                    help='max allowed NaN fraction per feature; above -> dropped (default 0.10)')
    ap.add_argument('--exclude', nargs='*', default=['id'],
                    help='extra columns to actively exclude')
    ap.add_argument('--transform', nargs='*', default=['timestamp:elapsed_days'],
                    help='col:func transforms of raw (non-numeric) arrays, e.g. timestamp:hour_of_day')
    ap.add_argument('--normalize', choices=['minmax01', 'minmax11', 'none'], default='minmax01',
                    help='feature scaling (default minmax01 -> [0,1])')
    ap.add_argument('--categorical', nargs='*', default=['cycvar:drop'],
                    help='col:{drop,scale,onehot} handling of categorical features')
    ap.add_argument('--missing-indicators', action='store_true',
                    help='add a *_missing indicator for each imputed feature')
    args = ap.parse_args(argv)

    log_path = args.log or args.out.with_suffix('.log')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        handlers=[logging.FileHandler(log_path, mode='w', encoding='utf-8'),
                                  logging.StreamHandler(sys.stdout)])
    log = logging.info
    log(f'generate_ds.py  samples={args.samples}  trend={args.trend}')
    log(f'out={args.out}  nan_threshold={args.nan_threshold}  normalize={args.normalize}')

    join_keys = [k.strip() for k in args.join_keys.split(',')]
    transforms = parse_kv(args.transform, TRANSFORMS, 'transform')
    cat_ops = parse_kv(args.categorical, {'drop', 'scale', 'onehot'}, 'categorical op')

    # ---- load ---------------------------------------------------------------
    s = np.load(args.samples, allow_pickle=True)
    t = np.load(args.trend, allow_pickle=True)
    base_X, base_names = s['X'], [str(n) for n in s['feature_names']]
    t_cols = [str(c) for c in t['columns']]
    t_X = t['X']

    # ---- join trend onto samples on the ID feature(s) ------------------------
    def key_of(d, k, cols=None):
        raw = pd.Series(d[k] if k in d.files else d['X'][:, cols.index(k)])
        num = pd.to_numeric(raw, errors='coerce')  # unify int/float repr ('2479' vs '2479.0')
        out_ = raw.map(lambda x: '' if pd.isna(x) else str(x))
        ok = num.notna()
        out_[ok] = num[ok].map(lambda x: f'{x:.10g}')
        return out_.to_numpy()

    sk = np.array(['|'.join(r) for r in zip(*[key_of(s, k) for k in join_keys])])
    tk = np.array(['|'.join(r) for r in zip(*[key_of(t, k, t_cols) for k in join_keys])])
    t_map = {}
    for i, k in enumerate(tk):
        t_map.setdefault(k, i)  # first occurrence wins; keys are unique anyway
    j = np.array([t_map.get(k, -1) for k in sk])
    n_miss = int((j < 0).sum())
    log(f'join on {join_keys}: {len(sk)} base rows, {n_miss} without trend match')
    if n_miss:
        raise SystemExit('Unmatched base rows; check the join keys.')

    # ---- assemble raw feature blocks -----------------------------------------
    names, cols_data = [], []
    for c, n in enumerate(base_names):
        names.append(n)
        cols_data.append(base_X[:, c].astype(float))
    for n in t_cols:
        if n in join_keys:
            continue
        names.append(f'trend.{n}')
        cols_data.append(t_X[j, t_cols.index(n)].astype(float))
    X = np.column_stack(cols_data)
    log(f'assembled {X.shape[0]} rows x {X.shape[1]} raw features')

    # ---- exclusions + categorical policy --------------------------------------
    drop = []
    excl = set(args.exclude or [])
    for n in names:
        if n in excl or n.split('.', 1)[-1] in excl:
            drop.append((n, 'actively excluded (--exclude)'))
    onehot_cols = []
    for col, op in cat_ops.items():
        hit = [n for n in names if n == col or n.split('.', 1)[-1] == col]
        if not hit and col in s.files:  # metadata array of the base table (e.g. cycvar)
            if op == 'onehot':
                onehot_cols.append((col, s[col]))
            else:
                drop.append((col, f'categorical: {op}'))
            continue
        for n in hit:
            if op == 'onehot':
                onehot_cols.append((n, X[:, names.index(n)]))
                drop.append((n, 'categorical: one-hot encoded'))
            elif op == 'drop':
                drop.append((n, 'categorical: drop'))
            # 'scale': stays, normalized like any numeric feature
    drop_names = {n for n, _ in drop}
    keep = [i for i, n in enumerate(names) if n not in drop_names]

    # ---- NaN threshold --------------------------------------------------------
    kept = []
    for i in keep:
        frac = float(np.isnan(X[:, i]).mean())
        if frac > args.nan_threshold:
            drop.append((names[i], f'NaN fraction {frac:.1%} > threshold {args.nan_threshold:.0%}'))
        else:
            kept.append(i)

    # ---- transforms of raw arrays (e.g. timestamps) ----------------------------
    feats = [X[:, i] for i in kept]
    fnames = [names[i] for i in kept]
    for col, op in transforms.items():
        if col not in t.files:
            log(f'WARNING: transform source {col!r} not found, skipped')
            continue
        new_name, vals = TRANSFORMS[op](t[col][j])
        feats.append(np.asarray(vals, dtype=float))
        fnames.append(new_name)
        log(f'transform: {col}:{op} -> {new_name}')

    # ---- one-hot ----------------------------------------------------------------
    for col, vals in onehot_cols:
        vals = np.asarray(vals)
        cats = np.unique(vals[~pd.isna(vals)])
        for c in cats:
            feats.append((vals == c).astype(float))
            fnames.append(f'{col}={c}')
        log(f'one-hot: {col} -> {len(cats)} columns')

    F = np.column_stack(feats).astype(np.float64)

    # ---- impute remaining NaNs (median) ------------------------------------------
    ind_cols = []
    for i, n in enumerate(fnames):
        m = np.isnan(F[:, i])
        if not m.any():
            continue
        med = float(np.nanmedian(F[:, i]))
        F[m, i] = med
        if args.missing_indicators:
            ind_cols.append((f'{n}_missing', m.astype(float)))
        log(f'imputed {n}: {m.sum()} NaN -> median {med:.4g}')
    for n, v in ind_cols:
        F = np.column_stack([F, v])
        fnames.append(n)

    # ---- normalize ------------------------------------------------------------------
    fmin, fmax = np.nanmin(F, axis=0), np.nanmax(F, axis=0)
    rng = np.where(fmax > fmin, fmax - fmin, 1.0)
    const = [fnames[i] for i in range(F.shape[1]) if fmax[i] == fmin[i]]
    if args.normalize == 'minmax01':
        F = (F - fmin) / rng
    elif args.normalize == 'minmax11':
        F = 2.0 * (F - fmin) / rng - 1.0
    log(f'normalization: {args.normalize}' + (f'  constant features: {const}' if const else ''))

    Y = s[args.target].astype(np.int8)

    # ---- save -----------------------------------------------------------------------
    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: s[k] for k in s.files if k not in ('X', 'feature_names', 'units', args.target)}
    if 'timestamp' in t.files:
        meta['timestamp'] = t['timestamp'][j]
    np.savez_compressed(args.out, X=F.astype(np.float32), Y=Y,
                        feature_names=np.array(fnames), feat_min=fmin, feat_max=fmax, **meta)

    # ---- log summary -------------------------------------------------------------------
    log('\n=== INCLUDED FEATURES ===')
    for n in fnames:
        log(f'  + {n}')
    log('\n=== EXCLUDED FEATURES ===')
    for n, r in drop:
        log(f'  - {n}: {r}')
    log(f'\nSaved {args.out}')
    log(f'X shape: {F.shape[0]} x {F.shape[1]} (n samples x p features), dtype float32')
    log(f'Y shape: ({Y.shape[0]},), binary target, class counts {dict((int(k), int(v)) for k, v in zip(*np.unique(Y, return_counts=True)))}')
    log(f'Log: {log_path}')


if __name__ == '__main__':
    main()  # no args needed: defaults produce data/LMG_tabular_ds.npz
