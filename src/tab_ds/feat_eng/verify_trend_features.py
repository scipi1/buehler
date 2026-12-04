"""Check whether trend_data scalars are statistics of the sample curves.

Steps
1. Join each curve sample to its trend_data row (nearest timestamp).
2. Test hypotheses "trend column == stat(curve signal)" and score them.
3. Save all results to processed/trend_feature_verification.csv.
4. With --apply, write accepted hypotheses into features.json as
   "computed_from" relations (plus depends_on / dependents).

Usage
    python verify_trend_features.py            # check only
    python verify_trend_features.py --apply    # check and update features.json
"""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data' / '01_LMG' / '02_LMG_Extracted_Tables'
PROC = DATA / 'processed'
META = ROOT / 'data' / '01_LMG' / '04_LMG_Data_Analysis' / 'metadataset' / 'features.json'
OUT_CSV = PROC / 'trend_feature_verification.csv'

MATCH_TOL_S = 5.0        # max |trend ts - curve start| [s] for a join
R_MIN = 0.95             # min |pearson r| to consider a hypothesis
T_GRID = np.arange(0, 11.0, 0.01)  # [s] grid for the 'at_t' scan
SCRIPT_ID = 'src/ts_feat_eng/verify_trend_features.py'

# Weak links: same sensor, but values are not exactly reproducible from the
# exported curve (saturation at 200 degC, sparse curve sampling). Written as
# 'computed_from_unverified' with the best scoring statistic as evidence.
WEAK = {f'tmp_blk{k}{m}': s for k, s in zip((1, 2, 3), (4, 5, 6))
        for m in ('max', 'min', '_mp1', '_mp2')}
WEAK.update({'t_blk1': 4, 't_blk2': 5})
WEAK_NOTE = ('Same sensor as the curve, but not exactly reproducible: trend values '
             'saturate at 200 degC and the exported curve is sparsely sampled.')

# (trend column, 1-based curve signal, list of statistics)
_TEMP = ['max', 'min', 'mean', 'median', 'first', 'last']
HYP = []
for k, s in zip((1, 2, 3), (4, 5, 6)):
    HYP += [(f'tmp_blk{k}max', s, ['max']), (f'tmp_blk{k}min', s, ['min']),
            (f'tmp_blk{k}_mp1', s, _TEMP + ['at_t']), (f'tmp_blk{k}_mp2', s, _TEMP + ['at_t']),
            (f't_blk{k}', s, _TEMP)]
for k, s in zip((2, 3, 4), (7, 8, 9)):
    HYP += [(f'p_cav{k}max', s, ['max']), (f'p_cav{k}r0', s, ['at_t', 'mean'])]
for k, s in zip((2, 4), (7, 9)):
    HYP += [(f'p_cav{k}r1', s, ['at_t', 'mean']), (f'p_cav{k}r2', s, ['at_t', 'mean'])]
for k, s in zip((1, 2, 3), (1, 2, 3)):
    HYP += [(f'pvac{k}', s, ['min', 'last', 'median', 'at_t'])]
HYP += [('pimax', 11, ['max']), ('pimr0', 11, ['at_t']), ('pimr1', 11, ['at_t']),
        ('pimr2', 11, ['at_t']), ('vcf', 13, ['max']),
        ('sifin', 12, ['max', 'last']), ('sma', 12, ['max', 'last'])]


def load_samples():
    d = np.load(PROC / 'samples_export_test.npz', allow_pickle=True)
    t0 = pd.read_csv(PROC / 'curve_start_time_us.csv', index_col=0).iloc[:, 0]
    start_us = t0.loc[d['curve_ids'][:, 0]].to_numpy().astype('int64')
    return d['X'], start_us


def load_trend():
    # processed npz: sentinels already replaced by NaN by the export script
    d = np.load(PROC / 'trend_data_export_test.npz', allow_pickle=True)
    tr = pd.DataFrame(d['X'], columns=list(d['columns']))
    for k in ('timestamp', 'day', 'quality', 'y'):
        tr[k] = d[k]
    tr = tr[pd.notna(tr['timestamp'])].reset_index(drop=True).copy()
    ts = pd.to_datetime(tr['timestamp'], utc=True, format='mixed')
    tr['ts_us'] = ts.values.astype('datetime64[us]').astype('int64')
    tr['winter'] = tr['timestamp'].str.endswith('+01')
    return tr


def join(start_us, tr):
    """Nearest-time 1:1 join; tries both DST corrections, keeps the best."""
    best = None
    for shift_h in (0, -1):
        tv = tr['ts_us'].to_numpy() + tr['winter'].to_numpy() * int(shift_h * 3.6e9)
        o = np.argsort(tv)
        stt = tv[o]
        i = np.clip(np.searchsorted(stt, start_us), 1, len(stt) - 1)
        j = np.where(np.abs(start_us - stt[i - 1]) <= np.abs(start_us - stt[i]), i - 1, i)
        dt = (stt[j] - start_us) / 1e6
        row = o[j].astype(float)
        row[np.abs(dt) > MATCH_TOL_S] = np.nan
        dup = pd.Series(row).duplicated(keep=False).to_numpy() & ~np.isnan(row)
        row[dup] = np.nan
        ok = ~np.isnan(row)
        rate = ok.mean()
        med = np.median(dt[ok]) if ok.any() else np.nan
        print(f'  winter shift {shift_h:+d} h: matched {rate:.1%}, median dt {med:.3f} s')
        if best is None or rate > best[0]:
            best = (rate, shift_h, row)
    return best


def series(X, i, s):
    t, v = X[i, :, 2 * (s - 1)], X[i, :, 2 * (s - 1) + 1]
    m = ~np.isnan(t)
    return t[m] / 1e3, v[m].astype(float)


def curve_stats(X, idx, s):
    """Scalar stats, an (n, len(T_GRID)) at_t matrix and value resolution."""
    funcs = {'max': np.max, 'min': np.min, 'mean': np.mean, 'median': np.median,
             'first': lambda v: v[0], 'last': lambda v: v[-1]}
    out = {k: np.full(len(idx), np.nan) for k in funcs}
    grid = np.full((len(idx), len(T_GRID)), np.nan)
    vals = []
    for n, i in enumerate(idx):
        t, v = series(X, i, s)
        if len(v) == 0:
            continue
        for k, f in funcs.items():
            out[k][n] = f(v)
        grid[n] = np.interp(T_GRID, t, v, left=np.nan, right=np.nan)
        vals.append(v)
    u = np.unique(np.concatenate(vals)) if vals else np.array([0.0])
    res = float(np.min(np.diff(u))) if len(u) > 1 else 0.0
    return out, grid, res



def score(x, y):
    """Agreement metrics between computed x and trend y."""
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return dict(n=int(m.sum()), r=np.nan, mad=np.nan, slope=np.nan, icpt=np.nan)
    r = np.corrcoef(x[m], y[m])[0, 1]
    slope, icpt = np.polyfit(x[m], y[m], 1)
    return dict(n=int(m.sum()), r=float(r), mad=float(np.median(np.abs(y[m] - x[m]))),
                slope=float(slope), icpt=float(icpt))


def best_at_t(grid, y):
    """Scan grid times (coarse 50 ms, then fine 10 ms); return (t, score) with max |r|."""
    best_t, best_sc, best_r = np.nan, score(np.array([np.nan]), np.array([np.nan])), -1.0
    for k in range(0, len(T_GRID), 5):
        sc = score(grid[:, k], y)
        if np.isfinite(sc['r']) and abs(sc['r']) > best_r:
            best_t, best_sc, best_r = T_GRID[k], sc, abs(sc['r'])
    if best_r < 0:
        return best_t, best_sc
    kb = int(round(best_t / 0.01))
    for k in range(max(kb - 5, 0), min(kb + 6, len(T_GRID))):
        sc = score(grid[:, k], y)
        if np.isfinite(sc['r']) and abs(sc['r']) > best_r:
            best_t, best_sc, best_r = T_GRID[k], sc, abs(sc['r'])
    return best_t, best_sc


def verdict(sc, res):
    if not np.isfinite(sc['r']):
        return 'no_data'
    if abs(sc['r']) < R_MIN:
        return 'reject'
    if sc['mad'] <= max(res, 1e-6) * 1.01 and 0.9 <= sc['slope'] <= 1.1:
        return 'accept'
    return 'related'


def run_checks():
    print('Loading data ...')
    X, start_us = load_samples()
    tr = load_trend()
    print('Joining samples to trend rows:')
    rate, shift_h, row = join(start_us, tr)
    if rate < 0.9:
        raise SystemExit(f'Join too weak ({rate:.1%}); aborting.')
    idx = np.where(~np.isnan(row))[0]
    trm = tr.iloc[row[idx].astype(int)].reset_index(drop=True)
    print(f'Using winter shift {shift_h:+d} h, {len(idx)} matched samples.\n')

    cache, rows = {}, []
    for col, s, stats in HYP:
        if col not in trm:
            continue
        y = pd.to_numeric(trm[col], errors='coerce').to_numpy(float)
        if s not in cache:
            cache[s] = curve_stats(X, idx, s)
        st, grid, res = cache[s]
        mean_y = np.nanmean(y) if np.isfinite(y).any() else np.nan
        cv = np.nanstd(y) / abs(mean_y) if mean_y else np.nan
        for stat in stats:
            if stat == 'at_t':
                t_best, sc = best_at_t(grid, y)
            else:
                t_best, sc = np.nan, score(st[stat], y)
            rows.append(dict(trend_col=col, signal=f'val_s{s:02d}', stat=stat,
                             t_best_s=t_best, resolution=res, trend_cv=cv,
                             **sc, verdict=verdict(sc, res)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    best = (df.assign(ar=df['r'].abs()).sort_values('ar', ascending=False)
              .groupby('trend_col', sort=False).head(1).sort_values('trend_col'))
    with pd.option_context('display.width', 220, 'display.max_rows', 200):
        print(best[['trend_col', 'signal', 'stat', 't_best_s', 'n', 'r', 'mad', 'slope',
                    'icpt', 'resolution', 'trend_cv', 'verdict']].round(3).to_string(index=False))
    print(f'\nAll results: {OUT_CSV}')
    return df


def formula(row):
    return f'val at t={row.t_best_s:.2f} s' if row.stat == 'at_t' else f'{row.stat}(val)'


def apply_relations(df):
    """Write relations into features.json.

    computed_from            best 'accept' hypothesis per trend column
    computed_from_unverified best hypothesis for columns in WEAK (same sensor,
                             not exactly reproducible); WEAK always takes precedence
    """
    ranked = df.dropna(subset=['r']).assign(ar=lambda d: d['r'].abs())
    ranked = ranked.sort_values('ar', ascending=False)
    acc = ranked[(ranked['verdict'] == 'accept') & ~ranked['trend_col'].isin(WEAK)]
    acc = acc.groupby('trend_col').head(1).assign(rel='computed_from')
    weak = ranked[ranked['trend_col'].isin(WEAK)]
    weak = weak[weak.apply(lambda r: r['signal'] == f"val_s{WEAK[r['trend_col']]:02d}", axis=1)]
    weak = weak.groupby('trend_col').head(1).assign(rel='computed_from_unverified')
    acc = pd.concat([acc, weak], ignore_index=True)
    if acc.empty:
        print('No accepted hypotheses, features.json unchanged.')
        return
    shutil.copy2(META, META.with_suffix('.json.bak'))
    meta = json.loads(META.read_text(encoding='utf-8'))
    feats = meta['features']
    # remove relations previously written by this script (idempotent re-runs)
    for r in [r for r in meta.get('relations', []) if r.get('verified_by') == SCRIPT_ID]:
        for src in r['sources']:
            if r['feature'] in feats.get(src, {}).get('dependents', []):
                feats[src]['dependents'].remove(r['feature'])
            if src in feats.get(r['feature'], {}).get('depends_on', []):
                feats[r['feature']]['depends_on'].remove(src)
    meta['relations'] = [r for r in meta.get('relations', []) if r.get('verified_by') != SCRIPT_ID]

    now = datetime.now(timezone.utc).isoformat()
    for row in acc.itertuples():
        tgt, src = f'trend_data_export_test.{row.trend_col}', f'samples_export_test.{row.signal}'
        if tgt not in feats or src not in feats:
            print(f'  skip {tgt} <- {src}: key missing in features.json')
            continue
        rel = {
            'type': row.rel, 'feature': tgt, 'sources': [src], 'formula': formula(row),
            'evidence': {'pearson_r': round(row.r, 4), 'median_abs_diff': round(row.mad, 6),
                         'slope': round(row.slope, 4), 'intercept': round(row.icpt, 4),
                         'n': int(row.n)},
            'verified_by': SCRIPT_ID, 'verified_at': now}
        if row.rel == 'computed_from_unverified':
            rel['note'] = WEAK_NOTE
        meta['relations'].append(rel)
        if src not in feats[tgt].setdefault('depends_on', []):
            feats[tgt]['depends_on'].append(src)
        if tgt not in feats[src].setdefault('dependents', []):
            feats[src]['dependents'].append(tgt)
        print(f'  + {tgt} {row.rel} {src}  [{formula(row)}, r={row.r:.3f}]')
    meta['updated_at'] = now
    META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Updated {META} (backup: features.json.bak)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true', help='write accepted relations to features.json')
    args = ap.parse_args()
    results = run_checks()
    if args.apply:
        apply_relations(results)

