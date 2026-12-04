"""Diagnostics and overlapping complete-case candidates for table exploration."""

import itertools

import numpy as np
import pandas as pd


CONTEXT = ('day', 'cycvar', 'timestamp', 'y')


def numeric_features(frame):
    """Exclude identifiers and targets from numeric measurements."""
    return frame.select_dtypes('number').drop(columns=list(CONTEXT), errors='ignore')


def diagnose(frame, missing_fraction=0.10, constant_rtol=0.005,
             zero_fraction=0.05, min_zero_count=10, zero_gap_ratio=0.10,
             max_discrete=15, discrete_features=(), continuous_features=(),
             absolute_tolerances=None):
    """Return feature metrics and only the four requested diagnostic cases.

    Approximate constancy uses full finite range / absolute finite median.
    Zero separation uses the nonzero minimum / nonzero median; every nonzero
    value must be positive. Neither test establishes physical causation.
    """
    features = numeric_features(frame)
    discrete_features, continuous_features = set(discrete_features), set(continuous_features)
    absolute_tolerances = absolute_tolerances or {}
    if discrete_features & continuous_features:
        raise ValueError('A feature cannot be both discrete and continuous')
    unknown = (discrete_features | continuous_features | set(absolute_tolerances)) - set(features)
    if unknown:
        raise ValueError(f'Unknown measurement features: {sorted(unknown)}')
    if not all(0 <= x <= 1 for x in (missing_fraction, constant_rtol, zero_fraction, zero_gap_ratio)):
        raise ValueError('Fraction thresholds must be between zero and one')
    if min_zero_count < 1 or any(v < 0 or not np.isfinite(v) for v in absolute_tolerances.values()):
        raise ValueError('Counts must be positive and absolute tolerances finite and nonnegative')
    summaries, flags = [], []
    for feature, series in features.items():
        finite = series.replace([np.inf, -np.inf], np.nan).dropna()
        unique = finite.nunique()
        n_missing = int(series.isna().sum())
        n_infinite = int(series.isin([np.inf, -np.inf]).sum())
        missing = n_missing / len(series) if len(series) else np.nan
        median = float(finite.median()) if len(finite) else np.nan
        span = float(finite.max() - finite.min()) if len(finite) else np.nan
        relative_span = span / abs(median) if median != 0 and np.isfinite(median) else np.nan
        tolerance = max(constant_rtol * abs(median), absolute_tolerances.get(feature, 0))
        near_constant = bool(unique > 1 and span <= tolerance)
        discrete = feature in discrete_features or (
            feature not in continuous_features and 1 < unique <= max_discrete)
        zeros = int((finite == 0).sum())
        zero_mass = zeros / len(finite) if len(finite) else np.nan
        nonzero = finite[finite != 0]
        gap = (float(nonzero.min() / nonzero.median())
               if len(nonzero) and (nonzero > 0).all() else np.nan)
        zero_off = bool(not discrete and zeros >= min_zero_count
                        and zero_mass >= zero_fraction and gap >= zero_gap_ratio)
        reasons = []

        def flag(case, reason):
            reasons.append(reason)
            flags.append(dict(feature=feature, case=case, reason=reason))

        if missing > missing_fraction:
            flag('excessive_missing',
                 f'{n_missing}/{len(series)} missing ({missing:.1%}) > {missing_fraction:.1%}; '
                 f'infinite: {n_infinite}')
        if zero_off:
            flag('possible_machine_off_zero',
                 f'Zeros: {zeros}/{len(finite)} ({zero_mass:.1%}); '
                 f'nonzero min/median: {nonzero.min():.5g}/{nonzero.median():.5g}; '
                 f'gap: {gap:.1%} >= {zero_gap_ratio:.1%}')
        if unique == 1:
            flag('constant', f'Unique: 1; value: {median:.6g}; finite rows: {len(finite)}')
        elif near_constant:
            flag('approximately_constant',
                 f'Unique: {unique}; range: {span:.6g}; median: {median:.6g}; '
                 f'relative range: {relative_span:.3%}; limit: {tolerance:.6g}')
        summaries.append(dict(
            feature=feature, n_finite=len(finite), n_unique=unique,
            missing_fraction=missing, n_infinite=n_infinite,
            invalid_fraction=(n_missing + n_infinite) / len(series) if len(series) else np.nan,
            constant=unique == 1, all_invalid=unique == 0, near_constant=near_constant,
            discrete=discrete, median=median, full_range=span, relative_range=relative_span,
            zero_fraction=zero_mass, zero_gap_ratio=gap, reason='; '.join(reasons),
        ))
    summary = pd.DataFrame(summaries, columns=[
        'feature', 'n_finite', 'n_unique', 'missing_fraction', 'n_infinite',
        'invalid_fraction', 'constant', 'all_invalid', 'near_constant', 'discrete',
        'median', 'full_range', 'relative_range', 'zero_fraction', 'zero_gap_ratio', 'reason',
    ]).set_index('feature')
    return summary, pd.DataFrame(flags, columns=['feature', 'case', 'reason'])


def invalid_mask(frame, invalid_values=None, valid_ranges=None, exclude=()):
    """Build invalidity using exact values and inclusive optional bounds."""
    features = numeric_features(frame)
    invalid_values = invalid_values or {}
    valid_ranges = valid_ranges or {}
    unknown = (set(invalid_values) | set(valid_ranges) | set(exclude)) - set(features)
    if unknown:
        raise ValueError(f'Unknown measurement features: {sorted(unknown)}')
    features = features.drop(columns=list(exclude))
    mask = features.isna() | features.isin([np.inf, -np.inf])
    for feature in features:
        mask[feature] |= features[feature].isin(invalid_values.get(feature, []))
        if feature in valid_ranges:
            low, high = valid_ranges[feature]
            if low is not None and high is not None and low > high:
                raise ValueError(f'Reversed bounds for {feature}')
            if low is not None:
                mask[feature] |= features[feature] < low
            if high is not None:
                mask[feature] |= features[feature] > high
    return mask.astype(bool)


def propose_blocks(mask, max_candidates=512):
    """Return overlapping candidates, exhaustively only for small search spaces.

    Large spaces use no drops, all affected features, single-feature drops,
    frequent row patterns, and cumulative drops by invalid frequency. Every
    candidate includes ALL rows valid for its retained features. The cap bounds
    proposal count; no claim of global optimality is made for bounded searches.
    """
    if max_candidates < 2:
        raise ValueError('max_candidates must be at least 2')
    columns = list(mask.columns)
    affected = [c for c in columns if mask[c].any()]
    exhaustive = 2 ** len(affected) <= max_candidates
    drops = []
    seen = set()

    def add(values):
        values = frozenset(values)
        if values not in seen and len(drops) < max_candidates:
            seen.add(values)
            drops.append(values)

    if exhaustive:
        for size in range(len(affected) + 1):
            for subset in itertools.combinations(affected, size):
                add(subset)
    else:
        add(())
        add(affected)
        ordered = mask[affected].sum().sort_values(ascending=False, kind='stable').index
        # Interleave broad tradeoffs with individual-feature alternatives.
        for i, feature in enumerate(ordered):
            add([feature])
            add(ordered[:i + 1])
        patterns = mask[affected].value_counts(sort=True)
        for pattern in patterns.index:
            add(c for c, invalid in zip(affected, pattern) if invalid)
            if len(drops) >= max_candidates:
                break
    records = []
    for dropped in drops:
        retained = [c for c in columns if c not in dropped]
        if not retained:
            continue
        positions = np.flatnonzero(~mask[retained].any(axis=1).to_numpy())
        if not len(positions):
            continue
        records.append(dict(rows=len(positions), features=len(retained),
                            row_fraction=len(positions) / len(mask),
                            dropped=[c for c in columns if c in dropped],
                            retained=retained, positions=positions))
    # Only actual feature supersets can dominate; equal counts are not enough.
    pareto = [r for r in records
              if not any(o['rows'] >= r['rows'] and set(o['retained']) > set(r['retained'])
                         for o in records)]
    # Natural IDs B1..Bn over reported blocks only: most features, then most rows.
    pareto.sort(key=lambda r: (-r['features'], -r['rows']))
    blocks, rows = {}, []
    for i, r in enumerate(pareto, 1):
        key = f'B{i}'
        blocks[key] = dict(features=r['retained'], positions=r['positions'])
        rows.append(dict(block=key, dominated=False,
                         **{k: v for k, v in r.items() if k != 'positions'}))
    proposals = pd.DataFrame(rows, columns=[
        'block', 'rows', 'features', 'row_fraction', 'dropped', 'retained', 'dominated',
    ]).set_index('block')
    proposals.attrs['search'] = 'exhaustive' if exhaustive else 'bounded heuristic'
    proposals.attrs['n_dominated'] = len(records) - len(pareto)
    return proposals, blocks


def select_block(frame, block):
    """Preserve identifiers and original row index without joining tables."""
    columns = block['features'] + [c for c in CONTEXT if c in frame]
    return frame.iloc[block['positions']][columns].copy()


def block_report(name, mask, proposals, invalid_values=None, blocks=None, target=None):
    """Describe non-dominated blocks as n x p with their validity conditions.

    Conditions list only features having invalid cells; others are always valid.
    With blocks and a 0/1 target, also count target=1 rows per block.
    """
    invalid_values = invalid_values or {}
    affected = [c for c in mask if mask[c].any()]
    rows = []
    for key, row in proposals.loc[~proposals.dominated.astype(bool)].iterrows():
        valid_on = []
        for feature in affected:
            if feature in row.retained:
                values = invalid_values.get(feature)
                rule = ('finite, != ' + ', '.join(f'{v:g}' for v in values)) if values else 'finite'
                valid_on.append(f'{feature} ({rule})')
        rows.append({'Table': name, 'Block': key, 'Size (n x p)': f'{row.rows} x {row.features}',
                     'n': row.rows, 'p': row.features,
                     'Rows [%]': round(100 * row.row_fraction, 1),
                     'y=1': (int((target.iloc[blocks[key]['positions']] == 1).sum())
                             if target is not None else pd.NA),
                     'Valid on': '; '.join(valid_on) or '-',
                     'Dropped for this block': ', '.join(row.dropped) or '-'})
    columns = ['Table', 'Block', 'Size (n x p)', 'n', 'p', 'Rows [%]', 'y=1', 'Valid on',
               'Dropped for this block']
    return pd.DataFrame(rows, columns=columns).sort_values(
        ['p', 'n'], ascending=False, ignore_index=True)