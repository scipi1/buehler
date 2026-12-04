"""Reversible per-stratum feature adjustment and marginal Pearson dependence."""

import numpy as np
import pandas as pd

from src.tab_ds.explore.table_blocks import numeric_features
from src.lib.stat_test import pearson


def marginal_pearson(strata, excluded=(), target='y'):
    """Return adjusted frames, removal audit, Pearson matrix and cell status.

    Exclude requested features globally and exact finite constants locally.
    Targets and identifiers are preserved. Correlations use finite complete pairs;
    fewer than three pairs, a constant feature/target, or an absent target are
    undefined. No significance or causal interpretation is implied.
    """
    excluded = set(excluded)
    adjusted, audit, results, states = {}, [], {}, {}
    for label, frame in strata.items():
        measurements = numeric_features(frame).drop(columns=[target], errors='ignore')
        features = measurements.drop(columns=list(excluded), errors='ignore')
        finite = features.replace([np.inf, -np.inf], np.nan)
        constants = finite.columns[finite.nunique() == 1].tolist()
        empty = finite.columns[finite.nunique() == 0].tolist()
        dropped = [f for f in measurements if f in excluded]
        adjusted[label] = frame.drop(columns=dropped + constants + empty).copy()
        positives = int((frame[target] == 1).sum()) if target in frame else None
        header = f'{label} (n={len(frame)}, y=1: {positives if positives is not None else "n/a"})'
        audit.append(dict(stratum=label, n=len(frame), p_before=len(measurements),
                          p_after=len(features.columns) - len(constants) - len(empty),
                          globally_excluded=', '.join(dropped) or '-',
                          constant=', '.join(constants) or '-',
                          no_finite_values=', '.join(empty) or '-'))
        results[header], states[header] = {}, {}
        for feature in features:
            value, status = np.nan, 'ok'
            if feature in constants:
                status = 'constant feature'
            elif feature in empty:
                status = 'no finite feature values'
            elif target not in frame:
                status = 'target absent'
            else:
                pair = frame[[feature, target]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(pair) < 3:
                    status = 'fewer than 3 complete rows'
                elif pair[target].nunique() < 2:
                    status = 'constant target'
                elif pair[feature].nunique() < 2:
                    status = 'constant feature on complete rows'
                else:
                    value, _, _ = pearson(pair[feature], pair[target], min_pairs=3)
                    if not np.isfinite(value):
                        status = 'numerically undefined'
            results[header][feature], states[header][feature] = value, status
    scores = pd.DataFrame(results, dtype=float).rename_axis('feature')
    status = pd.DataFrame(states).reindex_like(scores).fillna('feature absent')
    # Rank full-coverage features first, then strongest worst-stratum magnitude.
    # A sign reversal gets zero consistency strength. Undefined is not evidence.
    ranking = pd.DataFrame({'coverage': scores.notna().sum(axis=1),
                            'worst': scores.abs().min(axis=1)})
    flips = (scores.min(axis=1) < 0) & (scores.max(axis=1) > 0)
    ranking.loc[flips, 'worst'] = 0
    order = ranking.sort_values(['coverage', 'worst'], ascending=False, kind='stable').index
    return adjusted, pd.DataFrame(audit), scores.loc[order], status.loc[order]


