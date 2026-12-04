"""Descriptive Pearson pair consistency and affine-fit diagnostics."""

import itertools
import numpy as np
import pandas as pd
from .correlation import pearson


def pair_scores(strata, features, kind='pearson'):
    """All numeric pairs x strata; finite pairs only, constants/absence yield NaN.

    Pearson is descriptive linear association, including discrete/mixed pairs.
    Two finite rows suffice here for compatibility; such correlations are not
    evidence of a reliable relationship. No p-values or causal claims are made.
    """
    if kind != 'pearson':
        raise ValueError('Only Pearson pair scores are supported')
    pairs = list(itertools.combinations(features, 2))
    scores = pd.DataFrame(index=pd.Index([f'{a} | {b}' for a, b in pairs], name='pair'), dtype=float)
    for label, frame in strata.items():
        scores[f'{label} (n={len(frame)})'] = [
            pearson(frame[a], frame[b], min_pairs=2)[0] if a in frame and b in frame else np.nan
            for a, b in pairs]
    return scores


def rank_pairs(scores, threshold=0.9, top=40):
    """Keep pairs reaching threshold in some stratum; sort by the worst stratum.

    Worst = min |score| over valid strata; a Pearson sign flip sets it to 0.
    Empty (NaN) cells are ignored in the ranking and counted in n_valid.
    """
    strength = scores.abs()
    keep = strength.max(axis=1) >= threshold
    kept, strength = scores.loc[keep], strength.loc[keep]
    sign_flip = (kept.max(axis=1) > 0) & (kept.min(axis=1) < 0)
    summary = pd.DataFrame({'worst': strength.min(axis=1).mask(sign_flip, 0.0),
                            'n_valid': kept.notna().sum(axis=1), 'sign_flip': sign_flip})
    summary = summary.sort_values('worst', ascending=False, kind='stable').head(top)
    return kept.loc[summary.index], summary


def classify_cells(strata, features, eps=1e-6, min_unique=3, method='pearson'):
    """Classify every pair in every stratum; return (classes, r) pairs x strata.

    Classes: absent (feature not in block), constant (a feature has one value,
    r undefined), two-valued (|r| >= 1-eps but a feature has < min_unique values,
    i.e. co-switching), perfect (|r| >= 1-eps), partial (|r| < 1-eps).
    """
    if method not in ('pearson', 'spearman'):
        raise ValueError("method must be 'pearson' or 'spearman'")
    pairs = list(itertools.combinations(features, 2))
    index = pd.Index([f'{a} | {b}' for a, b in pairs], name='pair')
    classes, values = pd.DataFrame(index=index), pd.DataFrame(index=index, dtype=float)
    for label, frame in strata.items():
        cls, rs = [], []
        for a, b in pairs:
            if a not in frame or b not in frame:
                cls.append('absent'), rs.append(np.nan)
                continue
            sub = frame[[a, b]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            unique = min(sub[a].nunique(), sub[b].nunique())
            if unique <= 1:
                cls.append('constant'), rs.append(np.nan)
                continue
            r = (pearson(sub[a], sub[b], min_pairs=2)[0] if method == 'pearson'
                 else float(sub[a].corr(sub[b], method=method)))
            rs.append(r)
            if abs(r) >= 1 - eps:
                cls.append('perfect' if unique >= min_unique else 'two-valued')
            else:
                cls.append('partial')
        classes[label], values[label] = cls, rs
    return classes, values


def _fit(frame, a, b):
    sub = frame[[a, b]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    slope, intercept = np.polyfit(sub[a], sub[b], 1)
    # Least-squares round-off leaves ~1e-15 residues; snap them to exact zero.
    scale = max(float(sub[b].abs().max()), 1e-300)
    snap = (lambda x: 0.0 if abs(x) <= 1e-9 * scale else float(x))
    return snap(slope), snap(intercept)


def deterministic_pairs(strata, classes, rtol=1e-3):
    """Pairs perfect in EVERY stratum where they are defined (no partial/two-valued).

    Fit b = slope * a + intercept per stratum. Same formula when all slopes and
    intercepts agree within rtol (relative to the largest magnitude).
    """
    rows = []
    for pair, cells in classes.iterrows():
        defined = cells[~cells.isin(['absent', 'constant'])]
        if defined.empty or not (defined == 'perfect').all():
            continue
        a, b = pair.split(' | ')
        fits = {label: _fit(strata[label], a, b) for label in defined.index}
        slopes = np.array([f[0] for f in fits.values()])
        intercepts = np.array([f[1] for f in fits.values()])

        def same(x):
            return np.ptp(x) <= rtol * max(np.abs(x).max(), 1e-12)

        same_formula = same(slopes) and (same(intercepts) or np.abs(intercepts).max() < 1e-9)
        rows.append({'pair': pair, 'n_perfect': len(defined),
                     'n_constant_or_absent': int(len(cells) - len(defined)),
                     # One formula when shared by all strata, else one line per stratum.
                     'formula': (f'b={slopes[0]:.6g}*a{intercepts[0]:+.6g}' if same_formula
                                 else '\n'.join(f'{k}: b={s:.6g}*a{c:+.6g}'
                                                for k, (s, c) in fits.items())),
                     'verdict': ('same formula: keep one' if same_formula
                                 else 'stratum-specific coefficients')})
    # Column title names the formula variables: first feature is a, second is b.
    return (pd.DataFrame(rows, columns=['pair', 'n_perfect', 'n_constant_or_absent',
                                        'formula', 'verdict'])
            .set_index('pair').rename_axis('pair (a | b)'))


def partially_perfect(classes):
    """Pairs perfect in at least one stratum but not deterministic everywhere."""
    perfect = (classes == 'perfect').any(axis=1)
    defined = ~classes.isin(['absent', 'constant'])
    everywhere = ((classes == 'perfect') | ~defined).all(axis=1)
    keep = perfect & ~everywhere
    out = classes.loc[keep].copy()
    out['breaks_in'] = [', '.join(c for c in row.index if row[c] == 'partial') or '-'
                        for _, row in classes.loc[keep].iterrows()]
    return out


def constant_table(strata, features, target=None):
    """Features x strata: constant values or explicitly labelled varying cells.

    Only features constant in at least one stratum. Column headers carry n and
    the y=1 count, so between-stratum differences can be compared.
    """
    columns, cells = [], {}
    counts = dict.fromkeys(features, 0)
    for label, frame in strata.items():
        header = f'{label} (n={len(frame)}'
        if target is not None and target in frame:
            header += f', y=1: {int((frame[target] == 1).sum())}'
        columns.append(header + ')')
        for f in features:
            if f not in frame:
                cells.setdefault(f, []).append('absent')
                continue
            values = frame[f].replace([np.inf, -np.inf], np.nan).dropna().unique()
            if len(values) == 1:
                counts[f] += 1
                value = f'const={values[0]:.6g}'
            else:
                value = f'varying ({len(values)} unique)' if len(values) else 'no finite values'
            cells.setdefault(f, []).append(value)
    table = pd.DataFrame.from_dict(cells, orient='index', columns=columns)
    table = table.loc[[f for f in table.index if counts[f] > 0]]
    table['Constant strata [count]'] = [counts[f] for f in table.index]
    return table.sort_values('Constant strata [count]', ascending=False, kind='stable')


