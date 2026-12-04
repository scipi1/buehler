"""Verification plots: one light PNG per (feature, sample), one folder per feature.

Each plot zooms on the window where the feature lives and draws it on the
signal (shaded span, arrows, reference lines, value text).

Output: data/01_LMG/04_LMG_Data_Analysis/shot_feature_plots/<feature>/
        s<sample>_<day>_c<cycvar>_y<y>.png  + index.csv per feature

Usage
    python plot_shot_features.py --limit 10            # trial on 10 samples
    python plot_shot_features.py --features v_delay,p_n_osc
    python plot_shot_features.py --workers 6           # full run
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .shot_features import NAMES, FEATURES, REACH, SETTLE_BAND, V_STOP, shot_features
else:
    from shot_features import NAMES, FEATURES, REACH, SETTLE_BAND, V_STOP, shot_features

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'data' / '01_LMG' / '02_LMG_Extracted_Tables' / 'processed' / 'samples_export_test.npz'
OUT = ROOT / 'data' / '01_LMG' / '04_LMG_Data_Analysis' / 'shot_feature_plots'
FIGSIZE, DPI = (5.0, 3.5), 120  # ~600x420 px

# Okabe-Ito colorblind palette
C_SET, C_MEAS, C_HI, C_REF, C_P = '#E69F00', '#0072B2', '#009E73', '#555555', '#CC79A7'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
                     'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 8, 'lines.linewidth': 1.2})

_X = None  # per-worker copy of the curves (only the 8 needed columns)


def _init():
    global _X
    d = np.load(SRC, allow_pickle=True)
    _X = d['X'][:, :, 18:28]  # s10..s14 (t, val) pairs -> columns 0..9


def series(i, s):
    """(t_ms, val) of curve s in {10..14} for sample i, padding removed."""
    j = 2 * (s - 10)
    t, v = _X[i, :, j], _X[i, :, j + 1]
    m = ~np.isnan(t)
    return t[m].astype(float), v[m].astype(float)


def step_xy(t, v):
    """SET curves are stored at change points: draw them as steps."""
    return t, v


def fmt(x, unit):
    if not np.isfinite(x):
        return 'n/a'
    return f'{x:.3g}' if unit in ('', '-') else f'{x:.3g} {unit}'


def arrow(ax, x0, y0, x1, y1, text, color=C_HI, side='top'):
    """Double-headed arrow with a label at its middle."""
    if not all(np.isfinite([x0, y0, x1, y1])):
        return
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='<->', color=color, lw=1.2, shrinkA=0, shrinkB=0))
    va = 'bottom' if side == 'top' else 'top'
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, color=color, ha='center', va=va,
            fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.8))


def window(ax, t0, t1, *curves):
    """Set x-limits to [t0, t1] and y-limits to the data inside the window."""
    if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
        return
    ax.set_xlim(t0, t1)
    ys = [v[(t >= t0) & (t <= t1)] for t, v in curves]
    ys = np.concatenate([y for y in ys if y.size] or [np.array([0.0, 1.0])])
    lo, hi = float(np.min(ys)), float(np.max(ys))
    pad = 0.12 * (hi - lo if hi > lo else max(abs(hi), 1.0))
    ax.set_ylim(lo - pad, hi + pad)


def draw_v(ax, vs, vm=None):
    ax.step(*vs, where='post', color=C_SET, ls='--', label='v SET')
    if vm is not None:
        ax.plot(*vm, color=C_MEAS, label='v MEAS')
    ax.set_ylabel('v [m/s]')


def draw_p(ax, ps, pm=None):
    ax.step(*ps, where='post', color=C_SET, ls='--', label='p SET')
    if pm is not None:
        ax.plot(*pm, color=C_MEAS, label='p MEAS')
    ax.set_ylabel('p [bar]')


def hline(ax, y, text, color=C_REF):
    if np.isfinite(y):
        ax.axhline(y, color=color, ls=':', lw=0.9)
        ax.text(ax.get_xlim()[1], y, f' {text}', color=color, va='center', ha='left', fontsize=7,
                clip_on=False)


def vline(ax, x, color=C_REF):
    if np.isfinite(x):
        ax.axvline(x, color=color, ls=':', lw=0.9)


# ---------------------------------------------------------------------------
# One drawing function per feature: (ax, curves, f, a) -> None
#   c = dict(vs, vm, ps, pm), f = feature dict, a = aux dict (times in ms)
# ---------------------------------------------------------------------------
def p_vS_max(ax, c, f, a):
    draw_v(ax, c['vs'])
    window(ax, a['t_vmax'] - 60, a['t_vend'] + 20, c['vs'])
    hline(ax, f['vS_max'], 'vS_max', C_HI)
    ax.plot(a['t_vmax'], f['vS_max'], 'o', color=C_HI, ms=4)


def p_vS_max_hold(ax, c, f, a):
    draw_v(ax, c['vs'], c['vm'])
    window(ax, a['t_vmax'] - 20, a['t_vend'] + 20, c['vs'], c['vm'])
    ax.axvspan(a['t_vmax'], a['t_vend'], color=C_HI, alpha=0.2)
    arrow(ax, a['t_vmax'], f['vS_max'] * 0.6, a['t_vend'], f['vS_max'] * 0.6,
          fmt(f['vS_max_hold'], 'ms'))


def p_aS_max(ax, c, f, a):
    draw_v(ax, c['vs'])
    t0, t1 = a['acc_seg']
    window(ax, t0 - 40, a['t_vmax'] + 10, c['vs'])
    if np.isfinite(t0):
        ax.axvspan(t0, t1, color=C_HI, alpha=0.3)
        v0 = np.interp(t0, *c['vs'])
        tt = np.array([t0 - 10, t1 + 10])
        ax.plot(tt, v0 + f['aS_max'] * (tt - t0) / 1e3, color=C_HI, lw=1.2)
        ax.text(t1, v0, f'  {fmt(f["aS_max"], "m/s^2")}', color=C_HI, fontsize=8,
                fontweight='bold', va='top')


def _pset_view(ax, c, a):
    """Shared view for the pressure SET features."""
    draw_p(ax, c['ps'])
    t_end = a['t_pmax'] if np.isfinite(a['t_pmax']) else a['t_p1']
    window(ax, a['t_p1'] - 8, t_end + 8, c['ps'])


def p_pS_1(ax, c, f, a):
    _pset_view(ax, c, a)
    hline(ax, f['pS_1'], 'pS_1', C_HI)
    ax.plot(a['t_p1'], f['pS_1'], 'o', color=C_HI, ms=4)


def p_pS_max(ax, c, f, a):
    _pset_view(ax, c, a)
    hline(ax, f['pS_max'], 'pS_max', C_HI)
    ax.plot(a['t_pmax'], f['pS_max'], 'o', color=C_HI, ms=4)


def p_pS_1_hold(ax, c, f, a):
    _pset_view(ax, c, a)
    if np.isfinite(a['t_ramp']):
        ax.axvspan(a['t_p1'], a['t_ramp'], color=C_HI, alpha=0.25)
        arrow(ax, a['t_p1'], f['pS_1'] * 0.5, a['t_ramp'], f['pS_1'] * 0.5, fmt(f['pS_1_hold'], 'ms'))


def p_pS_ramp_time(ax, c, f, a):
    _pset_view(ax, c, a)
    if np.isfinite(a['t_ramp']):
        ax.axvspan(a['t_ramp'], a['t_pmax'], color=C_HI, alpha=0.25)
        arrow(ax, a['t_ramp'], f['pS_max'] * 0.3, a['t_pmax'], f['pS_max'] * 0.3,
              fmt(f['pS_ramp_time'], 'ms'))


def p_dt_vmax_to_p1(ax, c, f, a):
    draw_v(ax, c['vs'])
    ax2 = ax.twinx()
    ax2.step(*c['ps'], where='post', color=C_P, ls='--', label='p SET')
    ax2.set_ylabel('p [bar]', color=C_P)
    t0, t1 = a['t_vmax'] - 10, a['t_p1'] + 20
    window(ax, t0, t1, c['vs'])
    window(ax2, t0, t1, c['ps'])
    vline(ax, a['t_vmax'], C_SET)
    vline(ax, a['t_p1'], C_P)
    arrow(ax, a['t_vmax'], f['vS_max'] * 0.5, a['t_p1'], f['vS_max'] * 0.5,
          fmt(f['dt_vmax_to_p1'], 'ms'))
    ax2.legend(loc='lower right')


def p_v_delay(ax, c, f, a):
    draw_v(ax, c['vs'], c['vm'])
    ts = [a['t_v90_set'], a['t_v90_meas']]
    window(ax, np.nanmin(ts) - 15, np.nanmax(ts) + 15, c['vs'], c['vm'])
    y = REACH * f['vS_max']
    hline(ax, y, '90%')
    ax.plot(ts, [y, y], 'o', color=C_HI, ms=3)
    arrow(ax, ts[0], y * 1.04, ts[1], y * 1.04, fmt(f['v_delay'], 'ms'))


def p_v_overshoot(ax, c, f, a):
    draw_v(ax, c['vs'], c['vm'])
    window(ax, a['t_vmax'] - 10, a['t_vend'] + 5, c['vs'], c['vm'])
    hline(ax, f['vS_max'], 'vS_max')
    arrow(ax, a['t_vpeak'], f['vS_max'], a['t_vpeak'], f['vS_max'] + f['v_overshoot'],
          fmt(f['v_overshoot'], 'm/s'))



def p_v_rms_hold(ax, c, f, a):
    draw_v(ax, c['vs'], c['vm'])
    window(ax, a['t_vmax'] - 5, a['t_vend'] + 5, c['vs'], c['vm'])
    t, v = c['vm']
    m = (t >= a['t_vmax']) & (t <= a['t_vend'])
    ax.fill_between(t[m], v[m], f['vS_max'], color=C_HI, alpha=0.35, lw=0)
    ax.text(0.03, 0.08, f'RMS = {fmt(f["v_rms_hold"], "m/s")}', transform=ax.transAxes,
            color=C_HI, fontweight='bold', fontsize=8)


def p_v_decel_time(ax, c, f, a):
    draw_v(ax, c['vs'], c['vm'])
    t1 = a['t_vstop'] if np.isfinite(a['t_vstop']) else a['t_vend']
    window(ax, a['t_vend'] - 10, t1 + 20, c['vm'])
    hline(ax, V_STOP * f['vS_max'], '5%')
    vline(ax, a['t_vend'])
    arrow(ax, a['t_vend'], f['vS_max'] * 0.5, a['t_vstop'], f['vS_max'] * 0.5,
          fmt(f['v_decel_time'], 'ms'))


def p_p1_delay(ax, c, f, a):
    draw_p(ax, c['ps'], c['pm'])
    t1 = a['t_p1_90'] if np.isfinite(a['t_p1_90']) else a['t_p1']
    window(ax, a['t_p1'] - 5, t1 + 15, c['ps'], c['pm'])
    y = REACH * f['pS_1']
    hline(ax, y, '90% pS_1')
    vline(ax, a['t_p1'])
    arrow(ax, a['t_p1'], y, a['t_p1_90'], y, fmt(f['p1_delay'], 'ms'))


def p_p1_max_err(ax, c, f, a):
    draw_p(ax, c['ps'], c['pm'])
    t1 = a['t_ramp'] if np.isfinite(a['t_ramp']) else a['t_p1'] + 16
    window(ax, a['t_p1'] - 5, t1 + 5, c['ps'], c['pm'])
    ax.axvspan(a['t_p1'], t1, color=C_HI, alpha=0.15)
    if np.isfinite(a['t_p1_err']):
        pv = np.interp(a['t_p1_err'], *c['pm'])
        arrow(ax, a['t_p1_err'], f['pS_1'], a['t_p1_err'], pv, fmt(f['p1_max_err'], 'bar'))


def p_pmax_delay(ax, c, f, a):
    draw_p(ax, c['ps'], c['pm'])
    t1 = a['t_pmax_90'] if np.isfinite(a['t_pmax_90']) else a['t_pmax']
    window(ax, a['t_pmax'] - 5, t1 + 15, c['ps'], c['pm'])
    y = REACH * f['pS_max']
    hline(ax, y, '90% pS_max')
    vline(ax, a['t_pmax'])
    arrow(ax, a['t_pmax'], y, a['t_pmax_90'], y, fmt(f['pmax_delay'], 'ms'))


def p_p_overshoot(ax, c, f, a):
    draw_p(ax, c['ps'], c['pm'])
    window(ax, a['t_pmax'] - 5, a['t_ppeak'] + 30, c['ps'], c['pm'])
    hline(ax, f['pS_max'], 'pS_max')
    arrow(ax, a['t_ppeak'], f['pS_max'], a['t_ppeak'], f['pS_max'] + f['p_overshoot'],
          fmt(f['p_overshoot'], 'bar'))


def _settle_view(ax, c, f, a, extra):
    draw_p(ax, c['ps'], c['pm'])
    t1 = a['t_settled'] if np.isfinite(a['t_settled']) else a['t_pmax'] + 300
    window(ax, a['t_pmax'] - 5, t1 + extra, c['ps'], c['pm'])
    b = SETTLE_BAND * f['pS_max']
    ax.axhspan(f['pS_max'] - b, f['pS_max'] + b, color=C_HI, alpha=0.15, lw=0)


def p_p_settle_time(ax, c, f, a):
    _settle_view(ax, c, f, a, 100)
    vline(ax, a['t_pmax'])
    vline(ax, a['t_settled'], C_HI)
    arrow(ax, a['t_pmax'], f['pS_max'] * 0.6, a['t_settled'], f['pS_max'] * 0.6,
          fmt(f['p_settle_time'], 'ms'))


def p_p_n_osc(ax, c, f, a):
    _settle_view(ax, c, f, a, 30)
    hline(ax, f['pS_max'], 'pS_max')
    tc = np.asarray(a['t_cross'])
    if tc.size:
        ax.plot(tc, np.full(tc.size, f['pS_max']), 'o', mfc='#D55E00', mec='white',
                mew=0.6, ms=5, zorder=5)
    ax.text(0.03, 0.08, f'crossings = {fmt(f["p_n_osc"], "")}', transform=ax.transAxes,
            color=C_HI, fontweight='bold', fontsize=8)


def p_p_rms_settled(ax, c, f, a):
    draw_p(ax, c['ps'], c['pm'])
    t0 = a['t_settled']
    if np.isfinite(t0):
        window(ax, t0 - 20, t0 + 200, c['pm'])
        t, p = c['pm']
        m = (t >= t0) & (t <= min(a['t_pmax'] + 1000.0, t[-1]))
        ax.fill_between(t[m], p[m], f['pS_max'], color=C_HI, alpha=0.35, lw=0)
        vline(ax, t0, C_HI)
    ax.text(0.03, 0.08, f'RMS = {fmt(f["p_rms_settled"], "bar")}', transform=ax.transAxes,
            color=C_HI, fontweight='bold', fontsize=8)


PLOTTERS = {k: globals()[f'p_{k}'] for k in NAMES}



# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def fname(i, meta):
    day, cyc, y = meta
    return f's{i:04d}_{day}_c{cyc}_y{y}.png'


def render_sample(args):
    """Render all requested features for one sample; returns index rows."""
    i, meta, feats, overwrite = args
    c = dict(vs=series(i, 14), vm=series(i, 13), ps=series(i, 10), pm=series(i, 11))
    f, a = shot_features(c['vs'], c['vm'], c['ps'], c['pm'], return_aux=True)
    rows = []
    for k in feats:
        path = OUT / k / fname(i, meta)
        rows.append((k, i, f[k], *meta, path.name))
        if path.exists() and not overwrite:
            continue
        fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
        try:
            PLOTTERS[k](ax, c, f, a)
            ax.set_xlabel('t [ms]')
            ax.set_title(f'{k} = {fmt(f[k], FEATURES[k][0])}  |  s{i:04d} y={meta[2]}')
            ax.legend(loc='best', frameon=True, framealpha=0.8, edgecolor='none')
            ax.grid(alpha=0.3, lw=0.5)
        except Exception as e:  # keep going; failure is visible in the plot
            ax.text(0.5, 0.5, f'plot error: {e}', transform=ax.transAxes, ha='center',
                    color='red', fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None, help='first N samples only (trial)')
    ap.add_argument('--samples', type=str, default=None, help='comma-separated sample indices')
    ap.add_argument('--features', type=str, default=None, help='comma-separated feature names')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--overwrite', action='store_true', help='re-render existing PNGs')
    args = ap.parse_args()

    feats = args.features.split(',') if args.features else NAMES
    unknown = set(feats) - set(NAMES)
    if unknown:
        raise SystemExit(f'Unknown features: {sorted(unknown)}')
    d = np.load(SRC, allow_pickle=True)
    day, cyc, y = d['day'], d['cycvar'], d['y']
    n = len(day)
    if args.samples:
        idx = [int(s) for s in args.samples.split(',')]
    else:
        idx = list(range(n if args.limit is None else min(args.limit, n)))
    for k in feats:
        (OUT / k).mkdir(parents=True, exist_ok=True)

    jobs = [(i, (str(day[i]), int(cyc[i]), int(y[i])), feats, args.overwrite) for i in idx]
    t0 = time.time()
    rows = []
    with Pool(args.workers, initializer=_init) as pool:
        for r in pool.imap_unordered(render_sample, jobs, chunksize=4):
            rows.extend(r)
    dt = time.time() - t0

    df = pd.DataFrame(rows, columns=['feature', 'sample', 'value', 'day', 'cycvar', 'y', 'file'])
    for k, g in df.groupby('feature'):  # merge with existing index (resume-safe)
        p = OUT / k / 'index.csv'
        if p.exists():
            g = pd.concat([pd.read_csv(p), g]).drop_duplicates('sample', keep='last')
        g.drop(columns='feature').sort_values('sample').to_csv(p, index=False)
    n_png = len(idx) * len(feats)
    print(f'{len(idx)} samples x {len(feats)} features = {n_png} plots in {dt:.1f} s '
          f'({dt / max(n_png, 1) * 1e3:.1f} ms/plot, {args.workers} workers) -> {OUT}')


if __name__ == '__main__':
    main()

