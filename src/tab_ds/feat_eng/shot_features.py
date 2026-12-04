"""Shot features from the SET/MEAS pairs of piston velocity and metal pressure.

Signals (1-based curve index in samples_export_test.npz):
    val_s14  velocity SET  [m/s]     val_s13  velocity MEAS [m/s]
    val_s10  pressure SET  [bar]     val_s11  pressure MEAS [bar]

Conventions
- All times are in ms, relative to the first sample of the cycle.
- SET curves are stored at change points, so a SET value holds until the
  next stored point.
- Velocity: nothing after the vS_max hold is a SET feature (controller hands
  over to pressure control).
- Pressure: nothing before the first SET step is considered (controller off).
- Features that cannot be computed are NaN.
"""
import numpy as np

SETTLE_BAND = 0.02   # settling band, fraction of the setpoint
REACH = 0.90         # "reached" threshold, fraction of the setpoint
V_STOP = 0.05        # velocity considered stopped, fraction of vS_max
MIN_EXCURSION = 1.0  # [ms] shorter excursions out of the band are ignored
SETTLE_WINDOW = 1000.0  # [ms] settling search window after the setpoint is reached
EPS = 1e-6

# name -> (unit, description, source curves)
FEATURES = {
    'vS_max':         ('m/s',    'Maximum velocity SET.', ['val_s14']),
    'vS_max_hold':    ('ms',     'Time the velocity SET is held at vS_max.', ['val_s14']),
    'aS_max':         ('m/s^2',  'Maximum acceleration of the velocity SET before vS_max.', ['val_s14']),
    'pS_1':           ('bar',    'First pressure SET step.', ['val_s10']),
    'pS_1_hold':      ('ms',     'Hold time of the first pressure SET step.', ['val_s10']),
    'pS_max':         ('bar',    'Final pressure SET.', ['val_s10']),
    'pS_ramp_time':   ('ms',     'Cumulative hold time of the small pressure SET steps until pS_max.', ['val_s10']),
    'dt_vmax_to_p1':  ('ms',     'Time from the first vS_max to the first pressure SET step.', ['val_s14', 'val_s10']),
    'v_delay':        ('ms',     'Delay of velocity MEAS vs SET in reaching 90% of vS_max.', ['val_s13', 'val_s14']),
    'v_overshoot':    ('m/s',    'Maximum velocity MEAS minus vS_max.', ['val_s13', 'val_s14']),
    'v_rms_hold':     ('m/s',    'RMS of velocity MEAS - vS_max over the whole vS_max hold.', ['val_s13', 'val_s14']),
    'v_decel_time':   ('ms',     'Time from the end of the vS_max hold until velocity MEAS < 5% of vS_max.', ['val_s13', 'val_s14']),
    'p1_delay':       ('ms',     'Time from the first pressure SET step until pressure MEAS reaches 90% of pS_1.', ['val_s11', 'val_s10']),
    'p1_max_err':     ('bar',    'Maximum absolute pressure error during the first SET step hold.', ['val_s11', 'val_s10']),
    'pmax_delay':     ('ms',     'Time from the SET reaching pS_max until pressure MEAS reaches 90% of pS_max.', ['val_s11', 'val_s10']),
    'p_overshoot':    ('bar',    'Maximum pressure MEAS minus pS_max.', ['val_s11', 'val_s10']),
    'p_settle_time':  ('ms',     'Time after the SET reaches pS_max until pressure MEAS stays within +-2% of pS_max (excursions < 1 ms ignored, search window 1 s).', ['val_s11', 'val_s10']),
    'p_n_osc':        ('-',      'Number of crossings of pS_max by pressure MEAS between first reaching it and settling.', ['val_s11', 'val_s10']),
    'p_rms_settled':  ('bar',    'RMS of pressure MEAS - pS_max after settling.', ['val_s11', 'val_s10']),
}
NAMES = list(FEATURES)


def first_cross(t, v, thr, t_from=-np.inf):
    """First time >= t_from where v >= thr (linear interpolation), else NaN."""
    m = t >= t_from
    t, v = t[m], v[m]
    k = np.flatnonzero(v >= thr)
    if len(k) == 0:
        return np.nan
    k = k[0]
    if k == 0 or v[k] == v[k - 1]:
        return t[k]
    return t[k - 1] + (thr - v[k - 1]) * (t[k] - t[k - 1]) / (v[k] - v[k - 1])


def rms(t, v, ref, t0, t1):
    """RMS of v - ref over [t0, t1]."""
    m = (t >= t0) & (t <= t1)
    return float(np.sqrt(np.mean((v[m] - ref) ** 2))) if m.any() else np.nan


def settle(t, v, ref, t0, t1):
    """Settling time after t0 into ref +-band within [t0, t1], and RMS after it.

    Excursions out of the band shorter than MIN_EXCURSION are ignored.
    Returns (settle_time, rms); NaN if the signal is outside at the window end.
    """
    m = (t >= t0) & (t <= t1)
    tt, err = t[m], v[m] - ref
    if len(tt) < 2:
        return np.nan, np.nan
    out = np.abs(err) > SETTLE_BAND * abs(ref)
    if out[-1]:
        return np.nan, np.nan
    # runs of consecutive out-of-band samples; keep only the long ones
    edges = np.diff(np.r_[0, out.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    long_runs = [e for s, e in zip(starts, ends) if tt[e] - tt[s] >= MIN_EXCURSION]
    ks = long_runs[-1] + 1 if long_runs else 0
    return tt[ks] - t0, float(np.sqrt(np.mean(err[ks:] ** 2)))


def velocity_set(t, v):
    """Velocity SET features and key times (t_vmax, t_vmax_end)."""
    out = dict(vS_max=np.nan, vS_max_hold=np.nan, aS_max=np.nan, _acc_seg=(np.nan, np.nan))
    if len(v) < 3:
        return out, np.nan, np.nan
    vmax = v.max()
    k0 = int(np.argmax(v >= vmax - EPS))          # first point at vS_max
    k1 = k0
    while k1 + 1 < len(v) and v[k1 + 1] >= vmax - EPS:
        k1 += 1
    t_end = t[k1 + 1] if k1 + 1 < len(t) else t[k1]  # SET holds until next point
    dt, dv = np.diff(t[:k0 + 1]), np.diff(v[:k0 + 1])
    with np.errstate(divide='ignore', invalid='ignore'):
        acc = np.where(dt > 0, dv / (dt / 1e3), np.nan)
    ka = int(np.nanargmax(acc)) if np.isfinite(acc).any() else None
    out.update(vS_max=float(vmax), vS_max_hold=float(t_end - t[k0]),
               aS_max=float(acc[ka]) if ka is not None else np.nan)
    # aux: segment of maximum acceleration (for plotting)
    out['_acc_seg'] = (float(t[ka]), float(t[ka + 1])) if ka is not None else (np.nan, np.nan)
    return out, float(t[k0]), float(t_end)


def pressure_set(t, v):
    """Pressure SET features and key times (t_p1, t_pmax)."""
    out = dict(pS_1=np.nan, pS_1_hold=np.nan, pS_max=np.nan, pS_ramp_time=np.nan, _t_ramp=np.nan)
    pos = np.flatnonzero(v > EPS)
    if len(pos) == 0:
        return out, np.nan, np.nan
    k1 = pos[0]
    t_p1, p1, pmax = t[k1], v[k1], v.max()
    kmax = int(np.argmax(v >= pmax - EPS))
    # first change after the first step = start of the small-step ramp
    kc = next((k for k in range(k1 + 1, len(v)) if abs(v[k] - p1) > EPS), None)
    out.update(pS_1=float(p1), pS_max=float(pmax))
    if kc is None or kmax <= k1:              # single step: no ramp
        return out, float(t_p1), float(t[kmax])
    out.update(pS_1_hold=float(t[kc] - t_p1), pS_ramp_time=float(t[kmax] - t[kc]),
               _t_ramp=float(t[kc]))
    return out, float(t_p1), float(t[kmax])


def shot_features(vs, vm, ps, pm, return_aux=False):
    """All shot features for one cycle.

    vs, vm, ps, pm: (t_ms, val) tuples for velocity SET/MEAS, pressure SET/MEAS.
    Returns a dict keyed by NAMES; with return_aux=True also a dict of the
    intermediate times/values used (for plotting / verification).
    """
    f = dict.fromkeys(NAMES, np.nan)
    vset, t_vmax, t_vend = velocity_set(*vs)
    pset, t_p1, t_pmax = pressure_set(*ps)
    aux = dict(t_vmax=t_vmax, t_vend=t_vend, t_p1=t_p1, t_pmax=t_pmax,
               acc_seg=vset.pop('_acc_seg'), t_ramp=pset.pop('_t_ramp'),
               t_v90_set=np.nan, t_v90_meas=np.nan, t_vpeak=np.nan, t_vstop=np.nan,
               t_p1_90=np.nan, t_p1_err=np.nan, t_pmax_90=np.nan, t_ppeak=np.nan,
               t_reach=np.nan, t_settled=np.nan, t_cross=np.array([]))
    f.update(vset)
    f.update(pset)
    f['dt_vmax_to_p1'] = t_p1 - t_vmax

    # velocity MEAS vs SET
    tm, v = vm
    vmax = f['vS_max']
    if np.isfinite(vmax) and len(v) > 1:
        thr = REACH * vmax
        aux['t_v90_meas'], aux['t_v90_set'] = first_cross(tm, v, thr), first_cross(vs[0], vs[1], thr)
        f['v_delay'] = aux['t_v90_meas'] - aux['t_v90_set']
        f['v_overshoot'] = float(np.max(v) - vmax)
        aux['t_vpeak'] = float(tm[np.argmax(v)])
        f['v_rms_hold'] = rms(tm, v, vmax, t_vmax, t_vend)
        m = tm >= t_vend
        k = np.flatnonzero(v[m] < V_STOP * vmax)
        if len(k):
            aux['t_vstop'] = float(tm[m][k[0]])
            f['v_decel_time'] = aux['t_vstop'] - t_vend

    # pressure MEAS vs SET (ignore everything before the first SET step)
    tm, p = pm
    p1, pmax = f['pS_1'], f['pS_max']
    if np.isfinite(t_p1) and len(p) > 1:
        aux['t_p1_90'] = first_cross(tm, p, REACH * p1, t_p1)
        f['p1_delay'] = aux['t_p1_90'] - t_p1
        if np.isfinite(f['pS_1_hold']):
            m = (tm >= t_p1) & (tm < t_p1 + f['pS_1_hold'])
            if m.any():
                ke = int(np.argmax(np.abs(p[m] - p1)))
                f['p1_max_err'] = float(np.abs(p[m][ke] - p1))
                aux['t_p1_err'] = float(tm[m][ke])
        after = tm >= t_pmax
        aux['t_pmax_90'] = first_cross(tm, p, REACH * pmax, t_pmax)
        f['pmax_delay'] = aux['t_pmax_90'] - t_pmax
        mp = tm >= t_p1
        f['p_overshoot'] = float(np.max(p[mp]) - pmax)
        aux['t_ppeak'] = float(tm[mp][np.argmax(p[mp])])
        t_win = min(t_pmax + SETTLE_WINDOW, tm[-1])
        f['p_settle_time'], f['p_rms_settled'] = settle(tm, p, pmax, t_pmax, t_win)
        t_reach = first_cross(tm, p, pmax, t_pmax)
        t_settled = t_pmax + f['p_settle_time']
        aux['t_reach'], aux['t_settled'] = t_reach, t_settled
        if np.isfinite(t_reach) and np.isfinite(t_settled):
            mm = after & (tm >= t_reach) & (tm <= t_settled)
            s, ts = np.sign(p[mm] - pmax), tm[mm]
            nz = s != 0
            s, ts = s[nz], ts[nz]
            sw = np.flatnonzero(s[1:] != s[:-1])
            f['p_n_osc'] = float(len(sw))
            aux['t_cross'] = ts[sw + 1]
    return (f, aux) if return_aux else f
