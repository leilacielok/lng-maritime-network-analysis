"""Construct future predictors from historical information only."""
import numpy as np
import pandas as pd
from common import SPECS, apply_standardization


def forecast_grid(train, kind, origin, horizon, age_per_month=None, raw=None):
    spec = SPECS[kind]; key = spec['id']; origin = pd.Timestamp(origin)
    history = train['frame'].sort_values('period_month')
    last = history.groupby(key, sort=True).tail(1).copy()
    # Use contemporaneous historical values when the raw panel provides them.
    # Never use a row after the forecast origin, including January lag columns.
    sources = {'neighbor_activity_lag1': 'neighbor_activity',
               'log1p_mean_voyage_distance_lag1': 'log1p_mean_voyage_distance',
               'exporter_lag1': 'terminal_role'}
    for target, source in sources.items():
        if target not in last: continue
        last[target+'_source_month'] = last.period_month - pd.offsets.MonthBegin(1)
        if raw is None: continue
        h = raw.loc[raw.period_month.le(origin) & raw.active.eq(1)].copy()
        if source not in h and source == 'log1p_mean_voyage_distance' and 'mean_voyage_distance' in h:
            h[source] = np.log1p(h['mean_voyage_distance'].where(h['mean_voyage_distance'].ge(0)))
        if source not in h:
            # Lagged columns on historical rows refer to the preceding month.
            if target not in raw: continue
            h = raw.loc[raw.period_month.le(origin) & raw.activity_lag1.eq(1) & raw.lag_available.eq(1)].copy()
            h[source] = h[target]
            h['period_month'] = h.period_month - pd.offsets.MonthBegin(1)
        if target == 'exporter_lag1':
            h = h.loc[h[source].isin(['importer','exporter'])].copy()
            h[source] = h[source].eq('exporter').astype(int)
        else:
            h[source] = pd.to_numeric(h[source],errors='coerce')
            h = h.loc[np.isfinite(h[source]) & h[source].ge(0)]
        latest = h.sort_values('period_month').groupby(key).tail(1).set_index(key)
        dates = last[key].map(latest.period_month)
        use = dates.ge(last[target+'_source_month'])
        last.loc[use,target] = last.loc[use,key].map(latest[source])
        last.loc[use,target+'_source_month'] = dates[use]
    # Reuse the observed calendar encoding rather than assume its phase.
    calendar = history.assign(month=history.period_month.dt.month).groupby('month')[['month_sin','month_cos']].first()
    if len(calendar) != 12:
        raise ValueError('Training must cover all calendar months')
    rows = []
    for h in range(1, horizon+1):
        date = origin + pd.offsets.MonthBegin(h)
        g = last[[key,'node_name',*train['audit']['predictors']]].copy()
        g['source_month'] = last.period_month
        for col in last.columns:
            if col.endswith('_source_month'): g[col] = last[col]
        g['period_month'] = date; g['horizon'] = h
        g[['month_sin','month_cos']] = calendar.loc[date.month].to_numpy()
        if kind == 'terminal':
            elapsed = (date.year-last.period_month.dt.year)*12 + date.month-last.period_month.dt.month
            g['terminal_age'] += (date.year-last.period_month.dt.year if age_per_month is None else elapsed * age_per_month)
        rows.append(g)
    grid = pd.concat(rows, ignore_index=True)
    x = apply_standardization(grid[train['audit']['predictors']], train['x_scaling'])
    return grid, x


def grid_for_month(train, raw, kind, date, age):
    key=SPECS[kind]['id']; origin=date-pd.offsets.MonthBegin(1)
    g,_=forecast_grid(train,kind,origin,1,age,raw=raw.loc[raw.period_month.le(origin)])
    # Target-month lag columns encode previous-month information only.
    lag=raw.loc[raw.period_month.eq(date)&raw.activity_lag1.eq(1)&raw.lag_available.eq(1)].set_index(key)
    g=g.loc[g[key].isin(lag.index)].copy()
    cols=['neighbor_activity_lag1','log1p_mean_voyage_distance_lag1']
    for c in cols: g[c]=g[key].map(lag[c]); g[c+'_source_month']=origin
    if kind=='terminal':
        role=g[key].map(lag.terminal_role_lag1)
        g['exporter_lag1']=role.map({'exporter':1,'importer':0}); g['exporter_lag1_source_month']=origin
    g['forecast_origin']=origin
    g['horizon']=1
    cols=train['audit']['predictors']
    g=g.loc[np.isfinite(g[cols].to_numpy(float)).all(axis=1)].reset_index(drop=True)
    return g, apply_standardization(g[cols], train['x_scaling'])

