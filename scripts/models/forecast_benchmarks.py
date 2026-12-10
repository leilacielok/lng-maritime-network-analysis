"""Point-only benchmarks using eligible training responses."""
import numpy as np
import pandas as pd
from common import SPECS


def benchmark(train, grid, observed, kind, name):
    spec = SPECS[kind]; key = spec['id']; responses = spec['continuous'] + spec['binary']
    history = train['frame'].sort_values('period_month')
    if name == 'naive_persistence':
        values = history.groupby(key).tail(1).set_index(key)[responses]
    elif name == 'historical_mean':
        values = history.groupby(key)[responses].mean()
    else:
        raise ValueError(name)
    pred = grid[[key,'node_name','period_month','horizon']].join(values,on=key).melt(id_vars=[key,'node_name','period_month','horizon'],value_vars=responses,var_name='response',value_name='prediction')
    actual = observed.melt(id_vars=[key,'period_month'],value_vars=responses,var_name='response',value_name='observed')
    scored = pred.merge(actual,on=[key,'period_month','response'],validate='one_to_one')
    scored['error'] = scored.prediction-scored.observed
    scored['squared_error'] = scored.error**2
    scored['absolute_error'] = scored.error.abs()
    metrics = {}
    for label, keys in [('response',['response']),('horizon',['response','horizon']),('node',['response',key])]:
        a = scored.groupby(keys,as_index=False).agg(n=('error','size'),mse=('squared_error','mean'),mae=('absolute_error','mean'))
        a['rmse'] = np.sqrt(a.pop('mse'))
        a['crps'] = np.nan
        a['brier'] = (a.rmse**2).where(a.response.isin(spec['binary']))
        a.loc[a.response.isin(spec['binary']),'crps'] = a.brier
        a.insert(0,'model',name); a.insert(0,'node_type',kind)
        metrics[label] = a
    return pred, scored, metrics
