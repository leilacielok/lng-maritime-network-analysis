"""Score only observed eligible node-months, after forecasts are generated."""
import numpy as np
import pandas as pd
from common import SPECS


def evaluate(predictions, samples, observed, kind):
    spec=SPECS[kind]; key=spec['id']; responses=spec['continuous']+spec['binary']
    actual=observed.melt(id_vars=[key,'period_month'],value_vars=responses,var_name='response',value_name='observed')
    scored=predictions.merge(actual,on=[key,'period_month','response'],how='inner',validate='one_to_one')
    if scored.empty: raise ValueError('No eligible observed forecasts')
    scored['error']=scored.prediction-scored.observed
    scored['squared_error']=scored.error**2; scored['absolute_error']=scored.error.abs()
    for response,g in scored.groupby('response'):
        if response in spec['binary']:
            scored.loc[g.index,'crps']=g.squared_error # exact Bernoulli CRPS = Brier
        else:
            j=responses.index(response); rows=g.row_index.to_numpy(int)
            scored.loc[g.index,'crps']=np.maximum(0,np.abs(samples[:,rows,j]-g.observed.to_numpy()).mean(axis=0)-g.half_pair.to_numpy())
    def aggregate(keys):
        a=scored.groupby(keys,as_index=False).agg(n=('error','size'),mse=('squared_error','mean'),mae=('absolute_error','mean'),crps=('crps','mean'))
        a['rmse']=np.sqrt(a.pop('mse')); a['brier']=a.crps.where(a.response.isin(spec['binary']))
        return a
    return scored, {'response':aggregate(['response']), 'horizon':aggregate(['response','horizon']), 'node':aggregate(['response',key])}
