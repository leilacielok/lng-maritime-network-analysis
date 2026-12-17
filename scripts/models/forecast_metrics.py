"""Marginal scores and pooled cumulative RMSE on matched observations."""
import numpy as np
import pandas as pd
from common import SPECS


def evaluate(predictions,samples,observed,kind):
    spec=SPECS[kind]; key=spec['id']; responses=spec['continuous']+spec['binary']
    actual=observed.melt(id_vars=[key,'period_month'],value_vars=responses,var_name='response',value_name='observed')
    s=predictions.merge(actual,on=[key,'period_month','response'],validate='one_to_one')
    if s.empty: raise ValueError('No eligible observed forecasts')
    s['error']=s.prediction-s.observed; s['squared_error']=s.error**2
    s['crps']=np.nan; s['covered']=np.nan; s['interval_width']=np.nan
    for r,g in s.groupby('response'):
        if r in spec['continuous']:
            j=responses.index(r); rows=g.row_index.to_numpy(int)
            s.loc[g.index,'crps']=np.maximum(0,np.abs(samples[:,rows,j]-g.observed.to_numpy()).mean(axis=0)-g.half_pair.to_numpy())
            s.loc[g.index,'covered']=g.observed.between(g.lower,g.upper).astype(float)
            s.loc[g.index,'interval_width']=g.upper-g.lower
    return s.drop(columns='half_pair'), None


def aggregate(s,keys):
    a=s.groupby(keys,as_index=False).agg(n=('squared_error','size'),sse=('squared_error','sum'),mse=('squared_error','mean'),crps=('crps','mean'),coverage=('covered','mean'),mean_width=('interval_width','mean'))
    a['rmse']=np.sqrt(a.mse)
    return a


def cumulative(t):
    t=t.sort_values(['response','period_month']).copy()
    t['cumulative_n']=t.groupby('response').n.cumsum(); t['cumulative_sse']=t.groupby('response').sse.cumsum()
    t['cumulative_mse']=t.cumulative_sse/t.cumulative_n; t['cumulative_rmse']=np.sqrt(t.cumulative_mse)
    return t


def compare(root,run):
    models=['baseline','node_effects','rank_two']; ratios=[]; overall=[]
    out=root/'summary'/run; out.mkdir(parents=True,exist_ok=True)
    for kind,spec in SPECS.items():
        dirs=[root/kind/m/run for m in models]
        for d in dirs:
            if (d/'metrics_by_response.csv').exists(): overall.append(pd.read_csv(d/'metrics_by_response.csv'))
        if not all((d/'cumulative_metrics.csv').exists() for d in dirs): continue
        keys=[spec['id'],'period_month','response']; frames=[]
        for d in dirs:
            s=pd.read_csv(d/'scored_predictions.csv',dtype={spec['id']:str}).sort_values(keys).reset_index(drop=True)
            if s.duplicated(keys).any(): raise ValueError('Duplicate scoring keys')
            frames.append(s[keys+['observed']])
        for f in frames[1:]:
            if not f.equals(frames[0]): raise ValueError(f'Unmatched scoring samples: {kind}')
        k=['period_month','response']; t=None
        for m,d in zip(models,dirs):
            a=pd.read_csv(d/'cumulative_metrics.csv')[k+['cumulative_rmse']].rename(columns={'cumulative_rmse':m+'_cumulative_rmse'})
            t=a if t is None else t.merge(a,on=k,validate='one_to_one')
        for m in models[1:]: t[m+'_ratio']=t[m+'_cumulative_rmse']/t.baseline_cumulative_rmse.replace(0,np.nan)
        t.insert(0,'node_type',kind); ratios.append(t)
    if overall: pd.concat(overall).to_csv(out/'model_comparison.csv',index=False)
    if ratios: pd.concat(ratios).to_csv(out/'cumulative_rmse_ratios.csv',index=False)
