"""One-month-ahead forecasts with fixed training posterior; no sampling."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from common import BASE_DIR, PANEL_DIR, SPECS, prepare_panel, apply_standardization
from forecast_panel import forecast_grid
from forecast_predictive import predict
from forecast_metrics import evaluate
from forecast_benchmarks import benchmark

MODELS=['baseline','node_effects','rank_two']
BENCH=['naive_persistence','historical_mean']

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
    return g

def save(dest,pred,scored,metrics,kind,name):
    dest.mkdir(parents=True,exist_ok=True)
    pred.drop(columns=['half_pair'],errors='ignore').to_csv(dest/'predictions.csv',index=False)
    scored.to_csv(dest/'scored_predictions.csv',index=False)
    for label,t in metrics.items():
        t=t.copy()
        if 'model' not in t: t.insert(0,'model',name); t.insert(0,'node_type',kind)
        t.to_csv(dest/f'metrics_by_{label}.csv',index=False)
    a=scored.groupby(['response','period_month'],as_index=False).agg(n=('error','size'),mae=('absolute_error','mean'),mse=('squared_error','mean'),crps=('crps','mean')) if 'crps' in scored else scored.groupby(['response','period_month'],as_index=False).agg(n=('error','size'),mae=('absolute_error','mean'),mse=('squared_error','mean'))
    a['rmse']=np.sqrt(a.pop('mse')); a['brier']=(a.rmse**2).where(a.response.isin(SPECS[kind]['binary']))
    if 'crps' not in a: a['crps']=a.brier
    a.insert(0,'model',name); a.insert(0,'node_type',kind)
    a.to_csv(dest/'metrics_by_month.csv',index=False)

def main():
    import arviz as az
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source-run',default='forecast_5000_10000'); p.add_argument('--run-name',default='rolling_1month'); p.add_argument('--node-type',choices=['all','terminal','chokepoint'],default='all'); a=p.parse_args()
    if a.source_run==a.run_name: p.error('Use a distinct output run')
    root=BASE_DIR/'outputs'/'forecasting'; tables=[]
    for kind in (['chokepoint','terminal'] if a.node_type=='all' else [a.node_type]):
        key=SPECS[kind]['id']; path=PANEL_DIR/f'{kind}_criticality_model_panel.csv'; raw=pd.read_csv(path,dtype={key:'string'}); raw.period_month=pd.to_datetime(raw.period_month)
        configs={m:json.loads((root/kind/m/a.source_run/'run_config.json').read_text()) for m in MODELS}; cfg=configs['baseline']; origin=pd.Timestamp(cfg['origin']); dates=pd.date_range(origin+pd.offsets.MonthBegin(1),periods=cfg['horizon'],freq='MS')
        train=prepare_panel(path,kind,end=origin); observed=prepare_panel(path,kind,start=dates[0],end=dates[-1],scale=False)['frame']
        for m,c in configs.items():
            if c['input_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest() or any(c[k]!=cfg[k] for k in ['origin','horizon','age_per_month']): raise ValueError('Source manifest mismatch: '+m)
            for f in ['common.py','baseline.py','node_effects.py','forecast_predictive.py']:
                if hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()!=c['code'][f]: raise ValueError('Source code mismatch: '+f)
        grid=pd.concat([grid_for_month(train,raw,kind,d,cfg['age_per_month']) for d in dates],ignore_index=True); x=apply_standardization(grid[train['audit']['predictors']],train['x_scaling'])
        for m,c in configs.items():
            src=root/kind/m/a.source_run; dest=root/kind/m/a.run_name; dest.mkdir(parents=True,exist_ok=True)
            idata = az.from_netcdf(src/'posterior.nc')
            try:
                pred,samples=predict(idata.posterior,grid,x,kind,m,c['settings']['predictive_draws_per_chain'],c['settings']['seed']+1)
                scored,metrics=evaluate(pred,samples,observed,kind); del samples
            finally:
                for group in idata.groups():
                    getattr(idata, group).close()
                del idata
            save(dest,pred,scored,metrics,kind,m); grid.to_csv(dest/'forecast_covariates.csv',index=False)
            (dest/'run_config.json').write_text(json.dumps({**c,'source_run':a.source_run,'strategy':'rolling_fixed_posterior','horizon':1,'evaluation_months':len(dates)},indent=2)); print(kind,m,'complete',flush=True)
        for b in BENCH:
            pp=[]; ss=[]
            for d in dates:
                history=pd.concat([train['frame'],observed.loc[observed.period_month.lt(d)]],ignore_index=True)
                pred,scored,_=benchmark({'frame':history},grid.loc[grid.period_month.eq(d)],observed.loc[observed.period_month.eq(d)],kind,b); pp.append(pred); ss.append(scored)
            pred=pd.concat(pp,ignore_index=True); scored=pd.concat(ss,ignore_index=True); metrics={}
            for label,keys in [('response',['response']),('horizon',['response','horizon']),('node',['response',key])]:
                t=scored.groupby(keys,as_index=False).agg(n=('error','size'),mae=('absolute_error','mean'),mse=('squared_error','mean')); t['rmse']=np.sqrt(t.pop('mse')); t['brier']=(t.rmse**2).where(t.response.isin(SPECS[kind]['binary'])); t['crps']=t.brier; metrics[label]=t
            save(root/kind/b/a.run_name,pred,scored,metrics,kind,b)
        for m in MODELS+BENCH: tables.append(pd.read_csv(root/kind/m/a.run_name/'metrics_by_response.csv'))
    dest=root/'summary'/a.run_name; dest.mkdir(parents=True,exist_ok=True); pd.concat(tables,ignore_index=True).to_csv(dest/'model_comparison.csv',index=False)
if __name__=='__main__': main()
