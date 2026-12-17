"""Forecast evaluation figures; no MCMC diagnostics or posterior files required."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MODELS = ['baseline','node_effects','rank_two']
LABEL = dict(zip(MODELS,['Baseline','Node-specific intercept','Rank-two']))
RESP = {'chokepoint':['pagerank','betweenness','share_monthly_network_flow','is_articulation_point','connected_to_articulation_point'], 'terminal':['role_specific_pagerank','counterparty_hhi_terminal','role_specific_dependence','is_articulation_point','has_incident_global_bridge','connected_to_articulation_point']}
NAMES = dict(zip(['pagerank','role_specific_pagerank','betweenness','share_monthly_network_flow','counterparty_hhi_terminal','role_specific_dependence','is_articulation_point','has_incident_global_bridge','connected_to_articulation_point'],['PageRank','PageRank','Betweenness','Flow share','HHI','Dependence','AP','GB','toAP']))
BINARY = set(RESP['terminal'][3:])
CUSTOM_NODES = {
    'chokepoint': ['CP011','CP009','CP006','CP017','CP001','CP008'],
    'terminal': ['LNGN0328','LNGN0097','LNGN0345','LNGN0452','LNGN0463','LNGN0121'],
}

def save(fig, out, name):
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(out / f'{name}.pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)

def grid(n, cols=3):
    fig, axes = plt.subplots(int(np.ceil(n/cols)),cols,figsize=(4.3*cols,3.3*np.ceil(n/cols)),squeeze=False)
    for ax in axes.flat[n:]: ax.set_visible(False)
    return fig, list(axes.flat[:n])

def load(base,kind,run,file):
    return {m:pd.read_csv(base/kind/m/run/file) for m in MODELS}

def legend(fig,ax):
    entries = {}
    for axis in fig.axes:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            entries.setdefault(label, handle)
    if entries:
        fig.legend(list(entries.values()), list(entries), loc='upper center',
                   ncol=min(5, len(entries)), fontsize=9)

def horizon_plots(data, responses,out):
    for metric in ['rmse','crps']:
        selected = [r for r in responses if r not in BINARY] if metric == 'crps' else responses
        fig,axes=grid(len(selected))
        for ax,r in zip(axes,selected):
            col=metric
            for m,d in data.items():
                g=d[d.response.eq(r)].copy()
                if 'period_month' in g: g['horizon']=pd.to_datetime(g.period_month).dt.month
                g=g.set_index('horizon').reindex(range(1,13)); y=g[col]
                if y.notna().any(): ax.plot(g.index,y,marker='o',ms=3,label=LABEL[m],linestyle='--' if m not in MODELS[:3] else '-')
            ax.set(title=NAMES[r],xlabel='Evaluation month (2024)' if 'period_month' in next(iter(data.values())) else 'Forecast horizon (months)',ylabel=col.upper(),xticks=[1,3,6,9,12]); ax.grid(alpha=.2)
        legend(fig,axes[-1]); save(fig,out,('month_' if 'period_month' in next(iter(data.values())) else 'horizon_')+metric)

def scatter(data,responses,out):
    fig,axes=plt.subplots(3,3,figsize=(12,10),squeeze=False)
    for i,r in enumerate(responses[:3]):
        gs=[data[m].query('response == @r') for m in MODELS[:3]]
        lo=min(0,min(g[['observed','prediction']].min().min() for g in gs)); hi=max(g[['observed','prediction']].max().max() for g in gs)*1.04
        for j,(m,g) in enumerate(zip(MODELS,gs)):
            ax=axes[i,j]; ax.scatter(g.observed,g.prediction,s=10,alpha=.35); ax.plot([lo,hi],[lo,hi],'k--',lw=1); ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Observed',ylabel='Predicted mean',title=f'{NAMES[r]} | {LABEL[m]}'); ax.set_aspect('equal',adjustable='box')
    save(fig,out,'observed_vs_predicted')

def calibration(data,responses,out):
    fig,axes=grid(len(responses[3:]))
    rows=[]
    for ax,r in zip(axes,responses[3:]):
        ax.plot([0,1],[0,1],'k:',label='Perfect calibration')
        for m,d in data.items():
            g=d[d.response.eq(r)].copy(); g['bin']=pd.cut(g.prediction,np.linspace(0,1,11),include_lowest=True); b=g.groupby('bin',observed=True).agg(p=('prediction','mean'),freq=('observed','mean'),n=('observed','size')).reset_index(); b['model']=m;b['response']=r;rows.append(b); ax.plot(b.p,b.freq,'o-',label=LABEL[m],ms=4)
        ax.set(title=NAMES[r],xlabel='Mean predicted probability',ylabel='Observed frequency',xlim=(-.02,1.02),ylim=(-.02,1.02)); ax.set_aspect('equal')
    legend(fig,axes[0]); save(fig,out,'calibration'); pd.concat(rows).to_csv(out/'calibration_bins.csv',index=False)

def ratios(base,run,kind,responses,out):
    t=pd.read_csv(base/'summary'/run/'cumulative_rmse_ratios.csv')
    t=t[t.node_type.eq(kind)].copy(); t['month']=pd.to_datetime(t.period_month).dt.month
    fig,axes=grid(len(responses))
    for ax,r in zip(axes,responses):
        g=t[t.response.eq(r)].sort_values('month')
        for m in MODELS[1:]: ax.plot(g.month,g[m+'_ratio'],marker='o',ms=3,label=LABEL[m])
        ax.axhline(1,color='black',ls='--',lw=1); ax.set(title=NAMES[r],xlabel='Evaluation month (2024)',ylabel='Cumulative RMSE ratio',xticks=[1,3,6,9,12]); ax.grid(alpha=.2)
    legend(fig,axes[0]); save(fig,out,'cumulative_rmse_ratios')

def selected_nodes(panel, data, kind, responses, origin, out, count, automatic=False, models=None):
    key='node_id' if kind=='chokepoint' else 'terminal_id'; pr=responses[0]
    panel=panel.rename(columns={key:'id'}); panel['period_month']=pd.to_datetime(panel.period_month)
    hist=panel[(panel.period_month<=origin)&panel.active.eq(1)&panel.activity_lag1.eq(1)&panel.lag_available.eq(1)].copy()
    eligible=set(data['baseline'][key]); ranks=hist[hist.id.isin(eligible)].groupby('id')[pr].mean().dropna().sort_values(ascending=False)
    # Evenly spaced historical PageRank ranks: high, middle and low nodes.
    ids=ranks.index[np.unique(np.round(np.linspace(0,len(ranks)-1,min(count,len(ranks)))).astype(int))] if len(ranks) else []
    if not automatic:
        ids = CUSTOM_NODES[kind]
        missing = [node for node in ids if node not in ranks.index]
        if missing:
            ids = [node for node in ids if node in ranks.index]
    if not len(ids): raise ValueError('No eligible nodes for selected forecasts')
    pd.DataFrame({'node_id':ids,'historical_mean_pagerank':ranks.loc[ids].values}).to_csv(out/'selected_nodes.csv',index=False)
    for m in (models or MODELS[:3]):
        for r in responses[:3]:
            fig,axes=grid(len(ids)); d=data[m].copy(); d['period_month']=pd.to_datetime(d.period_month)
            for ax,node in zip(axes,ids):
                h=hist[hist.id.eq(node)].sort_values('period_month'); g=d[(d[key].eq(node))&d.response.eq(r)].sort_values('period_month'); dates=pd.date_range(hist.period_month.min(),origin,freq='MS'); h=h.set_index('period_month').reindex(dates)
                ax.plot(h.index,h[r],label='Training observed',lw=1); testdates=pd.date_range(origin+pd.offsets.MonthBegin(1),periods=12,freq='MS'); g=g.set_index('period_month').reindex(testdates)
                ax.plot(g.index,g.observed,'o-',ms=3,label='Test observed'); ax.plot(g.index,g.prediction,'o--',ms=3,label='Predictive mean'); ax.fill_between(g.index,g.lower.to_numpy(float),g.upper.to_numpy(float),alpha=.18,label='95% predictive interval'); ax.axvline(origin,color='black',ls=':',lw=1); name=panel.loc[panel.id.eq(node),'node_name'].iloc[0]; ax.set(title=name,ylabel=NAMES[r],xlim=(pd.Timestamp('2020-01-01'),pd.Timestamp('2024-12-31'))); ax.tick_params(axis='x',rotation=30)
            legend(fig,axes[0]); save(fig,out,f'node_forecasts_{m}_{r}')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-name',default='expanding_window'); p.add_argument('--forecast-dir',type=Path,default=ROOT/'outputs/forecasting'); p.add_argument('--panel-dir',type=Path,default=ROOT/'data/processed/model_ready'); p.add_argument('--output-dir',type=Path); p.add_argument('--node-type',choices=['all','terminal','chokepoint'],default='all'); p.add_argument('--n-nodes',type=int,default=6); p.add_argument('--skip-node-forecasts',action='store_true'); p.add_argument('--only-node-forecasts',action='store_true'); p.add_argument('--auto-nodes',action='store_true'); p.add_argument('--forecast-model',choices=['all']+MODELS[:3],default='all'); a=p.parse_args(); plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    for kind in RESP if a.node_type=='all' else [a.node_type]:
        out=(a.output_dir or a.forecast_dir/'figures'/a.run_name)/kind; out.mkdir(parents=True,exist_ok=True); r=RESP[kind]
        d=load(a.forecast_dir,kind,a.run_name,'scored_predictions.csv')
        if not a.only_node_forecasts:
            h=load(a.forecast_dir,kind,a.run_name,'metrics_by_month.csv' if (a.forecast_dir/kind/'baseline'/a.run_name/'metrics_by_month.csv').exists() else 'metrics_by_horizon.csv'); s=load(a.forecast_dir,kind,a.run_name,'metrics_by_response.csv'); horizon_plots(h,r,out); scatter(d,r,out); calibration(d,r,out); ratios(a.forecast_dir,a.run_name,kind,r,out)
        if not a.skip_node_forecasts:
            path=a.panel_dir/f'{kind}_criticality_model_panel.csv'; config=json.loads((a.forecast_dir/kind/'baseline'/a.run_name/'run_config.json').read_text()); selected_nodes(pd.read_csv(path),d,kind,r,pd.Timestamp(config['origin']),out,a.n_nodes,a.auto_nodes,None if a.forecast_model=='all' else [a.forecast_model])
        print(f'Figures saved to {out}')
if __name__=='__main__': main()
