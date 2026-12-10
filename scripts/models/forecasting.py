"""Fixed-origin forecasting with the original Bayesian models."""
import argparse, json, hashlib, time, gc
from pathlib import Path
from types import SimpleNamespace
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from common import BASE_DIR, PANEL_DIR, SPECS, prepare_panel
from baseline import build_model, prior_specification, initial_values, chokepoint_initial_values, rank_two_initial_values
from node_effects import prepare_node_effects, build_factor_mean
from forecast_predictive import predict
from forecast_panel import forecast_grid
from forecast_metrics import evaluate
from forecast_benchmarks import benchmark

BENCHMARKS = ["naive_persistence", "historical_mean"]

MODELS = [
    "baseline",
    "node_effects",
    "rank_two",
]


def build_forecast_model(
    train,
    kind,
    model_name,
    node_sd_prior=1.0,
    prior_profile="original",
    precision_prior_sd=0.7,
):
    """Build the original model on the training period."""

    rank = 2 if model_name == "rank_two" else 1

    rank_two_structure = (
        "triangular" if rank == 2 else "unconstrained"
    )

    # Replicate the configuration used in estimation.py.
    train["precision_prior_sd"] = precision_prior_sd
    train["prior_profile"] = prior_profile

    train["audit"]["rank"] = rank
    train["audit"]["rank_two_structure"] = rank_two_structure
    train["audit"]["residual_process"] = "iid"

    train["audit"]["prior_specification"] = {
        **prior_specification(kind, prior_profile),
        "precision_log_sd": precision_prior_sd,
    }

    train["audit"]["response_likelihood_scale"] = (
        "original (0,1]" if kind == "terminal"
        else "original [0,1)"
    )

    train["audit"]["response_scaling_purpose"] = (
        "initial values only; not used in likelihood"
    )

    # Validate response boundaries.
    y = train["frame"][SPECS[kind]["continuous"]]

    if kind == "terminal":

        if y.eq(0).any().any() or y.iloc[:, 0].ge(1).any():
            raise ValueError(
                "Terminal model requires positive responses "
                "and PageRank below one"
            )

        if any(
            not 0 < v < 1
            for v in y.iloc[:, 1:].eq(1).mean()
        ):
            raise ValueError(
                "Each inflated response needs boundary "
                "and interior observations"
            )

    else:

        if (
            y.ge(1).any().any()
            or y[
                ["pagerank", "share_monthly_network_flow"]
            ].le(0).any().any()
        ):
            raise ValueError(
                "Chokepoint PageRank/flow must be interior; "
                "no response may equal one"
            )

        if not 0 < y["betweenness"].eq(0).mean() < 1:
            raise ValueError(
                "Betweenness requires both zeros "
                "and interior observations"
            )

    train["audit"]["boundary_counts"] = {
        c: {
            "zeros": int(y[c].eq(0).sum()),
            "ones": int(y[c].eq(1).sum()),
        }
        for c in y
    }

    # Build the selected model.
    if model_name == "baseline":

        return build_model(
            train,
            rank=1,
            residual_process="iid",
        )

    if model_name == "node_effects":

        prepare_node_effects(
            train,
            kind,
            node_sd_prior,
        )

        return build_model(
            train,
            factor_builder=build_factor_mean,
            rank=1,
            residual_process="iid",
        )

    if model_name == "rank_two":

        return build_model(
            train,
            rank=2,
            residual_process="iid",
            rank_two_structure="triangular",
        )

    raise ValueError(f"Unknown model: {model_name}")

def prepare_cold_start(train, kind, model_name, chains, seed):
    """Use the original estimation initialization strategy."""

    if model_name == "rank_two":

        return rank_two_initial_values(
            train,
            chains,
            seed,
            structure="triangular",
        )

    if kind == "terminal":

        return initial_values(
            train,
            chains,
            seed,
        )

    return chokepoint_initial_values(
        train,
        chains,
        seed,
    )

def fit_forecast_model(model, args, initvals=None):

    start = time.perf_counter()

    with model:

        idata = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            cores=args.cores,
            target_accept=args.target_accept,
            random_seed=args.seed,
            init="adapt_diag",
            initvals=initvals,
            return_inferencedata=True,
            idata_kwargs={"log_likelihood": False},
        )

    elapsed = time.perf_counter() - start

    return idata, elapsed


def collect_diagnostics(idata):

    summary = az.summary(
        idata,
        kind="diagnostics",
    )

    divergences = int(
        idata.sample_stats["diverging"].sum().item()
    )

    return {
        "divergences": divergences,
        "max_rhat": float(summary["r_hat"].max()),
        "min_ess_bulk": float(summary["ess_bulk"].min()),
        "min_ess_tail": float(summary["ess_tail"].min()),
    }


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)


def detailed_diagnostics(idata):
    result = collect_diagnostics(idata)
    for label, local in [('global',False),('local',True)]:
        names = [n for n,v in idata.posterior.data_vars.items()
                 if bool({'obs','node'}.intersection(v.dims)) == local]
        s = az.summary(idata, var_names=names, kind='diagnostics', round_to='none')
        for key,col,fn in [('max_rhat','r_hat','max'),('min_ess_bulk','ess_bulk','min'),('min_ess_tail','ess_tail','min')]:
            result[label+'_'+key] = float(getattr(s[col],fn)())
    return result



def run_one(args, kind, name, config):
    settings=dict(chains=args.chains, cores=args.cores, tune=args.tune, draws=args.draws, seed=args.seed, target_accept=args.target_accept, prior_profile='original', precision_prior_sd=.7, node_sd_prior=1., predictive_draws_per_chain=args.predictive_draws_per_chain)
    settings.update(config)
    a=SimpleNamespace(**settings)
    path=PANEL_DIR/f'{kind}_criticality_model_panel.csv'
    origin=pd.Timestamp(args.origin); end=origin+pd.offsets.MonthBegin(args.horizon)
    train=prepare_panel(path,kind,end=origin)
    raw=pd.read_csv(path,dtype={SPECS[kind]["id"]:"string"})
    raw["period_month"]=pd.to_datetime(raw["period_month"])
    raw=raw.loc[raw.period_month.le(origin)].copy()
    grid,x=forecast_grid(train,kind,origin,args.horizon,args.age_per_month,raw=raw)
    dest=BASE_DIR/'outputs'/'forecasting'/kind/name/args.run_name
    dest.mkdir(parents=True,exist_ok=args.resume)
    manifest=dict(kind=kind,model=name,origin=str(origin.date()),horizon=args.horizon,age_per_month=args.age_per_month,settings=settings,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    mp=dest/'run_config.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest: raise ValueError('Resume configuration mismatch')
    atomic_json(mp,manifest)
    train['x_scaling'].to_csv(dest/'x_scaling.csv'); train['y_scaling'].to_csv(dest/'y_scaling.csv')
    grid.to_csv(dest/'forecast_covariates.csv',index=False)
    saved=dest/'posterior.nc'
    if saved.exists():
        idata=az.from_netcdf(saved)
    else:
        model=build_forecast_model(train,kind,name,a.node_sd_prior,a.prior_profile,a.precision_prior_sd)
        starts=prepare_cold_start(train,kind,name,a.chains,a.seed)
        idata,elapsed=fit_forecast_model(model,a,starts)
        # Save the training posterior for reproducibility and resume.
        tmp=dest/'posterior.tmp.nc'; idata.to_netcdf(tmp); tmp.replace(saved)
        atomic_json(dest/'sampling_time.json',{'seconds':elapsed})
    pd.DataFrame([detailed_diagnostics(idata)]).to_csv(dest/'sampling_diagnostics.csv',index=False)
    predictions,samples=predict(idata.posterior,grid,x,kind,name,a.predictive_draws_per_chain,a.seed+1)
    predictions.drop(columns=['half_pair']).to_csv(dest/'predictions.csv',index=False)
    # Only now read eligible observed outcomes for scoring.
    observed=prepare_panel(path,kind,start=origin+pd.offsets.MonthBegin(1),end=end,scale=False)['frame']
    scored,metrics=evaluate(predictions,samples,observed,kind)
    scored.to_csv(dest/'scored_predictions.csv',index=False)
    key=SPECS[kind]['id']; known=observed[key].isin(grid[key])
    atomic_json(dest/'coverage.json',dict(train_rows=len(train['frame']),forecast_node_months=len(grid),eligible_test_rows=len(observed),scored_node_months=int(known.sum()),excluded_unseen_node_months=int((~known).sum())))
    for label,table in metrics.items():
        table.insert(0,'model',name); table.insert(0,'node_type',kind)
        table.to_csv(dest/f'metrics_by_{label}.csv',index=False)
    for bench in BENCHMARKS:
        bdest=BASE_DIR/'outputs'/'forecasting'/kind/bench/args.run_name
        bdest.mkdir(parents=True,exist_ok=True)
        bp,bs,bm=benchmark(train,grid,observed,kind,bench)
        bp.to_csv(bdest/'predictions.csv',index=False)
        bs.to_csv(bdest/'scored_predictions.csv',index=False)
        for label,table in bm.items(): table.to_csv(bdest/f'metrics_by_{label}.csv',index=False)
    idata.close(); return metrics['response']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node-type',choices=['all','terminal','chokepoint'],default='all')
    p.add_argument('--model',choices=['all']+MODELS,default='all')
    p.add_argument('--run-name',required=True); p.add_argument('--resume',action='store_true')
    p.add_argument('--config',type=Path); p.add_argument('--origin',default='2023-12-01'); p.add_argument('--horizon',type=int,default=12)
    p.add_argument('--age-per-month',type=float,default=None,help='Optional monthly age increment; default uses calendar-year age')
    for k,v in [('chains',4),('cores',1),('tune',1000),('draws',1000),('seed',123),('predictive-draws-per-chain',1000)]: p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--target-accept',type=float,default=.95)
    args=p.parse_args()
    if not pd.Timestamp(args.origin).is_month_start or args.horizon<1: p.error('Origin must be month start and horizon positive')
    config=json.loads(args.config.read_text()) if args.config else {}
    kinds=['chokepoint','terminal'] if args.node_type=='all' else [args.node_type]
    models=MODELS if args.model=='all' else [args.model]
    for kind in kinds:
        for name in models:
            run_one(args,kind,name,config.get(kind,{}).get(name,{})); gc.collect()
    dest=BASE_DIR/'outputs'/'forecasting'/'summary'/args.run_name; dest.mkdir(parents=True,exist_ok=True)
    tables=[]
    for kind in ['chokepoint','terminal']:
        for name in MODELS+BENCHMARKS:
            f=BASE_DIR/'outputs'/'forecasting'/kind/name/args.run_name/'metrics_by_response.csv'
            if f.exists(): tables.append(pd.read_csv(f))
    pd.concat(tables,ignore_index=True).to_csv(dest/'model_comparison.csv',index=False)

if __name__=='__main__': main()
