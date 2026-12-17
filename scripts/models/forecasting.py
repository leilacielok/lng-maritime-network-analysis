"""Expanding-window one-step-ahead forecasting with the original Bayesian models."""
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
from forecast_panel import grid_for_month
from forecast_metrics import evaluate, aggregate, cumulative, compare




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



def warm_starts(model, train, kind, name, a, previous):
    starts = prepare_cold_start(train, kind, name, a.chains, a.seed)
    if previous is None:
        return starts
    rng = np.random.default_rng(a.seed)
    with np.load(previous, allow_pickle=False) as old:
        ratio = train['x_scaling'].sd.to_numpy() / old['x_sd']
        for start in starts:
            k = rng.integers(len(old['beta']))
            for rv in model.free_RVs:
                n = rv.name
                if n not in old or n in ('factor','mu_raw','mu_node'):
                    continue
                v = old[n][k].copy()
                if n == 'beta':
                    v *= ratio if v.ndim == 1 else ratio[:, None]
                if v.shape == tuple(rv.shape.eval()) and np.isfinite(v).all():
                    start[n] = v
            # Local factors use fresh data-informed starts; no posterior is reused as a prior.
    return starts


def save_warm(path, model, posterior, train, seed):
    rng = np.random.default_rng(seed)
    n = posterior.sizes['chain'] * posterior.sizes['draw']
    indices = rng.choice(n, min(n, 64), replace=False)
    arrays = {'x_sd': train['x_scaling'].sd.to_numpy()}
    for rv in model.free_RVs:
        v = posterior[rv.name]
        if {'obs','node'}.intersection(v.dims):
            continue
        arrays[rv.name] = v.values.reshape((n,) + v.shape[2:])[indices]
    np.savez_compressed(path, **arrays)


def run_one(args, kind, name, config):
    settings = dict(chains=args.chains, cores=args.cores, tune=args.tune, draws=args.draws,
                    seed=args.seed, target_accept=args.target_accept, prior_profile='original',
                    precision_prior_sd=.7, node_sd_prior=1., predictive_draws_per_chain=args.predictive_draws_per_chain)
    settings.update(config)
    path = PANEL_DIR / f'{kind}_criticality_model_panel.csv'
    key = SPECS[kind]['id']
    raw = pd.read_csv(path, dtype={key:'string'})
    raw.period_month = pd.to_datetime(raw.period_month)
    dest = BASE_DIR/'outputs'/'forecasting'/kind/name/args.run_name
    dest.mkdir(parents=True, exist_ok=args.resume)
    manifest = dict(kind=kind, model=name, origin='2023-12-01', strategy='expanding_window',
                    settings=settings, evaluation_months=args.months, age_per_month=args.age_per_month,
                    input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    code={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('forecasting.py','forecast_panel.py','forecast_predictive.py','forecast_metrics.py','common.py','baseline.py','node_effects.py')})
    mp = dest/'run_config.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError('Resume configuration mismatch')
    atomic_json(mp, manifest)
    previous = None
    completed = []
    for i, date in enumerate(pd.date_range('2024-01-01', periods=args.months, freq='MS')):
        month = dest/'monthly'/date.strftime('%Y-%m')
        month.mkdir(parents=True, exist_ok=True)
        checkpoint = month/'complete.json'
        warm = month/'warm.npz'
        if not checkpoint.exists():
            a = SimpleNamespace(**settings); a.seed += i * 1009
            origin = date - pd.offsets.MonthBegin(1)
            train = prepare_panel(path, kind, start='2020-01-01', end=origin)
            grid, x = grid_for_month(train, raw, kind, date, args.age_per_month)
            if grid.empty: raise ValueError(f'No forecast candidates: {date}')
            model = build_forecast_model(train, kind, name, a.node_sd_prior, a.prior_profile, a.precision_prior_sd)
            starts = warm_starts(model, train, kind, name, a, previous)
            print(kind, name, date.date(), 'training rows', len(train['frame']), flush=True)
            idata, elapsed = fit_forecast_model(model, a, starts)
            try:
                diag = detailed_diagnostics(idata)
                pred, samples = predict(idata.posterior, grid, x, kind, name, a.predictive_draws_per_chain, a.seed+1)
                observed = prepare_panel(path, kind, start=date, end=date, scale=False)['frame']
                scored, _ = evaluate(pred, samples, observed, kind)
                pred.drop(columns='half_pair').to_csv(month/'predictions.csv', index=False)
                scored.to_csv(month/'scored_predictions.csv', index=False)
                grid.to_csv(month/'forecast_covariates.csv', index=False)
                train['x_scaling'].to_csv(month/'x_scaling.csv'); train['y_scaling'].to_csv(month/'y_scaling.csv')
                atomic_json(month/'training_audit.json', train['audit'])
                save_warm(warm, model, idata.posterior, train, a.seed)
                atomic_json(checkpoint, dict(period_month=str(date.date()), train_rows=len(train['frame']), train_nodes=train['frame'][key].nunique(), forecast_nodes=len(grid), eligible_test_rows=len(observed), scored_nodes=scored[key].nunique(), elapsed_seconds=elapsed, **diag))
            finally:
                idata.close()
            del idata, model, starts, samples, pred, scored, train, grid, x
            gc.collect()
        completed.append(month)
        if previous is not None and previous.exists(): previous.unlink()
        previous = warm
    # Keep only the latest lightweight checkpoint for resume; no full posterior files.
    for filename in ('predictions.csv','scored_predictions.csv','forecast_covariates.csv'):
        pd.concat([pd.read_csv(m/filename, dtype={key:str}) for m in completed], ignore_index=True).to_csv(dest/filename,index=False)
    scored = pd.read_csv(dest/'scored_predictions.csv',dtype={key:str})
    for label, keys in [('response',['response']),('month',['response','period_month']),('node',['response',key])]:
        t=aggregate(scored,keys); t.insert(0,'model',name); t.insert(0,'node_type',kind)
        t.to_csv(dest/f'metrics_by_{label}.csv',index=False)
        if label=='month': cumulative(t).to_csv(dest/'cumulative_metrics.csv',index=False)
    pd.DataFrame([json.loads((m/'complete.json').read_text()) for m in completed]).to_csv(dest/'sampling_diagnostics.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--node-type',choices=['all','terminal','chokepoint'],default='all')
    p.add_argument('--model',choices=['all']+MODELS,default='all')
    p.add_argument('--run-name',required=True); p.add_argument('--resume',action='store_true')
    p.add_argument('--config',type=Path); p.add_argument('--months',type=int,default=12)
    p.add_argument('--age-per-month',type=float,default=None)
    for k,v in [('chains',4),('cores',4),('tune',1000),('draws',1000),('seed',123),('predictive-draws-per-chain',1000)]: p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--target-accept',type=float,default=.95)
    args=p.parse_args()
    if not 1<=args.months<=12: p.error('--months must be 1–12')
    config=json.loads(args.config.read_text()) if args.config else {}
    kinds=['chokepoint','terminal'] if args.node_type=='all' else [args.node_type]
    models=MODELS if args.model=='all' else [args.model]
    for kind in kinds:
        for name in models: run_one(args,kind,name,config.get(kind,{}).get(name,{}))
    compare(BASE_DIR/'outputs'/'forecasting',args.run_name)

if __name__=='__main__': main()
