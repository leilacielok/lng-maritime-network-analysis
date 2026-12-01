"""Exact grouped K-fold or leave-one-node-out cross-validation.

Compare:
    - Rank-one baseline
    - Rank-one hierarchical node effects
    - Rank-two triangular

Full-data posterior draws may be used for MCMC initialization only.
"""

import argparse
import json
import hashlib
import xarray as xr
from cv_predictive import evaluate_predictive
import gc
import time
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from common import (
    BASE_DIR,
    PANEL_DIR,
    OUTPUT_DIR,
    SPECS,
    prepare_panel,
    prepare_cv_fold,
)

from baseline import (
    build_model,
    prior_specification,
    initial_values,
    chokepoint_initial_values,
    rank_two_initial_values,
)
from node_effects import (
    prepare_node_effects,
    build_factor_mean,
)


MODELS = [
    "baseline",
    "node_effects",
    "rank_two",
]


def build_cv_model(
    train,
    kind,
    model_name,
    node_sd_prior=1.0,
    prior_profile="original",
    precision_prior_sd=0.7,
):
    """Build the original model on the training fold."""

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

def prepare_warm_start(model, posterior, chains, seed):
    """Initialize compatible global free variables.

    Observation-specific and node-specific variables
    are deliberately excluded in this first implementation.
    """

    rng = np.random.default_rng(seed)

    n_chains = posterior.sizes["chain"]
    n_draws = posterior.sizes["draw"]

    local_dims = {
        "obs",
        "node",
        "observation",
        "node_id",
    }

    local_names = {
        "factor",
        "factor_raw",
        "factor_residual",
        "z",
        "mu_raw",
        "mu_node",
    }

    initvals = []

    for chain in range(chains):

        source_chain = int(rng.integers(n_chains))
        source_draw = int(rng.integers(n_draws))

        values = {}

        for rv in model.free_RVs:

            name = rv.name

            if name not in posterior:
                continue

            if name in local_names:
                continue

            variable = posterior[name]

            if local_dims.intersection(variable.dims):
                continue

            value = variable.isel(
                chain=source_chain,
                draw=source_draw,
            ).values

            expected_shape = tuple(rv.shape.eval())

            if value.shape != expected_shape:
                continue

            if not np.isfinite(value).all():
                continue

            values[name] = value

        initvals.append(values)

    initialized = sorted(
        set().union(*(v.keys() for v in initvals))
    )

    if not initialized:
        raise ValueError("No compatible warm-start variables found")

    print("Warm-start variables:", initialized)

    return initvals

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

def fit_cv_model(model, args, initvals=None):

    start = time.perf_counter()

    with model:

        idata = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            cores=args.cores,
            target_accept=args.target_accept,
            random_seed=args.seed + getattr(args, "fold", 0),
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


def select_nodes(data, kind, max_nodes, seed):

    id_col = SPECS[kind]["id"]

    nodes = sorted(
        data["frame"][id_col].astype(str).unique()
    )

    if max_nodes is None:
        return nodes

    if max_nodes <= 0:
        raise ValueError("max_nodes must be positive")

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        nodes,
        size=min(max_nodes, len(nodes)),
        replace=False,
    )

    return sorted(selected.tolist())


def make_folds(data, kind, args):
    if args.cv_method == 'lono':
        return [[n] for n in select_nodes(data, kind, args.max_nodes, args.seed)]
    nodes = select_nodes(data, kind, None, args.seed)
    if not 2 <= args.n_folds <= len(nodes):
        raise ValueError('Invalid number of folds')
    rng = np.random.default_rng(args.seed)
    return [sorted(a.tolist()) for a in np.array_split(rng.permutation(nodes), args.n_folds)]


def subset_test(test, kind, node):
    mask = test['frame'][SPECS[kind]['id']].astype(str).eq(node).to_numpy()
    return dict(test, frame=test['frame'].loc[mask].reset_index(drop=True),
                x=test['x'][mask], yc=test['yc'][mask], yb=test['yb'][mask],
                original_indices=test['original_indices'][mask])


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


def run_one(args, kind, model_name, cfg):
    from copy import copy
    args = copy(args)
    args.model = model_name
    for k in ('prior_profile','precision_prior_sd','node_sd_prior','chains','tune','draws','target_accept','quadrature_orders','predictive_draws_per_chain','quadrature_tolerance'):
        if k in cfg: setattr(args,k,cfg[k])
    data = prepare_panel(PANEL_DIR / f'{kind}_criticality_model_panel.csv',kind)
    folds = make_folds(data,kind,args)
    selected_folds = folds[:args.max_folds] if args.max_folds is not None else folds
    if len(args.quadrature_orders)<2 or min(args.quadrature_orders)<2 or max(args.quadrature_orders)>150 or any(a>=b for a,b in zip(args.quadrature_orders,args.quadrature_orders[1:])):
        raise ValueError("Invalid quadrature orders")
    dest = BASE_DIR/'outputs'/'cross_validation'/kind/model_name/args.run_name
    dest.mkdir(parents=True,exist_ok=args.resume)
    source = Path(cfg.get('full_posterior') or args.full_posterior or '')
    if not source.is_absolute(): source = BASE_DIR/source
    manifest = dict(kind=kind,model=model_name,cv_method=args.cv_method,folds=folds,max_folds=args.max_folds,input_sha256=data['audit']['input_sha256'],
                    source=str(source) if args.warm_start else None,
                    settings={k:getattr(args,k) for k in ('chains','cores','tune','draws','seed','target_accept','prior_profile','precision_prior_sd','node_sd_prior','warm_start','save_posterior','quadrature_orders','predictive_draws_per_chain','quadrature_tolerance','predict_only','source_run')},
                    code={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('cross_validation.py','cv_predictive.py','common.py','baseline.py','node_effects.py')})
    old_dest = BASE_DIR/'outputs'/'cross_validation'/kind/model_name/(args.source_run or args.run_name)
    if args.predict_only:
        old = json.loads((old_dest/'run_config.json').read_text())
        for key in ('kind','model','cv_method','folds','input_sha256'):
            if old[key]!=manifest[key]: raise ValueError(f'Source mismatch: {key}')
        for key in ('prior_profile','precision_prior_sd','node_sd_prior'):
            if old['settings'][key]!=manifest['settings'][key]: raise ValueError(f'Source prior mismatch: {key}')
        manifest['source_manifest']=old
    if args.warm_start:
        st=source.stat(); manifest['source_size']=st.st_size; manifest['source_mtime_ns']=st.st_mtime_ns
    manifest=json.loads(json.dumps(manifest))
    mp=dest/'run_config.json'
    if mp.exists():
        if json.loads(mp.read_text()) != manifest: raise ValueError(f'Configuration changed: {dest}')
    else: atomic_json(mp,manifest)
    pd.DataFrame([dict(fold=k,node_id=n) for k,group in enumerate(folds,1) for n in group]).to_csv(dest/'fold_assignment.csv',index=False)
    full = xr.open_dataset(source,group='posterior',engine='h5netcdf') if args.warm_start else None
    results=[]
    try:
        for fold,group in enumerate(selected_folds,1):
            args.fold=fold
            checkpoint=dest/f'fold_{fold:03d}.json'
            if checkpoint.exists():
                results.extend(json.loads(checkpoint.read_text())); continue
            print(f'\n{kind} / {model_name}: fold {fold}/{len(selected_folds)} — {len(group)} held-out nodes',flush=True)
            train,test=prepare_cv_fold(data,kind,group)
            saved=dest/f'fold_{fold:03d}.nc'
            meta=dest/f'fold_{fold:03d}_sampling.json'
            model=starts=None
            if args.predict_only:
                idata=az.from_netcdf(old_dest/f'fold_{fold:03d}.nc')
                elapsed=0.
                diag=detailed_diagnostics(idata)
            elif saved.exists() and meta.exists():
                idata=az.from_netcdf(saved)
                info=json.loads(meta.read_text()); elapsed=info['elapsed']; diag=info['diag']
            else:
                model=build_cv_model(train,kind,model_name,args.node_sd_prior,args.prior_profile,args.precision_prior_sd)
                if full is not None:
                    expected_rank=2 if model_name=='rank_two' else 1
                    if ('factor_dim' in full['beta'].dims) != (expected_rank==2) or ('sigma_mu' in full) != (model_name=='node_effects') or (expected_rank==2 and 'second_diagonal_loading' not in full) or 'rho' in full:
                        raise ValueError(f'Incompatible warm-start posterior: {source}')
                    starts=prepare_warm_start(model,full,args.chains,args.seed+fold)
                else: starts=prepare_cold_start(train,kind,model_name,args.chains,args.seed+fold)
                idata,elapsed=fit_cv_model(model,args,starts)
                diag=detailed_diagnostics(idata)
                if args.save_posterior:
                    tmp=dest/f'fold_{fold:03d}.tmp.nc'; idata.to_netcdf(tmp); tmp.replace(dest/f'fold_{fold:03d}.nc')
                if args.save_posterior: atomic_json(meta,dict(elapsed=elapsed,diag=diag))
            fold_rows=[]
            for j,node in enumerate(group):
                node_checkpoint=dest/f'fold_{fold:03d}_node_{j:03d}.json'
                if node_checkpoint.exists():
                    fold_rows.append(json.loads(node_checkpoint.read_text())); continue
                node_test=subset_test(test,kind,node)
                t=time.perf_counter()
                scores=evaluate_predictive(idata.posterior,node_test,kind,model_name,args.quadrature_orders,args.predictive_draws_per_chain,args.quadrature_tolerance,args.seed+fold)
                row=dict(fold=fold,node_id=node,node_name=str(node_test['frame']['node_name'].iloc[0]),model=model_name,node_type=kind,train_rows=len(train['frame']),test_rows=len(node_test['frame']),elapsed_seconds=elapsed if j==0 else 0.,predictive_seconds=time.perf_counter()-t,**diag,**scores)
                atomic_json(node_checkpoint,row)
                fold_rows.append(row)
                pd.DataFrame(results+fold_rows).to_csv(dest/'fold_scores.csv',index=False)
                print(row,flush=True)
            atomic_json(checkpoint,fold_rows)
            results.extend(fold_rows)
            pd.DataFrame(results).to_csv(dest/'fold_scores.csv',index=False)
            idata.close()
            del idata,model,train,test,starts
            gc.collect()
    finally:
        if full is not None: full.close()
    frame=pd.DataFrame(results); frame.to_csv(dest/'fold_scores.csv',index=False)
    return frame


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--node-type',choices=['all','terminal','chokepoint'],required=True)
    parser.add_argument('--model',choices=['all']+MODELS,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--full-posterior',type=Path)
    parser.add_argument('--warm-start',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--save-posterior',action='store_true')
    parser.add_argument('--max-nodes',type=int)
    parser.add_argument('--cv-method',choices=['lono','kfold'],default='lono')
    parser.add_argument('--n-folds',type=int,default=5)
    parser.add_argument('--max-folds',type=int)

    parser.add_argument('--chains',type=int,default=4)
    parser.add_argument('--cores',type=int,default=1)
    parser.add_argument('--tune',type=int,default=500)
    parser.add_argument('--draws',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=123)
    parser.add_argument('--target-accept',type=float,default=.90)
    parser.add_argument('--prior-profile',choices=['original','regularized','response_precision'],default='original')
    parser.add_argument('--precision-prior-sd',type=float,default=.7)
    parser.add_argument('--node-sd-prior',type=float,default=1.)
    parser.add_argument('--quadrature-orders',type=int,nargs='+',default=[20,40])
    parser.add_argument('--predict-only',action='store_true')
    parser.add_argument('--source-run')
    parser.add_argument('--predictive-draws-per-chain',type=int)
    parser.add_argument('--quadrature-tolerance',type=float)
    parser.add_argument('--run-name',required=True)
    args=parser.parse_args()
    if args.cv_method == "kfold" and args.max_nodes is not None: parser.error("Use --max-folds for grouped K-fold")
    if args.max_folds is not None and args.max_folds < 1: parser.error("--max-folds must be positive")
    if len(args.quadrature_orders)<2 or min(args.quadrature_orders)<2 or max(args.quadrature_orders)>150 or any(a>=b for a,b in zip(args.quadrature_orders,args.quadrature_orders[1:])): parser.error('Require increasing quadrature orders between 2 and 150')
    kinds=['chokepoint','terminal'] if args.node_type=='all' else [args.node_type]
    models=MODELS if args.model=='all' else [args.model]
    config=json.loads(args.config.read_text()) if args.config else {}
    if args.warm_start and not args.config and (len(kinds)*len(models)>1 or not args.full_posterior): parser.error('Supply --config for multiple warm-start models, or --full-posterior for one')
    frames=[]
    for kind in kinds:
        for model in models:
            cfg=config[kind][model] if args.config else {}
            frames.append(run_one(args,kind,model,cfg))
    all_scores=pd.concat(frames,ignore_index=True)
    dest=BASE_DIR/'outputs'/'cross_validation'/'summary'/args.run_name
    dest.mkdir(parents=True,exist_ok=True)
    all_scores.to_csv(dest/'node_level_comparison.csv',index=False)
    rows=[]
    for (kind,model),g in all_scores.groupby(['node_type','model']):
        base=all_scores[(all_scores.node_type==kind)&(all_scores.model=='baseline')]
        paired=g.merge(base,on='node_id',suffixes=('','_base'))
        delta=paired.joint_lppd-paired.joint_lppd_base
        rows.append(dict(node_type=kind,model=model,folds=g.fold.nunique(),nodes=len(g),elpd=g.joint_lppd.sum(),delta_vs_baseline=delta.sum() if len(delta)==len(g) else np.nan,paired_se=np.sqrt(len(delta)*delta.var(ddof=1)) if len(delta)>1 and len(delta)==len(g) else np.nan,max_quadrature_error=g.joint_quadrature_error.max(),sampling_seconds=g.elapsed_seconds.sum(),predictive_seconds=g.predictive_seconds.sum()))
    pd.DataFrame(rows).to_csv(dest/'model_comparison.csv',index=False)

if __name__=='__main__': main()
