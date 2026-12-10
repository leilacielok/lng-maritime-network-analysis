"""Posterior predictive simulation, conditional means and marginal CRPS."""
import numpy as np
import pandas as pd
from scipy.special import expit
from common import SPECS


def predict(posterior, grid, x, kind, model, draws_per_chain, seed, batch=128):
    spec = SPECS[kind]; rank = 2 if model == 'rank_two' else 1
    suffix = 'one' if kind == 'terminal' else 'zero'
    idx = [1,2] if kind == 'terminal' else [1]
    names = ['beta','loading_cont','loading_binary','intercept_cont','intercept_binary','precision_cont','intercept_'+suffix,'loading_'+suffix]
    if model == 'node_effects': names += ['mu_node']
    rng = np.random.default_rng(seed)
    nd = posterior.sizes['draw']; nc = posterior.sizes['chain']
    take = min(nd, draws_per_chain)
    if take < 2: raise ValueError('At least two predictive draws per chain required')
    indices = np.sort(rng.choice(nd,take,replace=False))
    p = {n: posterior[n].isel(draw=indices).transpose('chain','draw',...).values.reshape((nc*take,)+posterior[n].shape[2:]) for n in names}
    if rank == 1:
        for n in ['beta','loading_cont','loading_binary','loading_'+suffix]: p[n] = p[n][...,None]
    if model == 'node_effects':
        node_index = pd.Index(posterior.node.values.astype(str)).get_indexer(grid[spec['id']].astype(str))
        if (node_index<0).any(): raise ValueError('Unknown node')
    responses = spec['continuous']+spec['binary']; out=[]; samples=[]
    for start in range(0,len(grid),batch):
        stop=min(start+batch,len(grid)); xx=x[start:stop]
        f=np.einsum('bq,sqr->sbr',xx,p['beta'])+rng.normal(size=(nc*take,len(xx),rank))
        if model=='node_effects': f[:,:,0]+=p['mu_node'][:,node_index[start:stop]]
        def logits(group): return p['intercept_'+group][:,None,:]+np.einsum('sbr,sjr->sbj',f,p['loading_'+group])
        eta=logits('cont'); mu=expit(eta); phi=p['precision_cont'][:,None,:]
        a=np.maximum(mu*phi,1e-12); b=np.maximum(expit(-eta)*phi,1e-12)
        y=rng.beta(a,b); boundary=expit(logits(suffix)); hit=rng.random(boundary.shape)<boundary
        y[:,:,idx]=np.where(hit,1. if suffix=='one' else 0.,y[:,:,idx])
        mu[:,:,idx]=(1-boundary)*mu[:,:,idx]+(boundary if suffix=='one' else 0.)
        prob=expit(logits('binary')); binary=rng.random(prob.shape)<prob
        means=np.concatenate([mu,prob],axis=2).mean(axis=0)
        sim=np.concatenate([y,binary],axis=2)
        quant=np.quantile(sim,[.025,.5,.975],axis=0)
        # E|X-X'|/2 via sorted draws; empirical predictive CDF score.
        ordered=np.sort(sim,axis=0); n=len(ordered)
        half_pair=np.einsum('s,sbj->bj',2*np.arange(1,n+1)-n-1,ordered)/n**2
        for j,response in enumerate(responses):
            part=grid.iloc[start:stop][[spec['id'],'node_name','period_month','horizon']].copy()
            part['row_index']=np.arange(start,stop); part['response']=response
            part['prediction']=means[:,j]; part['lower']=quant[0,:,j]; part['median']=quant[1,:,j]; part['upper']=quant[2,:,j]; part['half_pair']=half_pair[:,j]
            out.append(part)
        samples.append(sim.astype('float32'))
    return pd.concat(out,ignore_index=True), np.concatenate(samples,axis=1)
