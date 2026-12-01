"""Held-out node predictive scores; integrate new latent variables, never fitted ones."""
from functools import lru_cache
import numpy as np
import arviz as az
from scipy.special import betaln, expit, logsumexp, log_expit, roots_hermitenorm
from common import SPECS


@lru_cache(maxsize=None)
def normal_rule(order, rank=1):
    z, w = roots_hermitenorm(order)
    lw = np.log(w) - .5*np.log(2*np.pi)
    if rank == 1:
        return z[:, None], lw
    a, b = np.meshgrid(z, z, indexing='ij')
    return np.column_stack((a.ravel(), b.ravel())), (lw[:, None]+lw).ravel()


def loglik(f, yc, yb, p, kind, prepared=None):
    # f: month x quadrature point x factor; output adds response axis.
    eta = p['intercept_cont'] + f @ p['loading_cont'].T
    a = expit(eta)*p['precision_cont']
    b = expit(-eta)*p['precision_cont']
    inside, logy, log1my = prepare_y(yc) if prepared is None else prepared
    ll = (a-1)*logy+(b-1)*log1my-betaln(a,b)
    ll = np.where(inside[:, None, :], ll, -np.inf)
    suffix = 'one' if kind == 'terminal' else 'zero'
    idx = [1,2] if kind == 'terminal' else [1]
    boundary = p['intercept_'+suffix] + f @ p['loading_'+suffix].T
    hit = yc[:, idx] == (1 if kind == 'terminal' else 0)
    ll[:,:,idx] = np.where(hit[:,None,:], log_expit(boundary), ll[:,:,idx]+log_expit(-boundary))
    eta = p['intercept_binary'] + f @ p['loading_binary'].T
    binary = log_expit(np.where(yb[:,None,:] == 1, eta, -eta))
    return np.concatenate((ll,binary),axis=-1)


def prepare_y(yc):
    inside = (yc > 0) & (yc < 1)
    y = np.where(inside, yc, .5)[:, None, :]
    return inside, np.log(y), np.log1p(-y)

def integrated_draw(p, x, yc, yb, kind, model, order, prepared=None):
    rank = 2 if model == 'rank_two' else 1
    z, lw = normal_rule(order, rank)
    mean = x @ p['beta']
    def conditional(offset):
        f = mean[:,None,:] + z[None,:,:] + offset
        ll = loglik(f,yc,yb,p,kind,prepared)
        joint = logsumexp(ll.sum(axis=-1)+lw,axis=1).sum()
        marginal = logsumexp(ll+lw[None,:,None],axis=1).sum(axis=0)
        return np.r_[joint,marginal]
    if model != 'node_effects':
        return conditional(0.)
    u, uw = normal_rule(order)
    vals = np.array([conditional(float(v)*p['sigma_mu']) for v in u[:,0]])
    return logsumexp(vals+uw[:,None],axis=0)


def score_and_mcse(logp):
    # Delta method on the posterior mean of scaled predictive densities.
    m = np.max(logp)
    if not np.isfinite(m):
        raise ValueError('Nonfinite predictive density')
    w = np.exp(logp-m)
    mean = w.mean()
    ess = float(az.ess(w, method='mean')) if w.std()>0 else float(w.size)
    mcse = w.std(ddof=1)/np.sqrt(ess)/mean if ess>0 else np.nan
    return float(m+np.log(mean)), float(mcse), ess, float(w.sum()**2 / np.sum(w*w)), float(w.max()/w.sum())


def evaluate_predictive(posterior, test, kind, model, orders=(20,40), predictive_draws_per_chain=None, quadrature_tolerance=None, seed=123):
    spec = SPECS[kind]
    yc = test['frame'][spec['continuous']].to_numpy(float)
    yb = test['yb']; x = test['x']
    suffix = 'one' if kind == 'terminal' else 'zero'
    names = ['beta','loading_cont','loading_binary','intercept_cont','intercept_binary','precision_cont','intercept_'+suffix,'loading_'+suffix]
    if model == 'node_effects': names += ['sigma_mu']
    if len(orders)<2 or any(a>=b for a,b in zip(orders,orders[1:])) or min(orders)<2 or max(orders)>150:
        raise ValueError('Invalid quadrature orders')
    if predictive_draws_per_chain is not None:
        if predictive_draws_per_chain < 2: raise ValueError('At least two predictive draws per chain required')
        nd = posterior.sizes['draw']
        # Regular spacing preserves chain order and equal spacing for ESS.
        stride = max(1, int(np.ceil(nd/predictive_draws_per_chain)))
        offset = int(np.random.default_rng(seed).integers(stride))
        posterior = posterior.isel(draw=slice(offset,None,stride))
    prepared = prepare_y(yc)
    arrays = {n: posterior[n].transpose('chain','draw',...).values for n in names}
    nc, nd = arrays['beta'].shape[:2]
    rank = 2 if model == 'rank_two' else 1
    scores = []
    for order in orders:
        print(f'Predictive quadrature order {order}', flush=True)
        lp = np.empty((nc,nd,1+yc.shape[1]+yb.shape[1]))
        for c in range(nc):
            for d in range(nd):
                p = {n:a[c,d] for n,a in arrays.items()}
                for n in ['beta','loading_cont','loading_binary','loading_'+suffix]:
                    if rank == 1: p[n] = p[n][...,None]
                lp[c,d] = integrated_draw(p,x,yc,yb,kind,model,order,prepared)
        scores.append([score_and_mcse(lp[:,:,j]) for j in range(lp.shape[-1])])
        if quadrature_tolerance is not None and len(scores)>1 and max(abs(a[0]-b[0]) for a,b in zip(scores[-1],scores[-2])) <= quadrature_tolerance:
            break
    result = {'predictive_draws': nc*nd, 'quadrature_order_used': order, 'quadrature_orders_evaluated': len(scores)}
    for j, name in enumerate(['joint']+spec['continuous']+spec['binary']):
        score, mcse, ess, weight_ess, max_share = scores[-1][j]
        result[name+'_weight_ess'] = weight_ess
        result[name+'_max_weight_share'] = max_share
        result[name+'_lppd'] = score
        result[name+'_mcse'] = mcse
        result[name+'_predictive_ess'] = ess
        result[name+'_quadrature_error'] = abs(score-scores[-2][j][0])
    result['quadrature_tolerance_met'] = None if quadrature_tolerance is None else max(result[n+'_quadrature_error'] for n in ['joint']+spec['continuous']+spec['binary']) <= quadrature_tolerance
    result['lppd_per_month'] = result['joint_lppd']/len(x)
    return result
