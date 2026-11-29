"""Held-out node predictive scores; integrate new latent variables, never fitted ones."""
import numpy as np
import arviz as az
from scipy.special import betaln, expit, logsumexp, log_expit, roots_hermitenorm
from common import SPECS


def normal_rule(order, rank=1):
    z, w = roots_hermitenorm(order)
    lw = np.log(w) - .5*np.log(2*np.pi)
    if rank == 1:
        return z[:, None], lw
    a, b = np.meshgrid(z, z, indexing='ij')
    return np.column_stack((a.ravel(), b.ravel())), (lw[:, None]+lw).ravel()


def loglik(f, yc, yb, p, kind):
    # f: month x quadrature point x factor; output adds response axis.
    eta = p['intercept_cont'] + f @ p['loading_cont'].T
    a = expit(eta)*p['precision_cont']
    b = expit(-eta)*p['precision_cont']
    inside = (yc > 0) & (yc < 1)
    y = np.where(inside, yc, .5)[:, None, :]
    ll = (a-1)*np.log(y)+(b-1)*np.log1p(-y)-betaln(a,b)
    ll = np.where(inside[:, None, :], ll, -np.inf)
    suffix = 'one' if kind == 'terminal' else 'zero'
    idx = [1,2] if kind == 'terminal' else [1]
    boundary = p['intercept_'+suffix] + f @ p['loading_'+suffix].T
    hit = yc[:, idx] == (1 if kind == 'terminal' else 0)
    ll[:,:,idx] = np.where(hit[:,None,:], log_expit(boundary), ll[:,:,idx]+log_expit(-boundary))
    eta = p['intercept_binary'] + f @ p['loading_binary'].T
    binary = log_expit(np.where(yb[:,None,:] == 1, eta, -eta))
    return np.concatenate((ll,binary),axis=-1)


def integrated_draw(p, x, yc, yb, kind, model, order):
    rank = 2 if model == 'rank_two' else 1
    z, lw = normal_rule(order, rank)
    mean = x @ p['beta']
    def conditional(offset):
        f = mean[:,None,:] + z[None,:,:] + offset
        ll = loglik(f,yc,yb,p,kind)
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
    return float(m+np.log(mean)), float(mcse), ess


def evaluate_predictive(posterior, test, kind, model, orders=(20,40)):
    spec = SPECS[kind]
    yc = test['frame'][spec['continuous']].to_numpy(float)
    yb = test['yb']; x = test['x']
    suffix = 'one' if kind == 'terminal' else 'zero'
    names = ['beta','loading_cont','loading_binary','intercept_cont','intercept_binary','precision_cont','intercept_'+suffix,'loading_'+suffix]
    if model == 'node_effects': names += ['sigma_mu']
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
                lp[c,d] = integrated_draw(p,x,yc,yb,kind,model,order)
        scores.append([score_and_mcse(lp[:,:,j]) for j in range(lp.shape[-1])])
    result = {}
    for j, name in enumerate(['joint']+spec['continuous']+spec['binary']):
        score, mcse, ess = scores[-1][j]
        result[name+'_lppd'] = score
        result[name+'_mcse'] = mcse
        result[name+'_predictive_ess'] = ess
        result[name+'_quadrature_error'] = abs(score-scores[-2][j][0])
    result['lppd_per_month'] = result['joint_lppd']/len(x)
    return result
