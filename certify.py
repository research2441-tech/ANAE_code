"""Relevance-budget certificate: fixed-sequence testing with a betting p-value on user-level losses."""
import numpy as np
from numba import njit
@njit(cache=True)
def bet_pvalue(D, lo, hi, alpha):
    """H0: E[D] >= 0 for D in [lo,hi]. Capital process of predictable plug-in bets; p = 1/max capital."""
    m = -lo/(hi-lo); logk = 0.; best = 0.; s = .5; v = .25; n = len(D); mu = .5; ss = .25
    for i in range(n):
        x = (D[i]-lo)/(hi-lo)
        lam = min(np.sqrt(2*np.log(1/alpha)/(n*v)), .75/(1-m))
        logk += np.log(1+lam*(m-x))
        if logk > best: best = logk
        s += x; mu = s/(i+2); ss += (x-mu)**2; v = ss/(i+2)
    return np.exp(-best)
def shortfall(N0, N, eps): return (1-eps)*N0-N        # >0 means the budget is broken
def certify(N0, Ng, eps, delta, rng):
    """Largest grid index whose budget null is rejected along an increasing path; 0 = keep the base list."""
    o = rng.permutation(len(N0)); j = 0
    for g in range(1, len(Ng)):
        if bet_pvalue(shortfall(N0,Ng[g],eps)[o], -1., 1.-eps, delta) <= delta: j = g
        else: break
    return j
def plugin(N0, Ng, eps):
    j = 0
    for g in range(1, len(Ng)):
        if shortfall(N0,Ng[g],eps).mean() <= 0: j = g
        else: break
    return j
