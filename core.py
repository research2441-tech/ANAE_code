"""Shared loading, relevance scaling and evaluation helpers."""
import numpy as np, pickle, os
from kernels import *
from scipy.optimize import minimize_scalar
K = 10
MET = ['ndcg10','ndcg5','mrr','ild','ent','cov','hhi','nov','ope','gap','subcov','ent5']
METH = dict(base=0, mmr=1, msd=2, dpp=3, xquad=4, calib=5, anae=6)
OUT = os.environ.get('ANAE_OUT','out')
# method -> (kernel, largest trade-off value)
SPEC = dict(mmr=('mmr',.9), eammr=('mmr',1.), msd=('msd',.95), dpp=('dpp',8.), calib=('calib',.95), xquad=('xquad',.99), xquadu=('xquad',.99), anae=('anae',.12))
NAME = dict(base='Base ranking', mmr='MMR', eammr='EA-MMR', msd='MSD', dpp='DPP', calib='Calibrated', xquad='xQuAD', xquadu='xQuAD-U', anae='ANAE')
class Split:
    def __init__(s, nm, O=OUT, K=K, kd=False):
        z = np.load(f'{O}/{nm}.npz', allow_pickle=True); s.__dict__.update({k:z[k] for k in z.files}); s.nm, s.O, s.K = nm, O, K
        s.S = np.load(f'{O}/{nm}_S.npy'); s.R = np.load(f'{O}/{nm}_R.npy') if kd else s.S
        s.y = s.y.astype(np.int64); s.n = len(s.off)-1; s.hn = s.hn.astype(np.float32)
        s.Hs = np.array([attainable(s.c[s.off[i]:s.off[i+1]], K) if s.off[i+1]-s.off[i] >= K else 0. for i in range(s.n)])
        _, s.ui = np.unique(s.user, return_inverse=True); s.uc = np.bincount(s.ui)
        pool = np.stack([np.bincount(s.c[s.off[i]:s.off[i+1]], minlength=M) for i in range(s.n)]).astype(float); s.pool = pool/pool.sum(1,keepdims=True)
        s.Hp = -np.where(s.pool > 0, s.pool*np.log(np.maximum(s.pool,1e-12)), 0).sum(1)/np.log(M); s.uni = np.full((s.n,M), 1/M)
    def scores(s, base, seed):
        x = pickle.load(open(f'{s.O}/score_{base}_{seed}.pkl','rb'))['test' if s.nm=='test' else 'cal']
        return np.concatenate([x[i] for i in s.src]).astype(np.float64)
def fit_tau(sp, z):
    """Temperature of the slate softmax by maximum likelihood of the logged clicks."""
    sid = np.repeat(np.arange(sp.n), np.diff(sp.off)); mx = np.maximum.reduceat(z, sp.off[:-1]); zz = z-mx[sid]; pc = np.add.reduceat(sp.y, sp.off[:-1])
    def nll(lt):
        t = np.exp(lt); ls = np.log(np.add.reduceat(np.exp(zz/t), sp.off[:-1])); return -np.mean(np.add.reduceat(sp.y*zz/t, sp.off[:-1])/pc-ls)
    return float(np.exp(minimize_scalar(nll, bounds=(-4,3), method='bounded').x))
def rerank(sp, z, m, par, tau, lift=None, omega=.5, w=1, nm=4, cm=3, rm=3, srt=True, cu=None, Su=None):
    res = np.empty((sp.n, len(MET))); L = np.empty((sp.n, sp.K), np.int64); one = np.ones(sp.n)
    run(METH[SPEC[m][0]] if m != 'base' else 0, sp.off, sp.soff, z, sp.c, sp.c if cu is None else cu, sp.sb, sp.y, sp.S, sp.S if Su is None else Su, sp.R, sp.hn, sp.prof,
        sp.uni if m == 'xquadu' else sp.ph, sp.K, float(par), tau, omega, w, nm, cm, rm, np.ones(M) if lift is None else lift, sp.Hs, sp.Hp if m == 'eammr' else one, srt, res, L)
    return res, L
def user_mean(sp, x): return np.bincount(sp.ui, x)/sp.uc            # one value per user
def users(sp, r): return np.stack([user_mean(sp, x) for x in r.T], 1).astype(np.float32)
def grid(m, G=30, pmax=None): 
    hi = pmax or SPEC[m][1]
    return np.r_[0, np.geomspace(hi/300, hi, G-1)] if m in ('anae','dpp') else np.linspace(0, hi, G)
def matched(sp, z, m, tau, target, N0, hi=None, tol=1e-4, it=14, **kw):
    """Trade-off value whose realised user-averaged nDCG loss equals target; returns the largest setting if it is never reached."""
    lo, hi = 0., hi or SPEC[m][1]; r, L = rerank(sp, z, m, hi, tau, **kw); f = lambda r: 1-user_mean(sp, r[:,0]).mean()/N0
    if f(r) <= target: return hi, r, L, f(r)
    if m in ('anae','dpp'):
        while True:                                   # bracket on a log scale
            r, L = rerank(sp, z, m, hi/2, tau, **kw)
            if f(r) <= target: lo = hi/2; break
            hi /= 2
    for _ in range(it):
        p = (lo+hi)/2; r, L = rerank(sp, z, m, p, tau, **kw); l = f(r)
        if abs(l-target) < tol: break
        if l > target: hi = p
        else: lo = p
    return p, r, L, l
def lift_of(sp, L):
    g = sp.off[:-1,None]+L; top = np.bincount(sp.c[g].ravel(), minlength=M)/L.size; pool = sp.pool.mean(0); return np.clip((pool+1e-3)/(top+1e-3), .5, 2.)
