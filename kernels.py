"""Greedy re-rankers and list metrics (numba). All kernels work on flat arrays with impression offsets."""
import numpy as np
from numba import njit
M = 18                                   # topical categories
@njit(cache=True)
def entropy(cnt, k):
    h = 0.
    for x in cnt:
        if x > 0: p = x/k; h -= p*np.log(p)
    return h
@njit(cache=True)
def attainable(c, K):
    """Largest category entropy reachable by any K-subset of the pool (level filling)."""
    sup = np.zeros(M); 
    for x in c: sup[x] += 1
    f = np.zeros(M)
    for _ in range(K):
        b = -1
        for m in range(M):
            if f[m] < sup[m] and (b < 0 or f[m] < f[b]): b = m
        f[b] += 1
    return entropy(f, K)
@njit(cache=True)
def gap_weight(c, order0, K, mode):
    """mode 1: ranker-induced share of topical concentration, 1-H(base top-K)/H*. mode 0: constant. mode 2: pool entropy."""
    if mode == 0: return 1.
    if mode == 2:
        sup = np.zeros(M)
        for x in c: sup[x] += 1
        return entropy(sup, len(c))/np.log(M)
    c0 = np.zeros(M)
    for k in range(K): c0[c[order0[k]]] += 1
    Hs = attainable(c, K)
    return max(1.-entropy(c0, K)/Hs, 0.) if Hs > 0 else 0.
@njit(cache=True)
def anae(r, c, S, R, K, theta, omega, wmode, nmode, cmode, order0, a, disc):
    """Greedy selection for relevance price r + theta*w*(omega*novelty + (1-omega)*coverage).
    nmode 4: pairwise-additive novelty (default); 0: max-similarity; 1: category-standardised max-similarity.
    cmode 3: exact entropy increment (default); 0: harmonic; 1: harmonic with under-exposure lift."""
    n = len(r); out = np.empty(K, np.int64); used = np.zeros(n, np.bool_); cnt = np.zeros(M); mx = np.zeros(n)
    w = gap_weight(c, order0, K, wmode); en0 = K*np.log(K)-(K-1)*np.log(K-1.)
    if w < 1e-12:                                   # nothing to repair: return the base list
        for k in range(K): out[k] = order0[k]
        return out
    for k in range(K):
        b = -1; bv = -1e18; dk = 1/np.log2(k+2.) if disc else 1.
        for i in range(n):
            if used[i]: continue
            if nmode == 4: nov = 2*(k-mx[i])/(K-1.)
            else: nov = 1.-mx[i] if k > 0 else 0.
            x = cnt[c[i]]
            if cmode == 3: cov = 1.-((x+1)*np.log(x+1)-(x*np.log(x) if x > 0 else 0.))/en0
            else: cov = (a[c[i]] if cmode == 1 else 1.)/(1.+x)
            v = dk*r[i] + theta*w*(omega*nov + (1-omega)*cov)
            if v > bv: bv = v; b = i
        out[k] = b; used[b] = True; cnt[c[b]] += 1
        for i in range(n):
            if nmode == 4: mx[i] += S[b,i]
            else:
                q = R[b,i] if nmode == 1 else S[b,i]
                if q > mx[i]: mx[i] = q
    return out
@njit(cache=True)
def mmr(rh, S, K, lam, msd):
    n = len(rh); out = np.empty(K, np.int64); used = np.zeros(n, np.bool_); mx = np.zeros(n)
    for k in range(K):
        b = -1; bv = -1e18
        for i in range(n):
            if used[i]: continue
            v = (1-lam)*rh[i] - lam*(mx[i]/max(k,1) if msd else mx[i])
            if v > bv: bv = v; b = i
        out[k] = b; used[b] = True
        for i in range(n):
            if msd: mx[i] += S[b,i]
            elif S[b,i] > mx[i]: mx[i] = S[b,i]
    return out
@njit(cache=True)
def dpp(r, S, K, theta):
    """Fast greedy MAP inference; objective sum r + theta * log det."""
    n = len(r); out = np.empty(K, np.int64); used = np.zeros(n, np.bool_)
    C = np.zeros((K, n)); d2 = np.full(n, 1.+1e-3)
    for k in range(K):
        b = -1; bv = -1e18
        for i in range(n):
            if used[i]: continue
            v = r[i] + theta*np.log(max(d2[i], 1e-9))
            if v > bv: bv = v; b = i
        out[k] = b; used[b] = True
        if k < K-1:
            db = np.sqrt(max(d2[b], 1e-9))
            for i in range(n):
                if used[i]: continue
                x = S[b,i]
                for q in range(k): x -= C[q,b]*C[q,i]
                x /= db; C[k,i] = x; d2[i] -= x*x
    return out
@njit(cache=True)
def xquad(p, c, pc, K, lam):
    n = len(p); out = np.empty(K, np.int64); used = np.zeros(n, np.bool_); tot = np.zeros(M); rem = np.ones(M)
    for i in range(n): tot[c[i]] += p[i]
    for k in range(K):
        b = -1; bv = -1e18
        for i in range(n):
            if used[i]: continue
            v = (1-lam)*p[i] + lam*pc[c[i]]*(p[i]/tot[c[i]])*rem[c[i]]
            if v > bv: bv = v; b = i
        out[k] = b; used[b] = True; rem[c[b]] *= max(1-p[b]/tot[c[b]],0.)
    return out
@njit(cache=True)
def calib(rh, c, ph, K, lam):
    n = len(rh); out = np.empty(K, np.int64); used = np.zeros(n, np.bool_); cnt = np.zeros(M)
    for k in range(K):
        g = np.empty(M)
        for m in range(M):
            kl = 0.
            for q in range(M):
                if ph[q] > 0:
                    x = (cnt[q]+(1. if q == m else 0.))/(k+1); kl += ph[q]*np.log(ph[q]/(.99*x+.01*ph[q]))
            g[m] = kl
        b = -1; bv = -1e18
        for i in range(n):
            if used[i]: continue
            v = (1-lam)*rh[i] - lam*g[c[i]]
            if v > bv: bv = v; b = i
        out[k] = b; used[b] = True; cnt[c[b]] += 1
    return out
@njit(cache=True)
def metrics(L, c, sb, y, S, hn, prof, K, Hs, out):
    npos = y.sum(); dcg = 0.; idcg = 0.; d5 = 0.; i5 = 0.; rr = 0.
    for k in range(K):
        g = 1/np.log2(k+2.)
        if y[L[k]]:
            dcg += g
            if k < 5: d5 += g
            if rr == 0: rr = 1./(k+1)
        if k < npos:
            idcg += g
            if k < 5: i5 += g
    cnt = np.zeros(M); c5 = np.zeros(M); ild = 0.; nh = 0.; op = 0.; ns = 0; h5 = min(5,K)
    for k in range(K):
        i = L[k]; cnt[c[i]] += 1; nh += hn[i]; op += 1.-prof[c[i]]
        if k < h5: c5[c[i]] += 1
        new = 1
        for q in range(k):
            ild += 1-S[i,L[q]]
            if sb[L[q]] == sb[i]: new = 0
        ns += new
    h = entropy(cnt, K)
    out[0] = dcg/idcg; out[1] = d5/i5; out[2] = rr; out[3] = ild/(K*(K-1)/2); out[4] = h; out[5] = (cnt > 0).sum(); out[6] = ((cnt/K)**2).sum()
    out[7] = nh/K; out[8] = op/K; out[9] = 1.-h/Hs if Hs > 0 else 0.; out[10] = ns; out[11] = entropy(c5, h5)
@njit(cache=True)
def run(meth, off, soff, s, c, cu, sb, y, Sf, Su, Rf, hn, prof, pc, K, par, tau, omega, wmode, nmode, cmode, rmode, lift, Hsv, adapt, srt, res, lists):
    """cu / Su: labels and similarities seen by the re-ranker; c / Sf: the ones used for scoring."""
    for q in range(len(off)-1):
        a0, a1 = off[q], off[q+1]; n = a1-a0; z = s[a0:a1]/tau; ci = c[a0:a1]; cm = cu[a0:a1]
        S = Sf[soff[q]:soff[q]+n*n].reshape(n,n); T = Su[soff[q]:soff[q]+n*n].reshape(n,n); R = Rf[soff[q]:soff[q]+n*n].reshape(n,n)
        z = z-z.max(); rg = -z.min(); rh = (z+rg)/(rg+1e-9); p = np.exp(z); p /= p.sum(); o0 = np.argsort(-z, kind='mergesort')
        if meth == 0: L = o0[:K]
        elif meth == 1: L = mmr(rh, T, K, par*adapt[q], False)
        elif meth == 2: L = mmr(rh, T, K, par, True)
        elif meth == 3: L = dpp(z, T, K, par)
        elif meth == 4: L = xquad(p, cm, pc[q], K, par)
        elif meth == 5: L = calib(rh, cm, pc[q], K, par)
        else:
            rr = p if rmode in (2,3) else (rh if rmode == 1 else z)
            L = anae(rr, cm, T, R, K, par, omega, wmode, nmode, cmode, o0, lift, rmode == 3)
        if srt: L = L[np.argsort(-z[L], kind='mergesort')]
        metrics(L, ci, sb[a0:a1], y[a0:a1], S, hn[a0:a1], prof[q], K, Hsv[q], res[q]); lists[q,:] = L
