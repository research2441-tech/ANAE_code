"""Flatten slates; pre-compute cosine and category-pair-standardised redundancy matrices."""
import pickle, numpy as np, sys, math
O = sys.argv[1]; KMIN = 10
d = pickle.load(open(f'{O}/data.pkl','rb')); E = np.load(f'{O}/title.npy')+np.load(f'{O}/abs.npy'); E /= np.linalg.norm(E,axis=1,keepdims=True)+1e-9
cat, sub = d['cat'], d['sub']; CUT = 1573689600
cal = [(i,r) for i,r in enumerate([r for r in d['train'] if r[1] >= CUT])]; te = list(enumerate(d['dev']))
rng = np.random.default_rng(0); u = sorted({r[0] for _,r in cal}); half = set(rng.permutation(u)[:len(u)//2])
ok = lambda r: len(r[3]) > KMIN and 0 < r[4].sum()
sp = {'tune':[x for x in cal if ok(x[1]) and x[1][0] in half], 'cert':[x for x in cal if ok(x[1]) and x[1][0] not in half], 'test':[x for x in te if ok(x[1])]}
# pair statistics of cosine similarity by category pair, tuning slates only
s0 = np.zeros((18,18)); s1 = s0.copy(); s2 = s0.copy()
for _,r in sp['tune'][:8000]:
    X = E[r[3]]; G = X@X.T; c = cat[r[3]]; i,j = np.triu_indices(len(c),1); g = G[i,j]
    for a,b in ((c[i],c[j]),(c[j],c[i])): np.add.at(s0,(a,b),1); np.add.at(s1,(a,b),g); np.add.at(s2,(a,b),g*g)
gm = s1.sum()/s0.sum(); gv = s2.sum()/s0.sum()-gm**2; k0 = 200                 # shrinkage for rare pairs
mu = (s1+k0*gm)/(s0+k0); var = (s2+k0*(gv+gm**2))/(s0+k0)-mu**2; sd = np.sqrt(var)
np.savez(f'{O}/pairstats.npz', mu=mu, sd=sd, n=s0)
for nm, R in sp.items():
    ln = np.array([len(r[3]) for _,r in R]); off = np.r_[0,np.cumsum(ln)]; so = np.r_[0,np.cumsum(ln**2)]
    S = np.lib.format.open_memmap(f'{O}/{nm}_S.npy','w+',np.float32,(int(so[-1]),)); Q = np.lib.format.open_memmap(f'{O}/{nm}_R.npy','w+',np.float32,(int(so[-1]),))
    ids = np.concatenate([r[3] for _,r in R]).astype(np.int64); y = np.concatenate([r[4] for _,r in R]); hn = np.ones(off[-1],np.float32)
    prof = np.zeros((len(R),18)); ph = np.zeros((len(R),18)); hh = np.zeros(len(R))
    for q,(_,r) in enumerate(R):
        X = E[r[3]]; G = X@X.T; c = cat[r[3]]; S[so[q]:so[q+1]] = np.clip(G,0,1).ravel(); z = (G-mu[c][:,c])/sd[c][:,c]
        Q[so[q]:so[q+1]] = (1/(1+np.exp(-1.702*z))).ravel()
        if len(r[2]):
            hn[off[q]:off[q+1]] = 1-(X@E[r[2]].T).max(1); m = np.bincount(cat[r[2]],minlength=18)
            p = m/m.sum(); ph[q] = p; prof[q, np.argsort(-m,kind='stable')[:2]] = 1; prof[q] *= m > 0; hh[q] = -(p[p>0]*np.log(p[p>0])).sum()
        else: ph[q] = np.bincount(c,minlength=18)/len(c)
    np.savez(f'{O}/{nm}.npz', off=off, soff=so, ids=ids, c=cat[ids], sb=sub[ids], y=y, hn=hn, prof=prof, ph=ph, hh=hh, src=np.array([i for i,_ in R]), user=np.array([r[0] for _,r in R]), t=np.array([r[1] for _,r in R]), hl=np.array([len(r[2]) for _,r in R]))
    print(nm, len(R), len({r[0] for _,r in R}), so[-1])
