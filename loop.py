"""Closed-loop exposure simulation. Recommender: BASE (user state updated by clicks). Click simulator: an LSTUR model of another seed with the logged history frozen."""
import sys, json, pickle, numpy as np
from core import *
base = sys.argv[1]; O = OUT; NU, NP, TT, KK = int(sys.argv[2]) if len(sys.argv) > 2 else 3000, 100, 15, 10
import types, torch
torch.set_num_threads(1)
def load(name, seed):
    src = open(__file__.replace('loop.py','base.py')).read().split("H = torch.tensor(np.stack")[0]
    ns = {'__name__':'x'}; av = sys.argv; sys.argv = ['base.py', O, name, str(seed)]; exec(src, ns); sys.argv = av
    n = ns['Net'](); n.load_state_dict(torch.load(f'{O}/net_{name}_{seed}.pt')); n.eval(); V = torch.tensor(np.load(f'{O}/V_{name}_{seed}.npy')); return n, V, ns
rec, VR, ns = load(base, 1); sim, VS, _ = load('lstur', 2); d = ns['d']; cat = d['cat']; sub = d['sub']; ns.pop('tr'); 
emb = np.load(f'{O}/title.npy')+np.load(f'{O}/abs.npy'); emb /= np.linalg.norm(emb,axis=1,keepdims=True)+1e-9
main = json.load(open(f'{O}/main_{base}_1.json')); tau = main['tau']
from collections import Counter
cn = Counter(); [cn.update(r[3].tolist()) for r in d['dev']]; art = np.array(list(cn)); w = np.array([cn[a] for a in art],float); w /= w.sum()
seen = {}; [seen.setdefault(r[0], r) for r in d['dev'] if len(r[2]) >= 5]; ul = sorted(seen)
def vec(net, V, H):
    h = torch.tensor(H); 
    with torch.no_grad(): return net.user(V[h], h > 0, torch.zeros(len(h),dtype=torch.long)).numpy()
pad = lambda h: np.r_[np.zeros(max(0,50-len(h)),np.int64), h[-50:]]
def ent(c, k): 
    n = np.stack([np.bincount(x[x>=0],minlength=M) for x in c]).astype(float); p = n/np.maximum(n.sum(1,keepdims=True),1); return -np.where(p>0,p*np.log(np.maximum(p,1e-12)),0).sum(1)
POL = ['base','mmr','msd','dpp','xquadu','anae']; res = {}
for rs in range(3):
    rng = np.random.default_rng(100+rs); us = rng.permutation(len(ul))[:NU]; H0 = np.stack([pad(seen[ul[i]][2].astype(np.int64)) for i in us]); us_s = vec(sim, VS, H0)
    pools = np.stack([[rng.choice(len(art), NP, replace=False, p=w) for _ in range(NU)] for t in range(TT)]); pools = art[pools]; coin = rng.random((TT,NU,NP))
    z0 = np.einsum('ud,upd->up', us_s, VS.numpy()[pools[0]]); bias = np.quantile(z0, .5)   # median article is clicked with probability .5*examination*.3
    for pol in POL:
        H = [list(h[h>0]) for h in H0]; par = 0 if pol == 'base' else main['matched'][pol]['0.02']['par']; cum = [set() for _ in range(NU)]; tr = []
        ec = np.zeros((NU,M)); clicks = np.zeros(NU)
        for t in range(TT):
            P = pools[t]; q = vec(rec, VR, np.stack([pad(np.array(h)) for h in H])); z = np.einsum('ud,upd->up', q, VR.numpy()[P]).astype(np.float64)
            E = emb[P]; S = np.clip(np.einsum('uad,ubd->uab',E,E),0,1).astype(np.float32).ravel(); off = np.arange(NU+1)*NP; so = np.arange(NU+1)*NP*NP; c = cat[P].ravel()
            r = np.empty((NU,len(MET))); L = np.empty((NU,KK),np.int64); y = np.ones(NU*NP,np.int64); hn = np.ones(NU*NP,np.float32); u = np.full((NU,M),1/M); Hs = np.array([attainable(cat[p],KK) for p in P])
            run(0 if pol=='base' else METH[SPEC[pol][0]], off, so, z.ravel(), c, c, sub[P].ravel(), y, S, S, S, hn, np.zeros((NU,M)), u, KK, float(par), tau, .5, 1, 4, 3, 3, np.ones(M), Hs, np.ones(NU), True, r, L)
            G = np.take_along_axis(P, L, 1); zs = np.einsum('ud,upd->up', us_s, VS.numpy()[G])-bias
            pr = .6/(1+np.exp(-zs))*.85**np.arange(KK); hit = np.take_along_axis(coin[t], L, 1) < pr; clicks += hit.sum(1)
            for i in range(NU): cum[i].update(cat[G[i]].tolist()); H[i] += G[i][hit[i]].tolist()
            np.add.at(ec, (np.repeat(np.arange(NU),KK), cat[G].ravel()), 1); pe = ec/ec.sum(1,keepdims=True)
            hc = np.stack([np.where(pad(np.array(h))>0, cat[pad(np.array(h))], -1) for h in H])
            tr.append([r[:,4].mean(), r[:,3].mean(), np.mean([len(x) for x in cum]), -np.where(pe>0,pe*np.log(np.maximum(pe,1e-12)),0).sum(1).mean(), ent(hc,50).mean(), hit.sum(1).mean(), (1-r[:,9]).mean()])
        res.setdefault(pol,[]).append(tr); print(base, rs, pol, np.round(tr[0],3), np.round(tr[-1],3), 'clicks', clicks.mean().round(2), flush=True)
json.dump(res, open(f'{O}/loop_{base}.json','w'))
