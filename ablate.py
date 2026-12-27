"""Component removal, sensitivity and robustness for one (base, seed), all at a matched 2 % nDCG@10 loss on the test day."""
import sys, json, time; from core import *
base, seed = sys.argv[1], int(sys.argv[2]); O = OUT; E = .02
T = Split('tune'); zt = T.scores(base,seed); tau = fit_tau(T,zt); lift = lift_of(T, rerank(T,zt,'base',0,tau)[1]); del T
X = Split('test', kd=True); z = X.scores(base,seed); N0 = user_mean(X, rerank(X,z,'base',0,tau)[0][:,0]).mean(); out = {}
def go(name, m='anae', hi=None, t=tau, **kw):
    p, r, L, l = matched(X,z,m,t,E,N0,hi=hi,tol=2e-4,**kw); u = users(X,r).astype(float).mean(0); g = np.sort(r[:,9])[::-1]; out[name] = dict(par=p,loss=l,met=u.tolist(),sev=float((g > .5).mean()),cvar=float(g[:len(g)//10].mean())); print(base,seed,name,'%.4f | ild %.4f ent %.4f sev %.4f cvar %.4f'%(l,u[3],u[4],out[name]['sev'],out[name]['cvar']),flush=True); return u
V = {'full':{}, 'no_gap':dict(w=0), 'pool_entropy':dict(w=2), 'no_novelty':dict(omega=0.), 'no_coverage':dict(omega=1.), 'logodds':dict(rm=0,hi=20.), 'minmax':dict(rm=1,hi=8.), 'no_discount':dict(rm=2,hi=.12),
     'no_sort':dict(srt=False), 'maxsim':dict(nm=0), 'standardised':dict(nm=1), 'harmonic':dict(cm=0), 'lift':dict(cm=1,lift=lift)}
for k,v in V.items(): go('abl_'+k, **v)
if seed == 1:
  for om in (.1,.25,.4,.6,.75,.9): go(f'om_{om}', omega=om)
  for q in (.5,.75,1.5,2.): go(f'tau_{q}', t=tau*q)
if seed == 1:
    rng = np.random.default_rng(7); pc = np.bincount(X.c, minlength=M)/len(X.c); ids = np.arange(X.ids.max()+1)
    emb = np.load(f'{O}/title.npy')+np.load(f'{O}/abs.npy'); emb /= np.linalg.norm(emb,axis=1,keepdims=True)+1e-9
    for q in (.1,.2,.3,.5):                       # mislabelled articles, article level
        flip = rng.random(len(ids)) < q; new = rng.choice(M, len(ids), p=pc); cu = np.where(flip[X.ids], new[X.ids], X.c)
        for m in ('anae','xquadu','calib'): go(f'lab_{q}_{m}', m, cu=cu)
    for q in (.5,1.,2.):                          # additive embedding noise with norm ratio q
        G = emb+rng.normal(size=emb.shape).astype(np.float32)*q/np.sqrt(384); G /= np.linalg.norm(G,axis=1,keepdims=True); Su = np.empty_like(X.S)
        for i in range(X.n): a = G[X.ids[X.off[i]:X.off[i+1]]]; Su[X.soff[i]:X.soff[i+1]] = np.clip(a@a.T,0,1).ravel()
        for m in ('anae','msd','mmr','dpp'): go(f'emb_{q}_{m}', m, Su=Su)
json.dump(out, open(f'{O}/abl_{base}_{seed}.json','w'))
