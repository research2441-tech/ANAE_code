"""List lengths 5 and 20 at a matched 2 % loss of nDCG@K (seed 1 of each recommender). Slates with more than K candidates."""
import json; import core; from core import *
out = {}
for KK in (5,20):
    X = Split('test', K=KK); n = np.diff(X.off); k = np.flatnonzero(n > KK); it = np.concatenate([np.arange(X.off[i],X.off[i+1]) for i in k]); im = [np.arange(X.soff[i],X.soff[i+1]) for i in k] if KK > 10 else None
    if im is not None:
        X.S = np.concatenate([X.S[X.soff[i]:X.soff[i+1]] for i in k]); X.R = X.S; X.off = np.r_[0,np.cumsum(n[k])]; X.soff = np.r_[0,np.cumsum(n[k]**2)]
        for a in ('ids','c','sb','y','hn'): setattr(X,a,getattr(X,a)[it])
        for a in ('prof','ph','Hs','Hp','uni','user'): setattr(X,a,getattr(X,a)[k])
        X.n = len(k); _, X.ui = np.unique(X.user, return_inverse=True); X.uc = np.bincount(X.ui)
    for b in ('nrms','naml','lstur'):
        J = json.load(open(f'{OUT}/main_{b}_1.json')); tau = J['tau']; sc = pickle.load(open(f'{OUT}/score_{b}_1.pkl','rb'))['test']; z = np.concatenate([sc[i] for i in X.src]).astype(float)
        if im is not None: z = z[it]
        r0 = rerank(X,z,'base',0,tau)[0]; N0 = user_mean(X,r0[:,0]).mean()
        for m in ('base','mmr','msd','xquadu','anae'):
            r, l = (r0,0.) if m == 'base' else matched(X,z,m,tau,.02,N0,tol=2e-4,hi=1.0 if m=='anae' else None)[1::2]
            u = users(X,r).astype(float).mean(0); g = r[:,9]; out.setdefault(str(KK),{}).setdefault(m,[]).append([u[3],u[4],float((g>.5).mean()),l,X.n,u[0]]); print(KK,b,m,np.round(out[str(KK)][m][-1],4),flush=True)
json.dump(out, open(f'{OUT}/listlen.json','w'))
