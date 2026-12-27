"""Category-label noise with nested corruption (the same article order at every level) and three independent draws; matched 2 % loss."""
import sys, json; from core import *
base = sys.argv[1]; O = OUT; J = json.load(open(f'{O}/main_{base}_1.json')); tau = J['tau']; X = Split('test'); z = X.scores(base,1); N0 = user_mean(X, rerank(X,z,'base',0,tau)[0][:,0]).mean(); pc = np.bincount(X.c, minlength=M)/len(X.c); nid = X.ids.max()+1; out = {}
for d in range(3):
    rng = np.random.default_rng(50+d); v = rng.random(nid); new = rng.choice(M, nid, p=pc)
    for q in (.1,.2,.3,.5):
        cu = np.where(v[X.ids] < q, new[X.ids], X.c)
        for m in ('anae','xquadu'):
            p, r, L, l = matched(X,z,m,tau,.02,N0,tol=3e-4,cu=cu); u = users(X,r).astype(float).mean(0); g = np.sort(r[:,9])[::-1]
            out.setdefault(m,{}).setdefault(str(q),[]).append([u[3],u[4],float((g>.5).mean()),float(g[:len(g)//10].mean())]); print(base,d,q,m,np.round(out[m][str(q)][-1],4),flush=True)
json.dump(out, open(f'{O}/lab_{base}.json','w'))
