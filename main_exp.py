"""Main benchmark for one (base, seed). Calibration: 14 Nov (users disjoint from tuning). Test: 15 Nov."""
import sys, json, time; from core import *
if __name__ == '__main__':
    base, seed = sys.argv[1], int(sys.argv[2]); t0 = time.time(); O = OUT
    T = Split('tune'); tau = fit_tau(T, T.scores(base,seed)); del T
    C, X = Split('cert'), Split('test'); zc, zx = C.scores(base,seed), X.scores(base,seed)
    c0 = rerank(C,zc,'base',0,tau)[0]; b, Lb = rerank(X,zx,'base',0,tau); UB = users(X,b); N0 = float(UB[:,0].astype(float).mean())
    sv = dict(base=UB, L_base=Lb.astype(np.int16), slate_base=b.astype(np.float32), cert_base=c0[:,0].astype(np.float32)); out = dict(tau=tau, base=UB.astype(float).mean(0).tolist(), m={}, matched={}, raw={})
    for m in SPEC:
        g = grid(m); sv['cert_'+m] = np.stack([rerank(C,zc,m,p,tau)[0][:,0] for p in g]).astype(np.float32); mean = []; nd = []
        for p in g: u = users(X, rerank(X,zx,m,p,tau)[0]); mean.append(u.astype(float).mean(0).tolist()); nd.append(u[:,0])
        sv['nd_'+m] = np.stack(nd); out['m'][m] = dict(grid=g.tolist(), test=mean); out['matched'][m] = {}
        for e in (.01,.02,.03,.05):
            p, r, L, l = matched(X,zx,m,tau,e,N0); u = users(X,r); out['matched'][m][str(e)] = dict(par=p, loss=l, met=u.astype(float).mean(0).tolist())
            if e == .02: sv[m] = u; sv['L_'+m] = L.astype(np.int16); sv['slate_'+m] = r.astype(np.float32)
        p, r, L, l = matched(X,zx,m,tau,.02,N0,srt=False); out['raw'][m] = dict(par=p, loss=l, met=users(X,r).astype(float).mean(0).tolist())
        v = out['matched'][m]['0.02']; print(base,seed,m,'loss %.4f ild %.4f ent %.4f cov %.3f e5 %.3f | raw ild %.4f ent %.4f'%(v['loss'],v['met'][3],v['met'][4],v['met'][5],v['met'][11],out['raw'][m]['met'][3],out['raw'][m]['met'][4]),round(time.time()-t0),flush=True)
    json.dump(out, open(f'{O}/main_{base}_{seed}.json','w')); np.savez(f'{O}/main_{base}_{seed}.npz', **sv)
