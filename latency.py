"""Mean time per slate, similarity computation included, by pool size."""
import json, time; from core import *
X = np.load(f'{OUT}/test.npz', allow_pickle=True); T = json.load(open(f'{OUT}/main_nrms_1.json')); tau = T['tau']; E = np.load(f'{OUT}/title.npy')+np.load(f'{OUT}/abs.npy'); E /= np.linalg.norm(E,axis=1,keepdims=True)+1e-9
sc = pickle.load(open(f'{OUT}/score_nrms_1.pkl','rb'))['test']; z = np.concatenate([sc[i] for i in X['src']]).astype(float); rng = np.random.default_rng(0); res = {}; XC, XS, XI = X['c'], X['sb'], X['ids']; off = X['off']; pool = np.arange(len(X['ids']))
for n in (25,50,100,200,300):
    Q = 1500; I = np.stack([rng.integers(0, len(pool), n) for _ in range(Q)]); ids = XI[I]; c = XC[I]; t = time.perf_counter()
    S = [np.clip(E[i]@E[i].T,0,1) for i in ids]; ts = (time.perf_counter()-t)/Q*1e6; Sf = np.concatenate([s.ravel() for s in S]).astype(np.float32); o = np.arange(Q+1)*n; so = np.arange(Q+1)*n*n
    r = np.empty((Q,len(MET))); L = np.empty((Q,K),np.int64); ph = np.full((Q,M),1/M); Hs = np.array([attainable(x,K) for x in c]); y = np.ones(Q*n,np.int64); hn = np.ones(Q*n,np.float32); prof = np.zeros((Q,M))
    for m in ('base','mmr','msd','dpp','xquadu','calib','anae'):
        b = []
        for rep in range(7):
            t = time.perf_counter(); run(METH[SPEC[m][0]] if m != 'base' else 0, o, so, z[I].ravel(), c.ravel(), c.ravel(), XS[I].ravel(), y, Sf, Sf, Sf, hn, prof, ph, K, .3 if m != 'anae' else .02, tau, .5, 1, 4, 3, 3, np.ones(M), Hs, np.ones(Q), True, r, L); b.append(time.perf_counter()-t)
        res.setdefault(m,{})[n] = float(np.median(b[1:])/Q*1e6)
    res.setdefault('sim',{})[n] = ts; print(n,{k:round(v[n],1) for k,v in res.items()},flush=True)
json.dump(res, open(f'{OUT}/latency.json','w'))
