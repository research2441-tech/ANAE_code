"""Relevance-budget study: (a) next-day transfer of plug-in, certified and block-certified settings; (b) violation frequency under repeated sampling."""
import json, glob, os, numpy as np
from core import *; from certify import *
C = Split('cert'); O = OUT; X = np.load(f'{O}/test.npz', allow_pickle=True); q = np.quantile(C.t, [1/3,2/3]); blk = np.digitize(C.t, q); ME = ['mmr','msd','dpp','xquadu','calib','anae']; EPS = [.01,.02,.03,.05]; DEL = .1
def um(x, m): c = np.bincount(C.ui[m], minlength=len(C.uc)); s = np.bincount(C.ui[m], x[m], minlength=len(C.uc)); k = c > 0; return s[k]/c[k]
def pick(N0s, Ns, e, rng, mode):
    j = 0
    for g in range(1, len(Ns)):
        parts = [np.ones(C.n,bool)] if mode != 'block' else [blk == b for b in range(3)]; ok = True
        for p in parts:
            D = shortfall(um(N0s,p), um(Ns[g],p), e)
            if mode == 'plug': ok = D.mean() <= 0
            else: ok = bet_pvalue(D[rng.permutation(len(D))], -1., 1.-e, DEL) <= DEL
            if not ok: break
        if not ok: break
        j = g
    return j
res = dict(transfer=[], semi=[]); files = sorted(glob.glob(f'{O}/main_*_?.npz'))
for f in files:
    tag = os.path.basename(f)[5:-4]; z = np.load(f); J = json.load(open(f[:-3]+'json')); b0 = z['base'][:,0].astype(float); N0c = z['cert_base'].astype(float); rng = np.random.default_rng(3)
    for m in ME:
        Nc = z['cert_'+m].astype(float); T = J['m'][m]['test']; 
        for e in EPS:
            for mode in ('plug','cert','block'):
                j = pick(N0c, Nc, e, rng, mode); res['transfer'].append(dict(run=tag, m=m, eps=e, mode=mode, j=j, loss=1-T[j][0]/J['base'][0], ild=T[j][3], ent=T[j][4]))
    if tag in ('nrms_1','naml_1','lstur_1'):
        for m in ('mmr','msd','dpp','xquadu','anae'):
            nd = z['nd_'+m].astype(float); true = 1-nd.mean(1)/b0.mean()
            for n in (500,1000,2000,4000,8000):
                for r in range(200):
                    i = rng.integers(0, len(b0), n); N0, N = b0[i], nd[:,i]
                    a = plugin(N0, N, .02); c = certify(N0, N, .02, DEL, rng); res['semi'].append((tag, m, n, true[a], true[c], J['m'][m]['test'][a][4], J['m'][m]['test'][c][4]))
    print(tag, flush=True)
json.dump(res, open(f'{O}/budget.json','w'))
import pandas as pd
d = pd.DataFrame(res['transfer']); d['viol'] = d.loss > d.eps; print(d.groupby(['eps','mode'])[['viol','loss','ent']].mean()); print(d[d.m=='anae'].groupby(['eps','mode'])[['viol','loss','ent','ild']].mean())
s = pd.DataFrame(res['semi'], columns=['run','m','n','lp','lc','ep','ec']); s['vp'] = s.lp > .02; s['vc'] = s.lc > .02; print(s.groupby(['m','n'])[['vp','vc','lp','lc','ep','ec']].mean().to_string())
