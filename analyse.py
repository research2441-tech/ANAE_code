"""Aggregate all runs into results.json."""
import json, numpy as np, pandas as pd, os, sys
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from core import *
O = OUT; RUN = [(b,s) for b in ('nrms','naml','lstur') for s in (1,2,3) if os.path.exists(f'{O}/abl_{b}_{s}.json')]; ML = ['base']+list(SPEC); X = np.load(f'{O}/test.npz', allow_pickle=True)
_, ui = np.unique(X['user'], return_inverse=True); uc = np.bincount(ui); um = lambda x: np.bincount(ui, x)/uc; R = {}; n = np.diff(X['off']); hl = X['hl']
nw = pd.read_pickle(f'{O}/news.pkl'); TV = TfidfVectorizer(min_df=2, max_df=.3, stop_words='english', sublinear_tf=True).fit_transform(nw.title.fillna('')+' '+nw['abs'].fillna(''))
def lex(L):
    ids = X['ids'][X['off'][:-1,None]+L.astype(np.int64)]-1; K = L.shape[1]
    import scipy.sparse as sp
    P = sp.csr_matrix((np.ones(ids.size), ids.ravel(), np.arange(0,ids.size+1,K)), shape=(len(ids),TV.shape[0])); Z = P@TV; nn = np.asarray(P@np.asarray(TV.multiply(TV).sum(1)))[:,0]
    return 1-(np.asarray(Z.multiply(Z).sum(1))[:,0]-nn)/(K*(K-1))
main = {}; tail = {}; U = {}; SV = {}; ST = {}; TH = np.linspace(0,1,41); DEC = {}
for b,s in RUN:
    z = np.load(f'{O}/main_{b}_{s}.npz'); J = json.load(open(f'{O}/main_{b}_{s}.json')); g0 = z['slate_base'][:,9]; qs = np.quantile(g0,[.25,.5,.75,.9])
    for m in ML:
        r = z['slate_'+m].astype(float); g = r[:,9]; u = z[m].astype(float); sg = np.sort(g)[::-1]; lx = um(lex(z['L_'+m])); ch = np.mean([len(set(a)-set(c)) for a,c in zip(z['L_'+m][:8000],z['L_base'][:8000])])
        main.setdefault(b,{}).setdefault(m,[]).append(dict(zip(MET,u.mean(0)))|dict(scr=(g>.5).mean(),scr3=(g>.3).mean(),scr7=(g>.7).mean(),cvar=sg[:len(g)//10].mean(),lex=lx.mean(),swap=ch,loss=1-u[:,0].mean()/z['base'][:,0].astype(float).mean()))
        U.setdefault(m,[]).append(np.stack([u[:,3],u[:,4],um((g>.5).astype(float)),um(g),lx,u[:,0]],1)); SV.setdefault(m,[]).append([(g>t).mean() for t in TH])
        d = np.digitize(g0,qs); DEC.setdefault(m,[]).append([[r[d==k,4].mean(),r[d==k,3].mean(),(g[d==k]>.5).mean(),1-r[d==k,0].mean()/z['slate_base'][d==k,0].mean()] for k in range(5)])
        st = {}
        for nm,v,ed in (('pool',n,[10,20,40,80,1000]),('hist',hl,[-1,5,15,40,1000])):
            for a,c in zip(ed[:-1],ed[1:]): k = (v>a)&(v<=c); st[f'{nm}_{a}_{c}'] = [r[k,3].mean(),r[k,4].mean(),(g[k]>.5).mean(),1-r[k,0].mean()/z['slate_base'][k,0].mean(),k.mean()]
        ST.setdefault(m,[]).append(st)
av = lambda l: {k:[float(np.mean([x[k] for x in l])),float(np.std([x[k] for x in l],ddof=1) if len(l)>1 else 0)] for k in l[0]}
R['main'] = {b:{m:av(l) for m,l in v.items()} for b,v in main.items()}; R['pooled'] = {m:av([x for b in main for x in main[b][m]]) for m in ML}
R['surv'] = {m:np.mean(v,0).tolist() for m,v in SV.items()}; R['th'] = TH.tolist(); R['dec'] = {m:np.mean(v,0).tolist() for m,v in DEC.items()}
R['strata'] = {m:{k:np.mean([x[k] for x in v],0).tolist() for k in v[0]} for m,v in ST.items()}
rng = np.random.default_rng(0); A = np.mean(U['anae'],0); N = len(A); B = 2000; T = {}; pv = []
for m in ML[:-1]:
    D = A-np.mean(U[m],0); bs = np.stack([D[rng.integers(0,N,N)].mean(0) for _ in range(B)]); t = {}
    for j,k in enumerate(['ild','ent','scr','gap','lex','ndcg']):
        p = float(wilcoxon(D[:,j][D[:,j]!=0]).pvalue) if (D[:,j]!=0).any() else 1.; t[k] = dict(d=float(D[:,j].mean()),lo=float(np.quantile(bs[:,j],.025)),hi=float(np.quantile(bs[:,j],.975)),dz=float(D[:,j].mean()/D[:,j].std()),p=p)
        if k in ('ild','ent','scr'): pv.append((m,k,p))
    T[m] = t
o = sorted(range(len(pv)), key=lambda i: pv[i][2]); h = 0
for r,i in enumerate(o): h = max(h, min(1,pv[i][2]*(len(pv)-r))); T[pv[i][0]][pv[i][1]]['holm'] = h
R['test'] = T
rk = np.array([rankdata([-R0 for R0 in [main[b][m][i]['ild'] for m in ML]]) for b in main for i in range(len(main[b]['anae']))]); R['rank'] = {}
for k,sg in (('ild',-1),('ent',-1),('scr',1),('cvar',1),('ndcg5',-1)):
    M_ = np.array([[main[b][m][i][k] for m in ML[1:]] for b in main for i in range(len(main[b]['anae']))]); rk = np.array([rankdata(sg*x) for x in M_]); R['rank'][k] = dict(rank=dict(zip(ML[1:],rk.mean(0).tolist())),p=float(friedmanchisquare(*M_.T).pvalue) if len(M_)>2 else None)
# frontier
LG = np.linspace(0,.06,25); F = {}
for b,s in RUN:
    J = json.load(open(f'{O}/main_{b}_{s}.json')); n0 = J['base'][0]
    for m in SPEC:
        P = np.array(J['m'][m]['test']); l = np.maximum.accumulate(1-P[:,0]/n0); keep = np.r_[True,np.diff(l)>1e-9]
        F.setdefault(m,[]).append([np.interp(LG,l[keep],P[keep,j],right=np.nan) for j in (3,4,9,11)])
R['front'] = {m:np.mean(v,0).tolist() for m,v in F.items()}; R['LG'] = LG.tolist()
R['raw'] = {m:np.mean([json.load(open(f'{O}/main_{b}_{s}.json'))['raw'][m]['met'] for b,s in RUN],0).tolist() for m in SPEC}
R['bud'] = {e:{m:np.mean([json.load(open(f'{O}/main_{b}_{s}.json'))['matched'][m][e]['met'] for b,s in RUN],0).tolist()+[np.mean([json.load(open(f'{O}/main_{b}_{s}.json'))['matched'][m][e]['loss'] for b,s in RUN])] for m in SPEC} for e in ('0.01','0.02','0.03','0.05')}
AB = {(b,s):json.load(open(f'{O}/abl_{b}_{s}.json')) for b,s in RUN}; f = lambda d: [d['met'][3],d['met'][4],d['met'][5],d['sev'],d['cvar'],d['loss'],d['met'][11]]
R['abl'] = {k:[np.mean([f(v[k]) for v in AB.values() if k in v],0).tolist(),np.std([f(v[k]) for v in AB.values() if k in v],0,ddof=1).tolist(),sum(k in v for v in AB.values())] for k in AB[RUN[0]]}
R['abl_pair'] = {k:np.array([[np.subtract(f(v[k]),f(v['abl_full']))] for v in AB.values() if k in v])[:,0].tolist() for k in AB[RUN[0]] if k.startswith('abl')}
R['tau'] = {f'{b}_{s}':json.load(open(f'{O}/main_{b}_{s}.json'))['tau'] for b,s in RUN}; R['runs'] = RUN; json.dump(R, open(f'{O}/results.json','w'))
P = R['pooled']
for m in ML: print(m.ljust(7),' '.join(f'{k} {P[m][k][0]:.4f}' for k in ('loss','ndcg5','mrr','ild','lex','ent','cov','subcov','hhi','ope','nov','ent5','scr','cvar','swap')))
for m,t in T.items(): print(m,{k:(round(v['d'],4),round(v['lo'],4),round(v['hi'],4),round(v['dz'],2),v.get('holm')) for k,v in t.items() if k in('ild','ent','scr','lex')})
print(R['rank']); 
for k,v in R['abl'].items(): print(k.ljust(20),np.round(v[0],4),v[2])
