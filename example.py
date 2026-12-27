"""Worked example: earliest test impression with base gap above 0.7 and 40 to 60 candidates."""
import sys, json; from core import *
base = sys.argv[1] if len(sys.argv) > 1 else 'nrms'
X = Split('test'); z = X.scores(base,1); J = json.load(open(f'{OUT}/main_{base}_1.json')); tau = J['tau']
names = {v:k for k,v in pickle.load(open(f'{OUT}/data.pkl','rb'))['cid'].items()}; g = MET.index('gap'); n = np.diff(X.off); out = {}
R = {m: rerank(X, z, m, 0 if m == 'base' else J['matched'][m]['0.02']['par'], tau) for m in ('base','mmr','xquadu','anae')}
c = np.flatnonzero((R['base'][0][:,g] > .7) & (n >= 40) & (n <= 60)); i = int(c[np.argmin(X.t[c])]); a, b = X.off[i], X.off[i+1]
p = np.exp((z[a:b]-z[a:b].max())/tau); p /= p.sum()
for m,(r,L) in R.items(): out[m] = [[names[int(X.c[a+k])], round(100*float(p[k]),1), int(X.y[a+k])] for k in L[i]]; out['gap_'+m] = round(float(r[i,g]),2)
json.dump(out, open(f'{OUT}/example_check.json' if '--check' in sys.argv else f'{OUT}/example.json','w'))
