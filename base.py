"""Three neural base recommenders on frozen sentence embeddings. usage: base.py OUT MODEL SEED"""
import sys, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time
from datetime import datetime
O, NAME, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(1); torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
d = pickle.load(open(f'{O}/data.pkl','rb')); T = torch.tensor(np.load(f'{O}/title.npy')); A = torch.tensor(np.load(f'{O}/abs.npy'))
C = torch.tensor(d['cat']+1); S = torch.tensor(d['sub']+1); DIM, L = 128, 50
CUT = 1573689600                      # 2019-11-14 00:00
tr = [r for r in d['train'] if r[1] < CUT]; cal = [r for r in d['train'] if r[1] >= CUT]; te = d['dev']
users = {u:i+1 for i,u in enumerate(sorted({r[0] for r in tr}))}
def pad(h): h = h[-L:]; return np.r_[np.zeros(L-len(h),np.int64), h]
class Add(nn.Module):
    def __init__(s, k): super().__init__(); s.a = nn.Linear(k,k); s.q = nn.Linear(k,1,bias=False)
    def forward(s, x, m=None):
        w = s.q(torch.tanh(s.a(x))).squeeze(-1)
        if m is not None: w = w.masked_fill(~m, -1e4)
        return (w.softmax(-1).unsqueeze(-1)*x).sum(-2)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.dr = nn.Dropout(.2); s.t = nn.Linear(384,DIM)
        if NAME != 'nrms': s.c = nn.Embedding(20,DIM); s.s = nn.Embedding(300,DIM)
        if NAME == 'nrms': s.sa = nn.MultiheadAttention(DIM,8,batch_first=True); s.pool = Add(DIM)
        if NAME == 'naml': s.ab = nn.Linear(384,DIM); s.view = Add(DIM); s.pool = Add(DIM)
        if NAME == 'lstur': s.f = nn.Linear(3*DIM,DIM); s.g = nn.GRU(DIM,DIM,batch_first=True); s.u = nn.Embedding(len(users)+1,DIM,padding_idx=0)
    def news(s, i):
        t = s.dr(s.t(T[i]))
        if NAME == 'nrms': return t
        if NAME == 'naml': return s.view(torch.stack([torch.relu(t), torch.relu(s.ab(A[i])), s.c(C[i]), s.s(S[i])], -2))
        return s.f(torch.cat([torch.relu(t), s.c(C[i]), s.s(S[i])], -1))
    def user(s, hv, m, uid):
        m = m.clone(); m[:,-1] = True; hv = hv
        if NAME == 'nrms': hv = hv + s.sa(hv,hv,hv,key_padding_mask=~m,need_weights=False)[0]
        if NAME == 'lstur':
            if s.training: uid = uid*(torch.rand(len(uid))>.5)
            return s.g(hv, s.u(uid).unsqueeze(0))[0][:,-1]
        return s.pool(hv, m)
net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3)
H = torch.tensor(np.stack([pad(r[2]) for r in tr])); U = torch.tensor([users[r[0]] for r in tr])
pos = [(i,int(n)) for i,r in enumerate(tr) for n in r[3][r[4]==1] if (r[4]==0).any()]; EP, B = 3, 256
def sample(j):
    X = np.zeros((len(j),5),np.int64)
    for a,k in enumerate(j):
        i,p = pos[k]; neg = tr[i][3][tr[i][4]==0]; X[a] = np.r_[p, rng.choice(neg,4,replace=len(neg)<4)]
    return torch.tensor(X)
steps = EP*(len(pos)//B+1); st = 0; t0 = time.time()
for ep in range(EP):
    net.train(); o = rng.permutation(len(pos)); tot = 0
    for b in range(0,len(o),B):
        j = o[b:b+B]; i = torch.tensor([pos[k][0] for k in j]); h = H[i]; X = sample(j)
        v = net.news(torch.cat([h,X],1)); u = net.user(v[:,:L], h>0, U[i])
        loss = F.cross_entropy(torch.bmm(v[:,L:],u.unsqueeze(-1)).squeeze(-1), torch.zeros(len(j),dtype=torch.long))
        for g in opt.param_groups: g['lr'] = 2e-3*(1-st/steps)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()*len(j); st += 1
    print(NAME, SEED, ep, round(tot/len(o),4), round(time.time()-t0), flush=True)
net.eval(); out = {}
with torch.no_grad():
    V = torch.cat([net.news(torch.arange(k,min(k+4096,len(T)))) for k in range(0,len(T),4096)])
    for nm, R in [('cal',cal),('test',te)]:
        res = []
        for b in range(0,len(R),256):
            q = R[b:b+256]; h = torch.tensor(np.stack([pad(r[2]) for r in q])); u = net.user(V[h], h>0, torch.tensor([users.get(r[0],0) for r in q]))
            res += [(V[torch.tensor(r[3].astype(np.int64))]@u[k]).numpy() for k,r in enumerate(q)]
        out[nm] = res
        from sklearn.metrics import roc_auc_score
        print(NAME, SEED, nm, 'AUC', np.mean([roc_auc_score(r[4],s) for r,s in zip(R,res) if 0<r[4].sum()<len(r[4])]), flush=True)
pickle.dump(out, open(f'{O}/score_{NAME}_{SEED}.pkl','wb'))
torch.save(net.state_dict(), f'{O}/net_{NAME}_{SEED}.pt'); np.save(f'{O}/V_{NAME}_{SEED}.npy', V.numpy())
