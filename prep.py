"""Parse MIND-small, encode news text, and store compact arrays."""
import sys, numpy as np, pandas as pd, torch, pickle
from transformers import AutoTokenizer, AutoModel
D, O = sys.argv[1], sys.argv[2]
cols = ['nid','cat','sub','title','abs','url','te','ae']
nw = pd.concat([pd.read_csv(f'{D}/{s}/news.tsv', sep='\t', header=None, names=cols, quoting=3) for s in ['train','dev']]).drop_duplicates('nid').reset_index(drop=True)
nw['abs'] = nw['abs'].fillna('')
cid = {c:i for i,c in enumerate(sorted(nw['cat'].unique()))}; sid = {c:i for i,c in enumerate(sorted(nw['sub'].unique()))}
idx = {n:i+1 for i,n in enumerate(nw.nid)}          # 0 = padding
cat = np.r_[-1, nw['cat'].map(cid)].astype(np.int64); sub = np.r_[-1, nw['sub'].map(sid)].astype(np.int64)
def parse(s):
    b = pd.read_csv(f'{D}/{s}/behaviors.tsv', sep='\t', header=None, names=['id','u','t','h','c'], quoting=3)
    b['t'] = pd.to_datetime(b.t, format='%m/%d/%Y %I:%M:%S %p')
    out = []
    for u,t,h,c in zip(b.u,b.t,b.h,b.c):
        h = [idx[x] for x in h.split()] if isinstance(h,str) else []
        c = [x.rsplit('-',1) for x in c.split()]
        out.append((u, t.value//10**9, np.array(h[-50:],np.int32), np.array([idx[a] for a,_ in c],np.int32), np.array([int(y) for _,y in c],np.int8)))
    return out
pickle.dump(dict(train=parse('train'), dev=parse('dev'), cat=cat, sub=sub, cid=cid, sid=sid), open(f'{O}/data.pkl','wb'))
nw.to_pickle(f'{O}/news.pkl')
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(f'{D}/mini'); m = AutoModel.from_pretrained(f'{D}/mini').eval()
def enc(txt, L):
    order = np.argsort([len(t) for t in txt]); E = np.zeros((len(txt),384),np.float32)
    with torch.inference_mode():
        for i in range(0,len(txt),128):
            j = order[i:i+128]; b = tok([txt[k] for k in j], padding=True, truncation=True, max_length=L, return_tensors='pt')
            h = m(**b).last_hidden_state; w = b.attention_mask[...,None].float()
            E[j] = torch.nn.functional.normalize((h*w).sum(1)/w.sum(1),dim=1).numpy()
    return np.vstack([np.zeros((1,384),np.float32),E])
np.save(f'{O}/title.npy', enc(nw.title.tolist(),32)); print('title')
np.save(f'{O}/abs.npy', enc([a[:400] if a else ' ' for a in nw['abs']],64)); print('done')
