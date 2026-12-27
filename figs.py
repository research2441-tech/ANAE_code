"""Grayscale result figures from results.json, budget.json, lab_*.json and loop_*.json."""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O, D = sys.argv[1], sys.argv[2]; R = json.load(open(f'{O}/results.json'))
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':8.6,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'xtick.major.width':.7,'ytick.major.width':.7,'legend.handlelength':2.6})
NM = dict(base='Base',mmr='MMR',eammr='EA-MMR',msd='MSD',dpp='DPP',calib='Calibrated',xquad='xQuAD',xquadu='xQuAD-U',anae='ANAE')
ST = dict(anae=dict(color='black',ls='-',marker='o',lw=1.6,mfc='black'),xquadu=dict(color='#555555',ls='--',marker='s',lw=1.1,mfc='white'),mmr=dict(color='#777777',ls='-.',marker='^',lw=1.1,mfc='white'),msd=dict(color='#777777',ls=':',marker='D',lw=1.2,mfc='white'),dpp=dict(color='#999999',ls='-',marker='v',lw=1.1,mfc='#cccccc'),calib=dict(color='#999999',ls='--',marker='P',lw=1.1,mfc='#cccccc'),base=dict(color='#333333',ls=(0,(1,1)),marker='x',lw=1.1,mfc='black'),xquad=dict(color='#999999',ls='-.',marker='X',lw=1.1,mfc='white'))
def save(f,n): f.savefig(f'{D}/{n}.png',dpi=400,bbox_inches='tight',pad_inches=.03); plt.close(f)
def top(f,ax,nc,y=1.02): h,l = ax.get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=nc,bbox_to_anchor=(.5,y),fontsize=8.2,columnspacing=1.5,handletextpad=.5)
# frontier
f,ax = plt.subplots(1,3,figsize=(7.2,2.15),gridspec_kw=dict(wspace=.42)); X = np.array(R['LG'])*100
for m in ('anae','xquadu','msd','mmr','dpp'):
    for a,j in zip(ax,(0,1,2)): Y = np.array(R['front'][m][j],float); a.plot(X,Y,label=NM[m],markevery=4,ms=4,**ST[m])
for a,t,y in zip(ax,('(a)','(b)','(c)'),('ILD','Category entropy (nats)','Mean residual gap')): a.set_xlabel('nDCG@10 loss (%)'); a.set_ylabel(y); a.set_title(t,loc='left',fontsize=9); a.set_xlim(0,6.25)
top(f,ax[0],5,.97); save(f,'front')
# tail
f,ax = plt.subplots(1,2,figsize=(7.2,2.25),gridspec_kw=dict(wspace=.3))
for m in ('base','mmr','dpp','calib','xquadu','anae'): ax[0].plot(R['th'],np.array(R['surv'][m])*100,label=NM[m],markevery=5,ms=4,**ST[m]); ax[1].plot(range(5),[x[0] for x in R['dec'][m]],label=NM[m],ms=4.4,**ST[m])
ax[0].set_xlabel('Residual gap threshold'); ax[0].set_ylabel('Lists above threshold (%)'); ax[0].set_xlim(-.01,1.02); ax[0].set_title('(a)',loc='left',fontsize=9); ax[0].axvline(.5,color='#bbbbbb',lw=.8,zorder=0)
ax[1].set_xticks(range(5),['0-25','25-50','50-75','75-90','90-100']); ax[1].set_xlabel('Entropy-gap percentile of the base list'); ax[1].set_ylabel('Entropy of the final list (nats)'); ax[1].set_title('(b)',loc='left',fontsize=9)
top(f,ax[0],6,.97); save(f,'tail')
# ablation
A = R['abl']; K = [('abl_full','Full ANAE'),('abl_no_gap','Uniform weight'),('abl_pool_entropy','Pool-entropy weight'),('abl_no_novelty','No novelty'),('abl_no_coverage','No coverage')]
f,ax = plt.subplots(1,3,figsize=(7.2,1.95),gridspec_kw=dict(wspace=.12),sharey=True); hat = [None,'////','....','\\\\\\\\','xxxx']; fc = ['#4d4d4d','white','#d9d9d9','white','#efefef']
for a,j,s,t in zip(ax,(0,1,3),(1,1,100),('(a) ILD','(b) Category entropy (nats)','(c) SCR (%)')):
    v = [A[k][0][j]*s for k,_ in K]; e = [A[k][1][j]*s for k,_ in K]; lo = {0:.885,1:1.3,3:0}[j]
    a.barh(range(len(K)),np.array(v)-lo,left=lo,color=fc,edgecolor='black',lw=.7,height=.62); 
    for i,h in enumerate(hat): a.patches[i].set_hatch(h)
    a.set_title(t,fontsize=8.8,pad=6); r = max(v)-lo; a.set_xlim(lo,lo+r*1.3)
    for i,x in enumerate(v): a.text(x+r*.03,i,f'{x:.3f}' if s==1 else f'{x:.1f}',va='center',fontsize=7.8)
ax[0].set_yticks(range(len(K)),[n for _,n in K]); ax[0].invert_yaxis(); save(f,'abl')
# sensitivity
f,ax = plt.subplots(1,2,figsize=(3.45,1.75),gridspec_kw=dict(wspace=.62)); om = [0,.1,.25,.4,.5,.6,.75,.9,1]; ky = ['abl_no_novelty','om_0.1','om_0.25','om_0.4','abl_full','om_0.6','om_0.75','om_0.9','abl_no_coverage']
AB = [json.load(open(f'{O}/abl_{b}_1.json')) for b in ('nrms','naml','lstur')]; S = [np.mean([[a[k]['met'][3],a[k]['met'][4],0,a[k]['sev']] for a in AB],0) for k in ky]; print('sens',np.round(S,4).tolist()); ax[0].plot([x[0] for x in S],[x[1] for x in S],color='black',marker='o',ms=3.6,lw=1.2)
for o,x in zip(om,S):
    if o in (0,.5,.9,1): ax[0].annotate(f'$\\omega$={o:g}',(x[0],x[1]),xytext=(4,2),textcoords='offset points',fontsize=7)
for m,mk in (('mmr','^'),('msd','D'),('xquadu','s')): P = np.mean([json.load(open(f'{O}/main_{b}_1.json'))['matched'][m]['0.02']['met'][3:5] for b in ('nrms','naml','lstur')],0); print(m,P); P = dict(ild=[P[0]],ent=[P[1]]); ax[0].plot(P['ild'][0],P['ent'][0],mk,mfc='white',mec='black',ms=5); ax[0].annotate(NM[m],(P['ild'][0],P['ent'][0]),xytext=dict(mmr=(-5,-2.5),msd=(6,-3),xquadu=(-6,-11))[m],textcoords='offset points',fontsize=7,ha=dict(mmr='right').get(m,'left'))
ax[0].set_xlabel('ILD'); ax[0].set_ylabel('Entropy (nats)'); ax[0].set_title('(a)',loc='left',fontsize=8.8); ax[0].set_xlim(.8895,.9135); ax[0].set_ylim(1.50,1.80)
ax[1].plot(om,[x[3]*100 for x in S],color='black',marker='o',ms=3.6,lw=1.2); ax[1].set_xlabel('Novelty share $\\omega$'); ax[1].set_ylabel('SCR (%)'); ax[1].set_ylim(0,None); ax[1].set_title('(b)',loc='left',fontsize=8.8); save(f,'sens')
# budget
import pandas as pd
B = json.load(open(f'{O}/budget.json')); s = pd.DataFrame(B['semi'],columns=['run','m','n','lp','lc','ep','ec']); s['vp'] = s.lp > .02; s['vc'] = s.lc > .02
f,ax = plt.subplots(1,2,figsize=(3.45,1.7),gridspec_kw=dict(wspace=.55)); g = s[s.m=='anae'].groupby('n')[['vp','vc','lp','lc']].mean()*100; x = range(len(g)); xt = ['0.5','1','2','4','8']
ax[0].plot(x,g.vp,color='#777777',ls='--',marker='s',mfc='white',ms=4,lw=1.1,label='Plug-in'); ax[0].plot(x,g.vc,color='black',marker='o',ms=4,lw=1.4,label='Certified'); ax[0].axhline(10,color='black',lw=.7,ls=':'); ax[0].text(0,11.5,'$\\delta$',fontsize=8,ha='center'); ax[0].set_ylabel('Budget overruns (%)'); ax[0].set_ylim(0,45)
ax[1].plot(x,g.lp,color='#777777',ls='--',marker='s',mfc='white',ms=4,lw=1.1); ax[1].plot(x,g.lc,color='black',marker='o',ms=4,lw=1.4); ax[1].axhline(2,color='black',lw=.7,ls=':'); ax[1].text(3.3,2.08,'budget',fontsize=7.4); ax[1].set_ylabel('Mean true loss (%)'); ax[1].set_ylim(0,2.5)
for a,t in zip(ax,('(a)','(b)')): a.set_xticks(x,xt); a.set_xlabel('Calibration users (thousands)',fontsize=7.8); a.set_title(t,loc='left',fontsize=8.8)
top(f,ax[0],2,.97); save(f,'budget')
# robustness
f,ax = plt.subplots(1,2,figsize=(3.45,1.7),gridspec_kw=dict(wspace=.55)); q = [0,.1,.2,.3,.5]; LB = [json.load(open(f'{O}/lab_{b}.json')) for b in ('nrms','naml','lstur')]
base0 = {m:np.mean([[R['main'][b][m][k][0] for k in ('ild','ent','scr','cvar')] for b in R['main']],0) for m in ('anae','xquadu')}
for m in ('anae','xquadu'):
    y = [base0[m]]+[np.mean([np.mean(l[m][str(a)],0) for l in LB],0) for a in q[1:]]; ax[0].plot(np.array(q)*100,[v[1] for v in y],label=NM[m],ms=4,**ST[m]); ax[1].plot(np.array(q)*100,[v[2]*100 for v in y],ms=4,**ST[m])
ax[0].set_ylabel('Entropy (nats)'); ax[1].set_ylabel('SCR (%)'); ax[1].set_ylim(0,None)
for a,t in zip(ax,('(a)','(b)')): a.set_xlabel('Corrupted labels (%)'); a.set_title(t,loc='left',fontsize=8.8)
top(f,ax[0],2,.97); save(f,'noise')
# loop
f,ax = plt.subplots(1,3,figsize=(7.2,1.95),gridspec_kw=dict(wspace=.42)); LP = [json.load(open(f'{O}/loop_{b}.json')) for b in ('nrms','naml')]
for m in ('base','mmr','dpp','xquadu','anae'):
    y = np.mean([np.mean(l[m],0) for l in LP],0); t = np.arange(1,y.shape[0]+1)
    for a,j in zip(ax,(0,4,2)): a.plot(t,y[:,j],label=NM[m],ms=4,markevery=2,**ST[m])
for a,t,y in zip(ax,('(a)','(b)','(c)'),('Entropy of the shown list','Entropy of the reading history','Categories seen so far')): a.set_xlabel('Round'); a.set_ylabel(y); a.set_title(t,loc='left',fontsize=9)
top(f,ax[0],5,.97); save(f,'loop')
