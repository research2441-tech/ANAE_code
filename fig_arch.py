"""Schematic figures (grayscale)."""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':8.5})
D = sys.argv[1]
def box(ax,x,y,w,h,t,fc='white',lw=.9,fs=7.3,b=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.06',fc=fc,ec='black',lw=lw)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,fontweight='bold' if b else None,linespacing=1.25)
def arr(ax,pts,ls='-',lw=.95):
    for a,b in zip(pts[:-2],pts[1:-1]): ax.plot([a[0],b[0]],[a[1],b[1]],color='black',lw=lw,ls=ls,solid_capstyle='butt')
    a,b=pts[-2:]
    if ls!='-':
        n=np.hypot(b[0]-a[0],b[1]-a[1]); u=((b[0]-a[0])/n,(b[1]-a[1])/n); m=(b[0]-.2*u[0],b[1]-.2*u[1]); ax.plot([a[0],m[0]],[a[1],m[1]],color='black',lw=lw,ls=ls); a=(b[0]-.21*u[0],b[1]-.21*u[1]); ls='-'
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=lw,ls=ls,color='black',shrinkA=0,shrinkB=0,mutation_scale=9))
# ---- architecture
fig,ax=plt.subplots(figsize=(7.2,3.72)); ax.set_xlim(0,14.4); ax.set_ylim(0,7.5); ax.axis('off')
ax.add_patch(Rectangle((.1,2.45),14.2,4.97,fc='#f6f6f6',ec='#777777',lw=.7)); ax.add_patch(Rectangle((.1,.1),14.2,2.1,fc='white',ec='#777777',lw=.7,ls=(0,(4,2))))
ax.text(.28,7.1,'Online path, executed for every slate',fontsize=8.4,style='italic',va='center'); ax.text(.28,1.93,'Offline path, executed once per calibration window',fontsize=8.4,style='italic',va='center')
X=[.35,3.2,6.05,8.9,11.6]; W=2.3
g='#cfcfcf'
box(ax,X[0],5.25,W,1.2,'Candidate pool $C_q$\nand reading history'); box(ax,X[1],5.25,W,1.2,'Base recommender\n(NRMS, NAML\nor LSTUR)','#ececec'); box(ax,X[2],5.25,W,1.2,'Relevance price $p_{q,i}$\n(slate softmax)'); box(ax,X[3],5.25,2.15,1.2,'Greedy selector\n(one per step)',g,1.3,b=True); box(ax,X[4],5.25,W,1.2,'Relevance ordering\nand top-$K$ list')
box(ax,X[1],3.0,W,1.2,'Entropy-gap\nweight $g_q$',g,1.3); box(ax,X[2],3.0,W,1.2,'Novelty\nincrement $\\nu(i\\,|\\,S)$',g,1.3); box(ax,X[3],3.0,2.15,1.2,'Coverage\nincrement $e(i\\,|\\,S)$',g,1.3); box(ax,X[4],3.0,W,1.2,'Selected set $S$\n(running state)')
for u,v in ((X[0]+W,X[1]),(X[1]+W,X[2]),(X[2]+W,X[3]),(X[3]+2.15,X[4])): arr(ax,[(u,5.85),(v,5.85)])
arr(ax,[(4.35,5.25),(4.35,4.2)])                                   # base list -> gap
arr(ax,[(5.5,3.3),(5.78,3.3),(5.78,4.86),(9.15,4.86),(9.15,5.25)])    # gap -> selector
arr(ax,[(7.2,4.2),(7.2,4.53),(9.65,4.53),(9.65,5.25)])               # novelty -> selector
arr(ax,[(10.15,4.2),(10.15,5.25)])                                   # coverage -> selector
arr(ax,[(10.75,5.25),(10.75,4.7),(12.75,4.7),(12.75,4.2)])           # selector -> state
dl=(0,(4,2)); arr(ax,[(X[4],3.6),(X[3]+2.15,3.6)],dl); arr(ax,[(12.75,3.0),(12.75,2.72),(7.2,2.72),(7.2,3.0)],dl)
box(ax,.35,.42,2.6,1.15,'Calibration users\n(disjoint, earlier day)'); box(ax,3.7,.42,2.7,1.15,'Shortfall $D_u(\\theta_j)$\nalong the strength grid'); box(ax,7.15,.42,2.6,1.15,'Betting test of the\nbudget null $H_j$',g,1.3); box(ax,10.5,.42,2.4,1.15,'Certified strength $\\hat{\\theta}$')
for u,v in ((2.95,3.7),(6.4,7.15),(9.75,10.5)): arr(ax,[(u,.995),(v,.995)])
arr(ax,[(12.9,.995),(14.12,.995),(14.12,6.85),(9.97,6.85),(9.97,6.45)],dl); ax.text(12.0,6.93,'certified $\\hat{\\theta}$',fontsize=7.4,ha='center',va='bottom')
fig.savefig(f'{D}/arch.png',dpi=400,bbox_inches='tight',pad_inches=.03)
# ---- entropy gap worked example
def H(c): c=np.array(c,float); p=c[c>0]/c.sum(); return -(p*np.log(p)).sum()
fig,ax=plt.subplots(1,3,figsize=(7.2,1.95),sharey=False,gridspec_kw=dict(wspace=.42)); cat=['news','sports','finance','travel','health','food']
A=dict(pool=[14,9,3,2,1,1],base=[8,2,0,0,0,0]); att=[3,2,2,1,1,1]
def fill(p,K):
    f=[0]*len(p)
    for _ in range(K):
        j=min((x for x in range(len(p)) if f[x]<p[x]),key=lambda x:f[x]); f[j]+=1
    return f
att=fill(A['pool'],10)
for a,(t,v,h,fc) in zip(ax,[('(a) Candidate pool, 30 articles',A['pool'],None,'white'),(f'(b) Base top-10, $H$ = {H(A["base"]):.2f}',A['base'],'////','#bdbdbd'),(f'(c) Level filling, $H^*$ = {H(att):.2f}',att,None,'#6b6b6b')]):
    a.bar(range(6),v,color=fc,edgecolor='black',lw=.8,hatch=h,width=.68); a.set_xticks(range(6),cat,rotation=35,ha='right',fontsize=7.6); a.set_title(t,fontsize=8.6,pad=7); a.set_ylabel('articles'); a.set_ylim(0,max(v)*1.22); a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5,integer=True))
    for s in('top','right'): a.spines[s].set_visible(False)
    for i,x in enumerate(v): a.text(i,x+max(v)*.03,str(x),ha='center',va='bottom',fontsize=7.4)
print('gap example',H(A['base']),H(att),1-H(A['base'])/H(att),att)
fig.savefig(f'{D}/gap.png',dpi=400,bbox_inches='tight',pad_inches=.03)
