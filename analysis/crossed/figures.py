from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parent
def save(f,n):
 (R/'figures').mkdir(exist_ok=True);f.savefig(R/'figures'/f'Fig{n}.jpeg',dpi=600,bbox_inches='tight',pil_kwargs={'quality':95,'subsampling':0});plt.close(f)
def main():
 plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
 df=pd.read_csv(R/'raw_external/orl40_001.csv',dtype={'actions':str});f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.85),gridspec_kw={'width_ratios':[1,.95]},layout='constrained')
 l=df[df.donor==-1].sort_values('row');v=np.array([list(map(int,x)) for x in l.actions]);a.imshow(v,aspect='auto',origin='lower',cmap='Greys',interpolation='nearest',vmin=0,vmax=1)
 a.set(xlabel='Iteration (0–159)',ylabel='Donor seed index',yticks=[0,5,10,15],title='a   Recorded strong moves')
 grid=df[df.donor.between(0,15)].sort_values(['row','donor']).final.to_numpy().reshape(16,16);x=grid-grid.mean(axis=1,keepdims=True);q=max(abs(x.min()),abs(x.max()),1)
 im=b.imshow(x,origin='lower',cmap='PuOr_r',vmin=-q,vmax=q)
 b.scatter(range(16),range(16),s=11,facecolor='none',edgecolors='#111111',lw=.65);b.set(xlabel='Donor seed index',ylabel='Recipient seed index',xticks=[0,5,10,15],yticks=[0,5,10,15],title='b   Terminal cost by pairing')
 f.colorbar(im,ax=b,shrink=.83,label='Difference from row mean');save(f,1)
 import json
 hit=json.loads((R/'hit_intervals.json').read_text());labels=['Generated, bank A','Generated, bank B','OR-Library, 40 jobs','OR-Library, 50 jobs','OR-Library, 100 jobs']
 f,(a,b)=plt.subplots(1,2,figsize=(7.25,2.85),sharey=True,layout='constrained');ys=np.arange(5)[::-1]
 for ax,key,nm,col in [(a,'weak','a   Live minus no kick','#205b79'),(b,'foreign','b   Live minus transferred kicks','#ad501c')]:
  vals=np.array([hit[k][key] for k in ['G0','G1','40','50','100']]);ax.axvline(0,color='.55',lw=.9,ls='--')
  for y,(m,lo,hi) in zip(ys,vals):ax.plot([lo,hi],[y,y],color=col,lw=2);ax.plot(m,y,'o',color=col,ms=5)
  ax.set(yticks=ys,yticklabels=labels,title=nm,xlabel='Target-hit difference (points)',ylim=(-.6,4.6))
 save(f,2)
 # Distribution of actual individual-instance differences; no shape smoothing at zero.
 f,axs=plt.subplots(1,2,figsize=(7.25,2.8),layout='constrained')
 a=pd.read_csv(R/'instances.csv'); n=pd.read_csv(R/'near_instances.csv'); ext=pd.read_csv(R/'external_instances.csv')
 groups=[[(a[(a.bank==0)&(a.domain=='Routing')].delta,'Uniform A'),(a[(a.bank==1)&(a.domain=='Routing')].delta,'Uniform B'),(n.delta,'Candidate list')],[(ext[ext.n==k].native,f'{k} jobs') for k in (40,50,100)]]
 for ax,gs,title,xlab in zip(axs,groups,['a   Routing','b   OR-Library scheduling'],['Difference (% of optimum)','Difference (weighted tardiness units)']):
  for (v,lab),c,ls in zip(gs,['#1d5777','#aa4b20','#3c7851'],['-','--',':']):
   vals=np.sort(v);ax.step(vals,np.arange(1,len(v)+1)/len(v),where='post',label=lab,color=c,lw=1.6,ls=ls)
  ax.axvline(0,color='.55',lw=.8);ax.set_xscale('symlog',linthresh=.01 if ax==axs[0] else 1);ax.set(xlabel=xlab,ylabel='Fraction of instances',ylim=(0,1.05),title=title);ax.legend(fontsize=7,loc='lower right',frameon=False)
 save(f,3)
if __name__=='__main__':main()
