from pathlib import Path
import numpy as np,pandas as pd,json
R=Path(__file__).resolve().parent
def ci(g,col):
 g=g.reset_index(drop=True);x=g[col].to_numpy();rng=np.random.default_rng(97441)
 v=np.concatenate([rng.choice(c.index,(10000,len(c)),replace=True) for k,c in g.groupby('cell')],axis=1)
 return [float(x.mean()),*np.quantile(x[v].mean(axis=1),[.025,.975]).tolist()]
if __name__=='__main__':
 a=pd.read_csv(R/'instances.csv'); a=a[a.domain=='Scheduling'];b=pd.read_csv(R/'external_instances.csv')
 d={}
 for k,g in [(f'G{i}',a[a.bank==i].copy()) for i in [0,1]]+[(str(i),b[b.n==i].copy()) for i in [40,50,100]]:
    for j in ['foreign','weak','periodic']:g['hit_'+j]=100*(g.live_hit-g[j+'_hit'])
    d[k]={j:ci(g,'hit_'+j) for j in ['foreign','weak','periodic']}
 (R/'hit_intervals.json').write_text(json.dumps(d,indent=2));print(d)
