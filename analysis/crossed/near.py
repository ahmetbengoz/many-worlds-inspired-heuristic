from pathlib import Path
import numpy as np,pandas as pd, subprocess, concurrent.futures,sys,csv,json
from prepare import matrix
from analyse import intervals
R=Path(__file__).resolve().parent
def run(x):
 n=int(x['n']);name=x['name']; subprocess.run([str(R/'cross'),name,str(n),x['opt'],'T',str(R),'3'],check=True)
 d=pd.read_csv(R/'raw_near'/(name+'.csv'),dtype={'actions':str,'trigger':str});m=matrix(R/'tsp'/x['file']);opt=int(x['opt']);a=np.array([np.fromstring(s,sep=':',dtype=int) for s in d.sequence]);assert (np.sort(a,axis=1)==np.arange(n)).all() and np.array_equal(d.final,m[a,np.roll(a,-1,axis=1)].sum(axis=1))
 l=d[d.donor==-1].sort_values('row').reset_index(drop=True);c=d[d.donor.between(0,15)];s=c[c.row==c.donor].sort_values('row').reset_index(drop=True);o=c[c.row!=c.donor]
 assert len(d)==320 and (l.actions==l.trigger).all() and (d.final>=opt).all() and not d[['row','donor']].duplicated().any()
 for k in ['actions','trigger','final','b40','b80','sequence']:assert l[k].equals(s[k])
 assert all(q.actions==l.actions[q.donor] for q in c.itertuples())
 y=dict(name=name,n=n,cell='TSPLIB',delta=100*(15*int(l.final.sum())-int(o.final.sum()))/(240*opt),act=np.mean([v.count('1')/160 for v in l.actions]))
 for k,g in [('live',l),('foreign',o),('weak',d[d.donor==16]),('strong',d[d.donor==17]),('periodic',d[d.donor==18])]:y[k]=100*(g.final.mean()-opt)/opt
 return y
if __name__=='__main__':
    subprocess.run(['g++','-std=c++17','-O3',str(R/'cross.cpp'),'-o',str(R/'cross')],check=True)
    (R/'raw_near').mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:data=list(e.map(run,csv.DictReader((R/'tsp.csv').open())))
    g=pd.DataFrame(data);g.to_csv(R/'near_instances.csv',index=False)
    res={'med':g.delta.median(),'ci':intervals(g),'sign':[int((g.delta<0).sum()),int((g.delta==0).sum()),int((g.delta>0).sum())],'anchors':{k:g[k].median() for k in ['live','foreign','weak','strong','periodic']},'act':g.act.mean()}
    (R/'near_summary.json').write_text(json.dumps(res,indent=2));print(res)
