from pathlib import Path
import numpy as np,pandas as pd, subprocess, concurrent.futures, sys, json, os
from scipy.stats import binomtest
from analyse import intervals
R=Path(__file__).resolve().parent
def inputs(n):
    a=np.fromstring((R/'orlib'/f'wt{n}.txt').read_text(),sep=' ',dtype=int)
    ref=np.fromstring((R/'orlib'/('wtbest100b.txt' if n==100 else f'wtopt{n}.txt')).read_text(),sep=' ',dtype=int)
    assert a.size==125*3*n and len(ref)==125
    return a.reshape(125,3,n),ref
def task(params):
    n,i,opt=params;name=f'orl{n}_{i+1:03d}';subprocess.run([str(R/'cross'),name,str(n),str(opt),'W',str(R),'2'],check=True)
def analyse():
    data=[];S=16
    for n in (40,50,100):
        zz,ref=inputs(n)
        for i,z in enumerate(zz):
            name=f'orl{n}_{i+1:03d}';f=pd.read_csv(R/'raw_external'/(name+'.csv'),dtype={'actions':str,'trigger':str});assert len(f)==320 and not f[['row','donor']].duplicated().any()
            x=np.array([np.fromstring(a,dtype=int,sep=':') for a in f.sequence]);assert (np.sort(x,axis=1)==np.arange(n)).all()
            assert np.array_equal((np.maximum(0,np.cumsum(z[0][x],axis=1)-z[2][x])*z[1][x]).sum(axis=1),f.final) and (f.initial>=f.b40).all() and (f.b40>=f.b80).all() and (f.b80>=f.final).all()
            l=f[f.donor==-1].sort_values('row').reset_index(drop=True);g=f[f.donor.between(0,15)].sort_values(['row','donor']);o=g[g.row!=g.donor];selfr=g[g.row==g.donor].reset_index(drop=True)
            for c in ['b40','b80','actions','trigger','final','sequence']:assert selfr[c].equals(l[c])
            assert all(x.actions==l.actions[x.donor] for x in g.itertuples()) and (l.actions==l.trigger).all()
            scale=int(z[0].sum()*z[1].sum());row=dict(name=name,n=n,ref=int(ref[i]),scale=scale,cell=str(i//5),
                delta=100*(15*int(l.final.sum())-int(o.final.sum()))/(240*scale),native=(15*int(l.final.sum())-int(o.final.sum()))/240,act=np.mean([s.count('1')/160 for s in l.actions]),off_dis=sum(sum(a!=b for a,b in zip(u,v)) for u,v in zip(o.actions,o.trigger))/(240*160))
            for key,sub in [('live',l),('foreign',o)]+[(s,f[f.donor==j]) for j,s in [(16,'weak'),(17,'strong'),(18,'periodic')]]:
                row[key]=100*(sub.final.mean()-ref[i])/scale;row[key+'_hit']=(sub.final<=ref[i]).mean()
            data.append(row)
    tab=pd.DataFrame(data);tab.to_csv(R/'external_instances.csv',index=False);res={}
    for n,g in tab.groupby('n'):
        sign=[int((g.delta<0).sum()),int((g.delta==0).sum()),int((g.delta>0).sum())];p=binomtest(sign[0],sign[0]+sign[2]).pvalue
        res[int(n)]=dict(med=g.delta.median(),mean=g.delta.mean(),ci=intervals(g),sign=sign,p=p,act=g.act.mean(),off_dis=g.off_dis.mean(),native=g.native.median(),hit={k:g[k+'_hit'].mean() for k in ['live','foreign','weak','strong','periodic']},anchors={k:g[k].median() for k in ['live','foreign','weak','strong','periodic']})
    prev=0
    for j,k in enumerate(sorted(res,key=lambda k:res[k]['p'])):prev=max(prev,min(1,(3-j)*res[k]['p']));res[k]['holm']=prev
    (R/'external_summary.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=1))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='analyse':analyse();sys.exit()
    (R/'raw_external').mkdir(exist_ok=True);(R/'bin').mkdir(exist_ok=True);todo=[]
    subprocess.run(['g++','-std=c++17','-O3',str(R/'cross.cpp'),'-o',str(R/'cross')],check=True)
    for n in (40,50,100):
        zz,refs=inputs(n)
        for i,z in enumerate(zz):
            z.astype('<i4').tofile(R/'bin'/f'orl{n}_{i+1:03d}.bin');todo.append((n,i,refs[i]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 2) as ex:list(ex.map(task,todo))
    analyse()
