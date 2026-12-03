from pathlib import Path
import numpy as np,pandas as pd, csv, json, math
from scipy.stats import binomtest
from prepare import matrix,jobs
R=Path(__file__).resolve().parent
S=16
def dp_first(z):
    p,w,d=z;n=len(p);m=np.arange(1<<n,dtype=np.int32);dur=np.zeros(len(m),dtype=np.int32);card=np.zeros(len(m),dtype=np.int8)
    for j in range(n):
        bit=1<<j;dur[bit:2*bit]=dur[:bit]+p[j];card[bit:2*bit]=card[:bit]+1
    v=np.zeros(len(m),dtype=np.int32)
    for k in range(1,n+1):
        ids=m[card==k];best=np.full(len(ids),2**30,dtype=np.int32);elapsed=int(p.sum())-dur[ids]
        for j in range(n):
            sel=(ids&(1<<j))!=0
            best[sel]=np.minimum(best[sel],v[ids[sel]^(1<<j)]+w[j]*np.maximum(0,elapsed[sel]+p[j]-d[j]))
        v[ids]=best
    return int(v[-1])
def intervals(frame,k='delta'):
    rx=np.random.default_rng(10803);v=frame[k].to_numpy();cells=[g.index for _,g in frame.reset_index(drop=True).groupby(['cell'])]
    mix=np.concatenate([rx.choice(i,(10000,len(i)),replace=True) for i in cells],axis=1)
    return list(np.quantile(np.median(v[mix],axis=1),[.025,.975]))
def go():
    items={x['name']:x for x in csv.DictReader((R/'tsp.csv').open())};out=[];offs=[];check=0;ns=0
    for b,folder in enumerate(['raw','raw_independent']):
        for p in sorted((R/folder).glob('*.csv')):
            name=p.stem;tsp=name in items
            df=pd.read_csv(p,dtype={'actions':str,'trigger':str});assert len(df)==320 and not df[['row','donor']].duplicated().any()
            if tsp:
                x=items[name];n=int(x['n']);m=matrix(R/'tsp'/x['file']);opt=int(x['opt']);scale=opt;cat='Routing';cell='TSPLIB'
            else:
                n,tf,rr,rep=map(int,name[1:].split('_'));z=jobs(n,tf,rr,rep);opt=int((p.with_suffix('.cert')).read_text().splitlines()[0])
                if b==0:assert dp_first(z)==opt
                scale=int(z[0].sum()*z[1].sum());cat='Scheduling';cell=f'{n}_{tf}_{rr}'
            assert (df.opt==opt).all() and (df.final>=opt).all() and (df.b40>=df.b80).all() and (df.b80>=df.final).all() and (df.initial>=df.b40).all()
            tours=np.array([np.fromstring(s,sep=':',dtype=int) for s in df.sequence]);assert (np.sort(tours,axis=1)==np.arange(n)).all()
            cost=(m[tours,np.roll(tours,-1,axis=1)].sum(axis=1) if tsp else (np.maximum(0,np.cumsum(z[0][tours],axis=1)-z[2][tours])*z[1][tours]).sum(axis=1))
            assert np.array_equal(cost,df.final)
            if not tsp:
                cert=np.fromstring(p.with_suffix('.cert').read_text().splitlines()[1],sep=':',dtype=int)
                assert np.array_equal(np.sort(cert),np.arange(n)) and int((np.maximum(0,np.cumsum(z[0][cert])-z[2][cert])*z[1][cert]).sum())==opt
            live=df[df.donor==-1].sort_values('row').reset_index(drop=True)
            grid=df[df.donor.between(0,S-1)].sort_values(['row','donor']);selfr=grid[grid.row==grid.donor].reset_index(drop=True)
            for c in ['b40','b80','actions','trigger','final','sequence']:assert selfr[c].equals(live[c])
            assert (live.actions==live.trigger).all()
            for r in grid.itertuples():assert r.actions==live.actions[r.donor] and len(r.trigger)==160
            # all positions, not just totals; checked above for every received donor tape
            off=grid[grid.row!=grid.donor];row={'name':name,'bank':b,'domain':cat,'cell':cell,'n':n,'opt':opt,'scale':scale}
            fac=100/scale
            for key,sub in [('live',live),('foreign',off)]+[(s,df[df.donor==j]) for j,s in [(16,'weak'),(17,'strong'),(18,'periodic')]]:
                row[key]=fac*(sub.final.mean()-opt);row[key+'_hit']=(sub.final==opt).mean()
            for key,col in [('delta40','b40'),('delta80','b80'),('delta','final')]:
                # integer contrast denominator 16*15 avoids spurious zero classification
                row[key]=fac*(15*int(live[col].sum())-int(off[col].sum()))/240
            row['activation']=sum(s.count('1') for s in live.actions)/(16*160)
            row['disagree']=sum(sum(a!=b for a,b in zip(i,j)) for i,j in zip(off.actions,off.trigger))/(240*160)
            a=grid.final.to_numpy().reshape(S,S)
            shift=[fac*(np.diag(a).sum()-a[np.arange(S),(np.arange(S)+k)%S].sum())/S for k in range(1,S)]
            assert abs(np.mean(shift)-row['delta'])<1e-8
            for k,v in enumerate(shift,1):offs.append(dict(bank=b,name=name,domain=cat,offset=k,delta=v))
            row['opposite_offsets']=min(sum(x<0 for x in shift),sum(x>0 for x in shift))>0
            out.append(row);check+=len(df);ns+=1
    tab=pd.DataFrame(out);ofs=pd.DataFrame(offs);assert len(tab)==172 and check==55040
    tab.to_csv(R/'instances.csv',index=False);ofs.to_csv(R/'offsets.csv',index=False);ans={}
    for (b,d),g in tab.groupby(['bank','domain']):
        sign=[int((g.delta<0).sum()),int((g.delta==0).sum()),int((g.delta>0).sum())];pm=binomtest(sign[0],sign[0]+sign[2]).pvalue if sign[0]+sign[2] else 1.
        f=ofs[(ofs.bank==b)&(ofs.domain==d)].groupby('offset').delta.median()
        ans[f'{b}-{d}']=dict(n=len(g),sign=sign,p=float(pm),med=float(g.delta.median()),ci=intervals(g),mean=float(g.delta.mean()),mid=[float(g[c].median()) for c in ['delta40','delta80']],anchors={c:float(g[c].median()) for c in ['live','foreign','weak','strong','periodic']},hit={c:float(g[c+'_hit'].mean()) for c in ['live','foreign','weak','strong','periodic']},activation=float(g.activation.mean()),disagree=float(g.disagree.mean()),mixed=int(g.opposite_offsets.sum()),shift_range=[f.min(),f.max()])
    for b in [0,1]:
        a=sorted([f'{b}-Routing',f'{b}-Scheduling'],key=lambda x:ans[x]['p']);first=min(1.,2*ans[a[0]]['p']);ans[a[0]]['holm']=first;ans[a[1]]['holm']=max(first,ans[a[1]]['p'])
    (R/'summary.json').write_text(json.dumps(ans,indent=2));print(json.dumps(ans,indent=1))
if __name__=='__main__':go()
