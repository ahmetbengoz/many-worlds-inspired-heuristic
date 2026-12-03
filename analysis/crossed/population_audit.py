from pathlib import Path
import csv,gzip,json
import numpy as np,pandas as pd
from prepare import matrix
R=Path(__file__).resolve().parent
def run():
 p=R/'population';meta=pd.read_csv(p/'inputs.csv').set_index('name');base=pd.read_csv(p/'trigger_costs.csv');assert len(base)==3360
 with gzip.open(p/'crowding.jsonl.gz','rt') as f:raw=[json.loads(line) for line in f]
 assert len(raw)==2016
 table=[];rs=np.random.default_rng(86421)
 for n,r in meta.iterrows():
    m=matrix(R/'tsp'/r.file);obs=[q for q in raw if q['instance']==n];ref=r.reference
    rec={(q['seed'],q['method']):q for q in obs};assert len(rec)==36
    for (s,k),q in rec.items():
        t=np.array(q['best_tour']);assert np.array_equal(np.sort(t),np.arange(len(m))) and int(m[t,np.roll(t,-1)].sum())==q['best_length']
        assert q['initial_best']==rec[s,'class']['initial_best']
        if k=='transfer':assert q['masks'][0]==rec[31001+(s-31001-1)%12,'class']['masks'][0]
    b=base[base.instance==n].pivot(index='seed',columns='method',values='cost');assert len(b)==30
    c=np.array([rec[s,'class']['best_length'] for s in range(31001,31013)])
    tr=np.array([rec[s,'transfer']['best_length'] for s in range(31001,31013)])
    ln=np.array([rec[s,'length']['best_length'] for s in range(31001,31013)])
    table.append(dict(name=n,substitution=100*(b['Adaptive-class']-b['Adaptive-slot']).mean()/ref,transfer=100*(c-tr).mean()/ref,length=100*(ln-c).mean()/ref))
 tab=pd.DataFrame(table);tab.to_csv(p/'contrasts.csv',index=False)
 for k in ['substitution','transfer','length']:
    a=tab[k].to_numpy();print(k,np.median(a),np.quantile(np.median(np.random.default_rng(86421).choice(a,(20000,len(a))),axis=1),[.025,.975]))
if __name__=='__main__':run()
