"""Run from v6 checkout: python analysis/schedule/experiment.py 8"""
from pathlib import Path
import sys, csv, gzip,json,inspect,hashlib,os
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src import adaptive_study as a
from src.tsplib_extended import parse_extended
def patched():
 s=inspect.getsource(a.run_population_extended)
 old='        active_iterations += int(crowding)'
 assert s.count(old)==1
 s=s.replace('trace_every=10):','trace_every=10, control=None, audit=None):')
 s=s.replace(old,'''        _, ids=np.unique(vals,return_inverse=True)
        masses=np.bincount(ids,weights=p)
        cost=float(np.exp(-np.dot(masses,np.log(masses))))
        if control=="length": crowding=cost<4.
        elif control is not None: crowding=control[it]=="1"
        audit.append((int(crowding),int(class_count<4.),int(slot_count<4.),int(cost<4.),int(slot_count<4.-1e-10 or cost>4.+1e-10)))
'''+old)
 env=dict(a.__dict__);exec(s,env);return env['run_population_extended']
run=patched()
def distances(m,official=False):
 path=ROOT/m['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256']
 z=parse_extended(path)
 if not official:return z.dist
 xy=z.coords;de=np.trunc(xy);rad=3.141592*(de+5*(xy-de)/3)/180;lat,lon=rad.T
 c=np.cos(lon[:,None]-lon);dist=(6378.388*np.arccos(np.clip(((1+c)*np.cos(lat[:,None]-lat)-(1-c)*np.cos(lat[:,None]+lat))*.5,-1,1))+1).astype(np.int32);np.fill_diagonal(dist,0);return dist
def task(t):
 m,phase,seed,method,mask=t;dest=P/'cache'/f"{phase}_{m['instance']}_{seed}_{method}.gz"
 if dest.exists():return
 d=distances(m,phase=='canonical');audit=[];r=run(d,seed,'adaptive_class',250,control=mask,audit=audit)
 tt=np.array(r['best_tour']);assert np.array_equal(np.sort(tt),np.arange(len(d))) and int(d[tt,np.roll(tt,-1)].sum())==r['best_length']
 masks=[''.join(str(v) for v in column) for column in zip(*audit)]
 assert len(audit)==250 and masks[0].count('1')==r['active_iterations'] and (method!='transfer' or masks[0]==mask)
 record={k:r[k] for k in ['best_length','best_tour','trace','active_iterations','initial_best','delta_trials','edge_diversity','clone_neff','candidate_count']}
 record.update(phase=phase,instance=m['instance'],seed=seed,method=method,ref=int(m['reference_length']),masks=masks)
 with gzip.open(dest.with_suffix('.tmp'),'wt') as f:json.dump(record,f,separators=(',',':'))
 dest.with_suffix('.tmp').replace(dest)
def read(path):
 with gzip.open(path,'rt') as f:return json.load(f)
if __name__=='__main__':
 (P/'cache').mkdir(exist_ok=True);ms=sorted(csv.DictReader((ROOT/'results/v6/dataset_summary.csv').open()),key=lambda x:-int(x['dimension']))
 a.warmup_extended()
 jobs=[(m,ph,s,method,None if method=='class' else 'length') for m in ms for ph in ('pilot','fresh','canonical') if ph!='canonical' or m['edge_weight_type']=='GEO' for s in (range(20001,20005) if ph=='pilot' else range(31001,31013)) for method in (['class'] if ph=='pilot' else ['class','length'])]
 with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
  pending={pool.submit(task,t):t for t in jobs}
  while pending:
   from concurrent.futures import wait,FIRST_COMPLETED
   done,_=wait(pending,return_when=FIRST_COMPLETED)
   for f in done:
    t=pending.pop(f);f.result();m,ph,s,method,_=t
    if method=='class':
     mask=read(P/'cache'/f"{ph}_{m['instance']}_{s}_class.gz")['masks'][0];first,size=(20001,4) if ph=='pilot' else (31001,12)
     other=(m,ph,first+(s-first+1)%size,'transfer',mask);pending[pool.submit(task,other)]=other
 print('complete',flush=True)
 with gzip.open(P/'observations.jsonl.gz','wt') as f:
  for path in sorted((P/'cache').glob('*.gz')):
   x=read(path);x['trace_sha256']=hashlib.sha256(json.dumps(x.pop('trace'),sort_keys=True,separators=(',',':')).encode()).hexdigest();f.write(json.dumps(x,separators=(',',':'))+'\n')
