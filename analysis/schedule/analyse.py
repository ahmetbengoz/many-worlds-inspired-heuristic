from experiment import P,ROOT,np,distances
import csv,gzip,json,hashlib
from scipy.stats import binomtest
from collections import defaultdict
def items(paths):
 for q in paths:
  with gzip.open(q,'rt') as f:
   for l in f:yield json.loads(l)
def savecsv(name,rows):
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def describe(v):
 v=np.array(v);w=int((v<0).sum());l=int((v>0).sum())
 return dict(n=len(v),median=float(np.median(v)),mean=float(np.mean(v)),ci=np.quantile(np.median(np.random.default_rng(86421).choice(v,(20000,len(v))),axis=1),[.025,.975]).tolist(),wins=w,ties=len(v)-w-l,losses=l,p=binomtest(w,w+l).pvalue)
def main():
 meta={r['instance']:r for r in csv.DictReader((ROOT/'results/v6/dataset_summary.csv').open())}
 native={n:distances(m) for n,m in meta.items()};geo={n:distances(m,True) for n,m in meta.items() if m['edge_weight_type']=='GEO'}
 def length(r,d):
  t=np.array(r['best_tour']);assert np.array_equal(np.sort(t),np.arange(len(d)))
  return int(d[t,np.roll(t,-1)].sum(dtype='int64'))
 geo_edges={n:int(np.count_nonzero(native[n]!=d)//2) for n,d in geo.items()}
 ar={};base=defaultdict(list);counts={};rescored=[]
 for ver,kind,paths in [('v5','search',list((ROOT/'results/v5').glob('run_records*.jsonl.gz'))),('v6','search',list((ROOT/'results/v6').glob('run_records*.jsonl.gz'))),('v6','LKH',[ROOT/'results/v6/reference_records.jsonl.gz'])]:
  count=0
  for r in items(paths):
   n=r['instance'];l=length(r,native[n]);assert l==r['best_length'];count+=1
   lc=length(r,geo[n]) if n in geo else l
   if n in geo:rescored.append(dict(panel=ver+kind,instance=n,method=r.get('method','LKH'),seed=r['seed'],native=l,official=lc))
   if ver=='v6' and kind=='search' and r['horizon']==250 and r['method'] in ('Adaptive-class','Adaptive-slot'):
    base[n,r['method']].append((l,lc))
    if r['method']=='Adaptive-class' and r['seed'] in range(20001,20005):ar[n,r['seed']]=r
  counts[ver+kind]=count
 assert list(counts.values())==[5040,15120,280]
 rows=list(items([P/'observations.jsonl.gz']));assert len(rows)==2680
 by={(r['phase'],r['instance'],r['seed'],r['method']):r for r in rows};assert len(by)==len(rows)
 for r in rows:
  n=r['instance'];ph=r['phase'];s=r['seed'];d=geo[n] if ph=='canonical' else native[n]
  assert length(r,d)==r['best_length'];b=by[ph,n,s,'class'];assert b['initial_best']==r['initial_best'] and r['candidate_count']==4000
  if n in geo and ph!='canonical':rescored.append(dict(panel=ph,instance=n,method=r['method'],seed=s,native=r['best_length'],official=length(r,geo[n])))
  if ph=='pilot' and r['method']=='class':
   assert r['trace_sha256']==hashlib.sha256(json.dumps(ar[n,s]['trace'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
   for k in ('best_length','best_tour','active_iterations','initial_best','delta_trials'):assert r[k]==ar[n,s][k],(n,s,k)
  if r['method']=='transfer':
   first,size=(20001,4) if ph=='pilot' else (31001,12)
   assert r['masks'][0]==by[ph,n,first+(s-first-1)%size,'class']['masks'][0]
 out=[];stats={}
 for panel in ['pilot','fresh','official']:
  for n,m in sorted(meta.items()):
   ph='canonical' if panel=='official' and n in geo else ('fresh' if panel=='official' else panel)
   ss=range(20001,20005) if ph=='pilot' else range(31001,31013)
   methods=['class','transfer']+([] if ph=='pilot' else ['length']);allm={j:[by[ph,n,s,j] for s in ss] for j in methods}
   row=dict(panel=panel,instance=n,geometry=m['stratum'])
   for j,rs in allm.items():
    row[j+'_excess']=100*(sum(x['best_length'] for x in rs)/len(rs)-int(m['reference_length']))/int(m['reference_length'])
    row[j+'_edges']=np.mean([x['edge_diversity'] for x in rs]);row[j+'_active']=np.mean([x['active_iterations']/250 for x in rs])
    for idx,tag in [(0,'actual'),(2,'slot'),(3,'length')]:
     row[j+'_'+tag+'_diff']=np.mean([sum(a!=b for a,b in zip(x['masks'][idx],x['masks'][1]))/250 for x in rs])
    row[j+'_certified']=np.mean([x['masks'][4].count('1')/250 for x in rs])
   for a,b in [('class','transfer')]+([] if panel=='pilot' else [('length','class')]):
    row[a+'-'+b]=100*sum(x['best_length']-y['best_length'] for x,y in zip(allm[a],allm[b]))/(len(ss)*int(m['reference_length']))
   out.append(row)
  sel=[r for r in out if r['panel']==panel];savecsv(panel+'_instances.csv',sel)
  tests={k:describe([r[k] for r in sel]) for k in sel[0] if '-' in k}
  ranked=sorted(tests.values(),key=lambda z:z['p']);adj=0
  for i,t in enumerate(ranked):adj=max(adj,min(1,(len(ranked)-i)*t['p']));t['p_holm']=adj
  stats[panel]=dict(tests=tests,means={k:float(np.mean([r[k] for r in sel])) for k in sel[0] if k not in ('panel','instance','geometry')})
 cc=[dict(instance=n,geo=n in geo,**{v:100*(np.mean(np.array(base[n,'Adaptive-class'])[:,i])-np.mean(np.array(base[n,'Adaptive-slot'])[:,i]))/int(m['reference_length']) for i,v in enumerate(['native','official'])}) for n,m in meta.items()]
 savecsv('baseline_geo.csv',cc);savecsv('geo_rescoring.csv',rescored)
 stats.update(archive=counts,geo_edges=geo_edges,base_official=describe([r['official'] for r in cc]),base_without_geo=describe([r['native'] for r in cc if not r['geo']]))
 (P/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main()
