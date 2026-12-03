from pathlib import Path
import numpy as np, math, csv, hashlib, random
R=Path(__file__).resolve().parent
def matrix(p):
    lines=p.read_text().splitlines();h={};s='';coords=[];z=[]
    for line in map(str.strip,lines):
        if line=='EOF':break
        if line.endswith('_SECTION'):s=line;continue
        if not s and ':' in line:
            a,b=line.split(':',1);h[a.strip()]=b.strip()
        elif s=='NODE_COORD_SECTION' and line:
            a,x,y=line.split()[:3]; assert int(a)==len(coords)+1;coords.append((float(x),float(y)))
        elif s=='EDGE_WEIGHT_SECTION' and line:z.extend(map(int,line.split()))
    n=int(h['DIMENSION']);k=h['EDGE_WEIGHT_TYPE'];M=np.zeros((n,n),dtype='<i4')
    if k=='EXPLICIT':
        fmt=h['EDGE_WEIGHT_FORMAT']; v=np.array(z)
        if fmt=='FULL_MATRIX':M[:]=v.reshape(n,n)
        else:
            assert fmt in ['UPPER_DIAG_ROW','LOWER_DIAG_ROW','UPPER_ROW','LOWER_ROW']
            upper=fmt.startswith('UPPER'); diag='DIAG' in fmt
            ij=np.triu_indices(n,0 if diag else 1) if upper else np.tril_indices(n,0 if diag else -1)
            M[ij]=v;M[(ij[1],ij[0])]=v
    else:
        xy=np.array(coords);assert len(xy)==n
        x,y=xy.T
        if k=='GEO':
            rad=3.141592*(np.trunc(xy)+5*(xy-np.trunc(xy))/3)/180;lat,lon=rad.T
            a=np.cos(lon[:,None]-lon); ar=((1+a)*np.cos(lat[:,None]-lat)-(1-a)*np.cos(lat[:,None]+lat))*.5
            M[:]=np.floor(6378.388*np.arccos(np.clip(ar,-1,1))+1)
        elif k in ('EUC_2D','ATT'):
            for i in range(n):
                e=np.hypot(x-x[i],y-y[i]);M[i]=np.floor(e+.5) if k=='EUC_2D' else np.ceil(e/np.sqrt(10))
        else:raise ValueError(k)
    np.fill_diagonal(M,0);assert np.array_equal(M,M.T)
    return M
def jobs(n,tf,rr,rep):
    rng=random.Random(8120000+10000*n+100*tf+10*rr+rep)
    p=[rng.randint(1,100) for _ in range(n)]; w=[rng.randint(1,10) for _ in range(n)]
    # exact rational endpoints, in twentieths, avoiding binary rounding.
    a=-(-(sum(p)*(20-2*tf-rr))//20);b=sum(p)*(20-2*tf+rr)//20
    return np.array([p,w,[rng.randint(a,b) for _ in range(n)]],dtype='<i4')
if __name__=='__main__':
    (R/'bin').mkdir(exist_ok=True)
    for row in csv.DictReader((R/'tsp.csv').open()):
        p=R/'tsp'/row['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
        matrix(p).tofile(R/'bin'/(row['name']+'.bin'))
    for n in (12,16,20):
        for tf in (4,6,8):
            for rr in (2,6):
                for rep in range(3):jobs(n,tf,rr,rep).tofile(R/'bin'/f'w{n}_{tf}_{rr}_{rep}.bin')
