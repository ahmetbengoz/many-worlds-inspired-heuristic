from pathlib import Path
import csv, subprocess, concurrent.futures, os, sys
R=Path(__file__).resolve().parent
def run(a):subprocess.run([str(R/'cross'),*map(str,a[:4]),str(R),str(a[4])],check=True)
if __name__=='__main__':
    subprocess.run([sys.executable,str(R/'prepare.py')],check=True)
    subprocess.run(['g++','-std=c++17','-O3',str(R/'cross.cpp'),'-o',str(R/'cross')],check=True)
    (R/'raw').mkdir(exist_ok=True)
    (R/'raw_independent').mkdir(exist_ok=True)
    a=[(x['name'],x['n'],x['opt'],'T') for x in csv.DictReader((R/'tsp.csv').open())]
    a += [(p.stem,int(p.stem.split('_')[0][1:]),0,'W') for p in sorted((R/'bin').glob('w*.bin'))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 2) as e:
        list(e.map(run,[(*x,b) for b in ([int(sys.argv[2])] if len(sys.argv)>2 else [0,1]) for x in a]))
    print(len(a),'instances completed')
