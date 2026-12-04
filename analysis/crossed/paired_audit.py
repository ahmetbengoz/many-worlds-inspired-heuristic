"""Descriptive follow-up: joint endpoints and cost of incomplete balanced replay.
Run after external.py and analyse.py. Uses only Python's standard library.
Positive numerators in joint_instances.csv always favour on-policy control.
"""
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import sqrt, isclose
from pathlib import Path
from statistics import median, variance

ROOT = Path(__file__).resolve().parent

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def sign(x):
    return 'win' if x > 0 else 'loss' if x < 0 else 'tie'

def write(name, data):
    with (ROOT/name).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=data[0], lineterminator='\n')
        out.writeheader()
        out.writerows(data)

def quantile(x, p):
    s = sorted(x)
    a = (len(s)-1)*p
    i = int(a)
    return s[i]+(a-i)*(s[min(i+1,len(s)-1)]-s[i])

def main():
    instances = []
    summary = []
    ext = rows(ROOT/'external_instances.csv')
    for item in ext:
        name, n = item['name'], int(item['n'])
        matrix = rows(ROOT/'raw_external'/f'{name}.csv')
        live = {int(r['row']):int(r['final']) for r in matrix if int(r['donor']) == -1}
        foreign = {(int(r['row']),int(r['donor'])):int(r['final']) for r in matrix
                   if 0 <= int(r['donor']) < 16 and r['row'] != r['donor']}
        assert set(live) == set(range(16))
        assert set(foreign) == {(i,j) for i in live for j in live if i != j}
        ref = int(item['ref'])
        assert all(int(r['opt'])==ref for r in matrix)
        cost_num = sum(foreign.values())-15*sum(live.values())
        hit_num = 15*sum(x<=ref for x in live.values())-sum(x<=ref for x in foreign.values())
        assert isclose(cost_num/240,-float(item['native']),abs_tol=1e-8)
        assert isclose(hit_num/240,float(item['live_hit'])-float(item['foreign_hit']),abs_tol=1e-10)
        instances.append(dict(name=name,jobs=n,cost_gain_num=cost_num,hit_gain_num=hit_num,
                              denominator=240,cost=sign(cost_num),hits=sign(hit_num)))
    for n in (40,50,100):
        subset=[r for r in instances if r['jobs']==n]
        assert len(subset)==125
        counts=Counter((r['cost'],r['hits']) for r in subset)
        for c,h in product(('win','tie','loss'),repeat=2):
            summary.append(dict(jobs=n,cost=c,hits=h,instances=counts[c,h]))
    write('joint_instances.csv',instances)
    write('joint_summary.csv',summary)
    # A shift is a complete one-to-one assignment, not a sampled matrix cell.
    shifts=defaultdict(dict)
    for r in rows(ROOT/'offsets.csv'):
        if r['domain']=='Routing':
            shifts[int(r['bank']),r['name']][int(r['offset'])]=float(r['delta'])
    budgets=[]
    for bank in sorted({b for b,_ in shifts}):
        offsets=[v for (b,_),v in shifts.items() if b==bank]
        assert len(offsets)==32 and all(set(v)==set(range(1,16)) for v in offsets)
        for k in (1,2,4,8,15):
            rms=[sqrt((1-k/15)*variance(v.values())/k) for v in offsets]
            budgets.append(dict(bank=bank,shifts=k,foreign_replays=16*k,
                                median_rms=median(rms),p90_rms=quantile(rms,.90)))
    write('rotation_budget.csv',budgets)
    print(json.dumps({'joint':summary,'budgets':budgets}))
if __name__ == '__main__':
    main()
