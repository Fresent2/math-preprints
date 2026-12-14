"""Direct recalculation of the fixed fibre dimension, with all auxiliary entries."""
from collections import defaultdict
from pathlib import Path
import json
from gt import gt, first, residual, add, bracket, sparse_null, inc, Q, integral, pivot_add
ROOT = Path(__file__).resolve().parents[1]


def independent(rows):
    piv = {}
    for v in rows:
        pivot_add(piv,v)
    return len(piv)


def calculate(n,r,shape,params,keep=False):
    E,w = gt(n,shape)
    F,stats = first(E,w,n,r)
    out = {str(t):{} for t in params}
    for j,b in sorted(F.items()):
        cons = [residual(E,n,r,T) for T in b]
        for t in params:
            rows = defaultdict(dict)
            for i,(X,Y) in enumerate(cons):
                for pos,u in add((1,X),(Q(t),Y)).items():
                    rows[pos][i] = u
            null = sparse_null(rows.values(),len(b))
            if null:
                out[str(t)][j] = ([integral(add(*[(v,b[i]) for i,v in column.items()]))
                                   for column in null] if keep else len(null))
    return out, E, w


def validate(all_cases=True,verbose=False):
    data = json.loads((ROOT/'data/previous.json').read_text())['fibres']
    cases = defaultdict(list)
    for name,z in data.items():
        if all_cases or z['N']<=4:
            cases[z['N'],z['r'],tuple(z['shape'])].append(name)
    report = {}
    for (n,r,shape),names in cases.items():
        if verbose:
            print('  full auxiliary fibre',n,r,shape,flush=True)
        actual,E,w = calculate(n,r,shape,[data[k]['t'] for k in names])
        for name in names:
            z = data[name]
            t = Q(z['t'])
            dim = {int(j):len(group) for j,group in z['basis'].items()}
            assert actual[str(t)] == dim
            assert sum(dim.values()) == z['reference']['dimension']
            for j,group in z['basis'].items():
                matrices = [{(i,k):x for i,k,x in mat} for mat in group]
                assert independent(matrices) == dim[int(j)]
                for T in matrices:
                    assert all(sum(w[a][:r])-sum(w[b][:r])==int(j) for a,b in T)
                    for a in range(r):
                        for b in range(r):
                            assert not bracket(T,add((1,E[a,b]),(1,E[n-r+a,n-r+b])))
                    for a in range(n-r):
                        for b in range(r,n):
                            if a < r or b >= n-r:
                                assert not bracket(T,E[a,b])
                    X,Y = residual(E,n,r,T)
                    assert not add((1,X),(t,Y))
            report[name] = dict(dim={str(j):b for j,b in dim.items()},D=len(w),residual=0)
    return report

if __name__ == '__main__':
    print(validate(verbose=True))

