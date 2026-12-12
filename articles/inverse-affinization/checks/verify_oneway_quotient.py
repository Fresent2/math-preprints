"""Exact finite orbit enumeration for the one-way inverse-affinization theorem.

The enumeration is independent of the closed Burnside formulas. All matrices
are represented by finite support data; no numeric spectral sampling is used.
"""
from itertools import combinations
from math import comb
from pathlib import Path
import json

def transpose(edges):
    return tuple(sorted((j,i) for i,j in edges))

def edge_data(n, r):
    for src in combinations(range(1,n+1),r):
        available=tuple(i for i in range(1,n+1) if i not in src)
        for dst in combinations(available,r):
            yield tuple(sorted(zip(dst[::-1],src)))

def strata_data(n,r):
    for m in range(1,n):
        for lower in combinations(range(1,m+1),r):
            for upper in combinations(range(m+1,n+1),r):
                active=lower+upper
                for sources in combinations(active,r):
                    targets=tuple(i for i in active if i not in sources)[::-1]
                    yield (m,tuple(sorted(zip(targets,sources))))

def C(n,x):
    m,e=x;k=n-m
    rot=lambda i:1+(i+k-1)%n
    return (n-m,tuple(sorted((rot(i),rot(j)) for i,j in e)))

def T(x):
    m,e=x
    return m,transpose(e)

def orbit_count(data, actions):
    data=set(data); remaining=set(data); count=0
    while remaining:
        x=next(iter(remaining));orbit={x};pending=[x]
        while pending:
            y=pending.pop()
            for a in actions:
                z=a(y)
                assert z in data
                if z not in orbit:orbit.add(z);pending.append(z)
        remaining.difference_update(orbit);count+=1
    return count

def zero_formula(n,r):return comb(n,r)*comb(n-r,r)//2

def generic_formula(n,r):
    return n-1 if r==0 else comb(2*r,r)*comb(n+1,2*r+1)//2

def special_formula(n,r):
    if r==0:return n//2
    numerator=comb(2*r,r)*comb(n+1,2*r+1)
    if n%2==0:
        numerator+=comb(n//2,r)*((comb(r,r//2) if r%2==0 else 0)+2**r)
    assert numerator%4==0
    return numerator//4

out={}
for n in range(3,9):
    unipotent={};generic={};special={};fixed={}
    for r in range(1,n//2+1):
        d=set(edge_data(n,r))
        unipotent[r]=orbit_count(d,[transpose])
        assert unipotent[r]==zero_formula(n,r)
    for r in range(0,n//2+1):
        d=set(strata_data(n,r))
        generic[r]=orbit_count(d,[T])
        special[r]=orbit_count(d,[T,lambda x:C(n,x)])
        assert generic[r]==generic_formula(n,r)
        assert special[r]==special_formula(n,r)
        cfix=sum(C(n,x)==x for x in d)
        tcfix=sum(T(C(n,x))==x for x in d)
        tfix=sum(T(x)==x for x in d)
        if r>0:
            assert tfix==0
            assert cfix==(comb(n//2,r)*comb(r,r//2) if n%2==0 and r%2==0 else 0)
            assert tcfix==(comb(n//2,r)*2**r if n%2==0 else 0)
        fixed[r]={'support_data':len(d),'T':tfix,'C':cfix,'TC':tcfix}
    out[n]={
        'unipotent_nontrivial_by_rank':unipotent,
        'unipotent_nontrivial_total':sum(unipotent.values()),
        'generic_t_fiber_by_rank':generic,
        'generic_t_fiber_total':sum(generic.values()),
        'special_t_fiber_by_rank':special,
        'special_t_fiber_total':sum(special.values()),
        'burnside_fixed_points':fixed,
    }
result={'parameter':'t=alpha^2+alpha^(-2)','generic_fiber':'t not in {-2,2}','special_fiber':'either t=2 or t=-2, separately','scalar_class':'I is a separate single class; excluded from all counts above','dimensions':out}
text=json.dumps(result,indent=2)
Path('oneway_quotient_verification.json').write_text(text+'\n')
print(json.dumps({n:{k:v for k,v in d.items() if k.endswith('_total')} for n,d in out.items()},indent=2))
