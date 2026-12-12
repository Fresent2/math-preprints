#!/usr/bin/env python3
"""Exhaustive support orbits, independent permutation filter, and Burnside checks.
All coordinates in code are 0-based. Each arrow is (source,target).
"""
from itertools import combinations, permutations
from math import comb, gcd
import json
from pathlib import Path

def normalize(edges):
    return tuple(sorted(edges))

def exponents(edges):
    """Canonical m_last=0 or None; test ALL pairwise conditions."""
    edges=normalize(edges)
    if not edges: return ()
    hlast=edges[-1][1]
    m=tuple(int(h<hlast) for _,h in edges)
    if all(m[p]-m[s]==int(edges[p][1]<edges[s][1]) for p in range(len(edges)) for s in range(p+1,len(edges))): return m
    return None

def candidates(N,r):
    for D in combinations(range(N),r):
        rest=sorted(set(range(N))-set(D))
        for H in combinations(rest,r):
            # All r cyclic rotations of the descending target list.
            desc=tuple(reversed(H))
            for t in range(r):
                phi=desc[t:]+desc[:t]
                edges=tuple(zip(D,phi))
                assert exponents(edges) is not None
                yield edges

def independent_candidates(N,r):
    for D in combinations(range(N),r):
        rest=sorted(set(range(N))-set(D))
        for H in combinations(rest,r):
            for phi in permutations(H):
                edges=tuple(zip(D,phi))
                if exponents(edges) is not None: yield edges

def action(edges,N,k=0,transpose=False):
    return normalize((((h if transpose else j)+k)%N,((j if transpose else h)+k)%N) for j,h in edges)

def orbit(edges,N):
    return {action(edges,N,k,b) for k in range(N) for b in (False,True)}

def canonical(edges,N): return min(orbit(edges,N))

def supports_formula(N,r): return r*comb(N,r)*comb(N-r,r)

def burnside_fixed_formula(N,r,k,b):
    if not b and k==0: return supports_formula(N,r)
    if N%2==0 and k==N//2:
        if b: return r*(2**r)*comb(N//2,r)
        if r%2==0: return r*comb(N//2,r//2)*comb((N-r)//2,r//2)
    return 0

def count_formula(N,r):
    s=sum(burnside_fixed_formula(N,r,k,b) for k in range(N) for b in (False,True))
    assert s%(2*N)==0
    return s//(2*N)

def crossing(edges):
    pairs=[tuple(sorted((j,h))) for j,h in edges]
    return sum((a<c<b<d or c<a<d<b) for i,(a,b) in enumerate(pairs) for c,d in pairs[i+1:])

def has_constant_rep(edges,N):
    return any(len(set(exponents(action(edges,N,k,b))))==1 for k in range(N) for b in (False,True))

def main():
    allresults=[]
    for N in range(3,9):
        for r in range(1,N//2+1):
            S=set(candidates(N,r)); independent=set(independent_candidates(N,r))
            assert S==independent
            assert len(S)==supports_formula(N,r)
            reps=sorted({canonical(e,N) for e in S})
            fixed=[]
            for b in (False,True):
                for k in range(N):
                    got=sum(action(e,N,k,b)==e for e in S)
                    want=burnside_fixed_formula(N,r,k,b)
                    assert got==want,(N,r,k,b,got,want)
                    fixed.append({'shift':k,'transpose':b,'fixed':got})
            assert len(reps)==count_formula(N,r)
            orbit_sizes={}; crossing_hist={}; nonconstant=[]
            for e in reps:
                size=len(orbit(e,N)); orbit_sizes[size]=orbit_sizes.get(size,0)+1
                for e2 in orbit(e,N):
                    assert e2 in S
                    assert crossing(e2)==crossing(e)
                x=crossing(e); crossing_hist[x]=crossing_hist.get(x,0)+1
                if not has_constant_rep(e,N): nonconstant.append(e)
            row={'N':N,'rank':r,'supports':len(S),'orbits':len(reps),'orbit_sizes':orbit_sizes,'crossing_histogram':crossing_hist,'no_constant_orbits':len(nonconstant),'representatives':reps,'no_constant_representatives':nonconstant,'fixed_counts':fixed}
            allresults.append(row)
            print(f'N={N}, rank={r}: supports={len(S)}, RV orbits={len(reps)}, orbit_sizes={orbit_sizes}, crossings={crossing_hist}, no constant representative={len(nonconstant)}')
    p=Path(__file__).with_name('orbit_results.json'); p.write_text(json.dumps(allresults,indent=2)+'\n')
    print('All independent permutation, orbit and Burnside checks passed.')
if __name__=='__main__': main()
