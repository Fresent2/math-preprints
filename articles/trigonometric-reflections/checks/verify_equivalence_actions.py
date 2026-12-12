#!/usr/bin/env python3
"""Exact matrix-unit actions and complete combinatorial equivalence checks."""
from itertools import combinations,product
from math import comb
from pathlib import Path
import json
import sympy as sp
from enumerate_orbits import candidates,exponents,action,orbit,canonical,crossing,normalize

u,eta=sp.symbols('u eta',nonzero=True)
def Z(N,z):
    M=sp.zeros(N)
    for i in range(N-1): M[i,i+1]=1
    M[N-1,0]=z
    return M

def matrix_units():
    tested=0
    for N in range(3,9):
        L=Z(N,eta/u).inv(); R=Z(N,eta*u)
        for i in range(N):
            for j in range(N):
                E=sp.zeros(N); E[i,j]=1
                expected=sp.zeros(N)
                expected[(i+1)%N,(j+1)%N]=eta**(int(j==N-1)-int(i==N-1))*u**(int(i==N-1)+int(j==N-1))
                assert all(sp.cancel(x)==0 for x in L*E*R-expected)
                tested+=1
    print(f'Exact Z-rho matrix-unit formula: {tested} units checked, q-free identity in u, eta.')

def rv_literal(N,r):
    """Literal Sigma_tri supports, including redundant equivalent half-turn pairs.
    Indices internally zero-based. Outermost pair oriented high -> low per RV.
    """
    for m in range((N+1)//2,N+1):
        for L in combinations(range(m),r):
            for H in combinations(range(m,N),r):
                pairs=list(zip(L,reversed(H)))
                for orientations in product((0,1),repeat=r-1):
                    flags=(0,)+orientations # 0=high -> low
                    e=normalize((h,l) if b==0 else (l,h) for (l,h),b in zip(pairs,flags))
                    assert exponents(e)==(0,)*r
                    assert crossing(e)==0
                    yield e

def support_checks():
    tested=0; rows=[]
    for N in range(3,9):
        for r in range(1,N//2+1):
            S=list(candidates(N,r))
            for e in S:
                m=exponents(e)
                transformed={((j+1)%N,(h+1)%N):mp+int(j==N-1)+int(h==N-1) for (j,h),mp in zip(e,m)}
                ep=action(e,N,1)
                mm=tuple(transformed[x] for x in ep); mn=min(mm)
                assert tuple(x-mn for x in mm)==exponents(ep)
                # Transpose preserves the normalized exponent assigned to each edge.
                tmap={(h,j):mp for (j,h),mp in zip(e,m)}
                et=action(e,N,0,True)
                assert tuple(tmap[x] for x in et)==exponents(et)
                # There are exactly two constantizing endpoint gaps, even for r=1.
                endpoints=sorted({x for edge in e for x in edge})
                constant_gaps=sum(exponents(action(e,N,(-x-1)%N))==(0,)*r for x in endpoints)
                assert constant_gaps==2,(N,r,e,constant_gaps)
                tested+=1
            nc=[e for e in S if crossing(e)==0]
            assert len(nc)==r*2**r*comb(N,2*r)
            for trans in (False,True):
                for k in range(N):
                    gotfix=sum(action(e,N,k,trans)==e for e in nc)
                    if not trans and k==0:
                        wantfix=r*2**r*comb(N,2*r)
                    elif N%2==0 and k==N//2:
                        if trans:
                            wantfix=r*2**((r+1)//2)*comb(N//2,r)
                        elif r%2==0:
                            wantfix=r*2**(r//2)*comb(N//2,r)
                        else: wantfix=0
                    else: wantfix=0
                    assert gotfix==wantfix,(N,r,k,trans,gotfix,wantfix)
            got={canonical(e,N) for e in rv_literal(N,r)}
            expected={canonical(e,N) for e in S if crossing(e)==0}
            assert got==expected,(N,r,len(got),len(expected))
            numerator=r*2**r*comb(N,2*r)
            if N%2==0: numerator+=r*2**(r//2+1)*comb(N//2,r)
            assert numerator%(2*N)==0
            assert len(got)==numerator//(2*N)
            allorbits={canonical(e,N) for e in S}
            row={'N':N,'rank':r,'rv_degenerate_orbits':len(got),'all_orbits':len(allorbits),'omitted_crossing_orbits':len(allorbits)-len(got)}
            rows.append(row)
            print(f'Literal RV degeneration versus noncrossing classification N={N}, r={r}: {len(got)} covered / {len(allorbits)} total, {len(allorbits)-len(got)} crossing omitted.')
    print(f'Exponent cocycle, transpose, and two constantizing gaps: all {tested} supports passed.')
    Path(__file__).with_name('rv_coverage_results.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':
    matrix_units(); support_checks()
    print('All equivalence-action and literal RV-family checks passed.')
