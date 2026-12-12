#!/usr/bin/env python3
"""Exact checks for the finite quotient of normalized two-way matrices."""
from collections import deque
from itertools import product
import json
import sympy as s

u,beta,gamma,sigma,rho=s.symbols('u beta gamma sigma rho')
L=lambda z,b,c:(b*z*z+c*z)/(z*z-1)
R=lambda z,b,c:(b+c*z)/(z*z-1)

def matrix(n,ell,p,b=beta,c=gamma,sg=sigma,rh=rho):
    left=L(u,b,c);right=R(u,b,c)
    M=n-ell-2*p
    K=s.zeros(n)
    for i in range(ell):K[i,i]=left+sg*u
    for i in range(p):
        a=ell+i;z=n-1-i
        K[a,a]=left;K[z,z]=right
        K[a,z]=K[z,a]=1
    for i in range(ell+p,n-p):K[i,i]=right+rh
    return K

def cyclic(K,k):
    n=K.rows
    Z=s.zeros(n)
    for i in range(n-1):Z[i,i+1]=1
    Z[n-1,0]=u
    return Z.subs(u,1/u).inv()**k*K*Z**k

def matrix_checks():
    cases=0;cut_checks=0
    for n in range(2,9):
        for p in range(1,n//2+1):
            for ell in range(n-2*p+1):
                M=n-ell-2*p;K=matrix(n,ell,p)
                expected=matrix(n,M,p,gamma,beta,rho,sigma)
                C=cyclic(K,n-ell-p)/u
                assert all(s.cancel(x)==0 for x in C-expected)
                sign_gamma=matrix(n,ell,p,beta,-gamma,-sigma,rho)
                assert all(s.cancel(x)==0 for x in K.subs(u,-u)-sign_gamma)
                D=s.eye(n)
                for i in range(ell,ell+p):D[i,i]=-1
                both=matrix(n,ell,p,-beta,-gamma,-sigma,-rho)
                assert all(s.cancel(x)==0 for x in -D*K*D-both)
                edges=[(ell+i+1,n-i) for i in range(p)]
                active={x for edge in edges for x in edge}
                admissible=[]
                for k in range(n):
                    b=n-k
                    counts={int(i>b)+int(j>b) for i,j in edges}
                    if b in active and len(counts)==1:admissible.append(k)
                    cut_checks+=1
                assert sorted(admissible)==sorted({0,n-ell-p})
                cases+=1
    return {'all_normalized_supports_N2_through_N8':cases,
            'all_cyclic_cuts_checked':cut_checks,
            'matrix_central_duality':True,'both_sign_generators':True}

# A root is represented by its choice in (parameter+e*sqrt(parameter^2+4))/2.
# Equal discriminants use the same formal square root. At a repeated root e=0,
# so duplicate labels are removed exactly. This avoids floating-point arithmetic.
def root_labels(param):
    return (0,) if s.expand(param*param+4)==0 else (-1,1)

def generators(n,state):
    ell,p,b,c,sg,rh=state;M=n-ell-2*p
    Sbeta=(ell,p,-b,c,sg,None if rh is None else -rh)
    Sgamma=(ell,p,b,-c,None if sg is None else -sg,rh)
    C=(M,p,c,b,rh,sg)
    return (Sbeta,Sgamma,C)

def parameter_orbit(b,c):
    return {(x,y) for a,d in ((b,c),(c,b)) for x in (a,-a) for y in (d,-d)}

def states(n,b,c):
    out=set()
    for p in range(1,n//2+1):
        for ell in range(n-2*p+1):
            M=n-ell-2*p
            for x,y in parameter_orbit(b,c):
                sg=root_labels(y) if ell else (None,)
                rh=root_labels(x) if M else (None,)
                for a,d in product(sg,rh):out.add((ell,p,x,y,a,d))
    return out

def orbit_count(n,b,c):
    all_states=states(n,b,c)
    unseen=set(all_states);counts={}
    while unseen:
        start=next(iter(unseen));orbit={start};queue=deque([start])
        while queue:
            st=queue.popleft()
            for z in generators(n,st):
                assert z in all_states
                if z not in orbit:orbit.add(z);queue.append(z)
        unseen.difference_update(orbit)
        assert len(orbit)<=8
        counts[start[1]]=counts.get(start[1],0)+1
    return counts

if __name__=='__main__':
    general=matrix_checks()
    generic={}
    for n in range(2,9):
        counts=orbit_count(n,s.Integer(2),s.Integer(3))
        for p,count in counts.items():
            d=n-2*p
            assert count==(1 if d==0 else 4*d)
        assert sum(counts.values())==(n-1)**2
        generic[n]={'per_pair_count':counts,'total':sum(counts.values())}
    exceptional={}
    for b,c in [(0,0),(0,2),(2,2),(2,2*s.I),(2*s.I,2*s.I)]:
        key=f'beta={b},gamma={c}'
        exceptional[key]={n:sum(orbit_count(n,s.sympify(b),s.sympify(c)).values()) for n in (3,4,5)}
    print(json.dumps({'sympy':s.__version__,'symbolic_and_support_checks':general,
                      'generic_fibers':generic,'exceptional_fiber_examples':exceptional},indent=2))
