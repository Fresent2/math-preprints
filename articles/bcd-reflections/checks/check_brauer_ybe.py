"""Dimension-independent exact YBE certificate in the 3-strand Brauer algebra.

Only SymPy is needed. Diagrams are perfect matchings on three upper and three
lower endpoints. Composition follows connected components; every closed loop
contributes the formal variable delta. No numerical dimension is substituted.
"""
from collections import defaultdict
from functools import lru_cache
import sympy as s

delta,u,v=s.symbols('delta u v')

def diagram(*pairs):
    return tuple(sorted(tuple(sorted(p)) for p in pairs))

I=diagram((0,3),(1,4),(2,5))
S1=diagram((0,4),(1,3),(2,5))
S2=diagram((0,3),(1,5),(2,4))
E1=diagram((0,1),(3,4),(2,5))
E2=diagram((0,3),(1,2),(4,5))

@lru_cache(None)
def compose(A,B):
    """Return (external matching, number of internal closed loops)."""
    adj=defaultdict(list)
    for a,b in A:
        adj[a].append(b);adj[b].append(a)
    for a,b in B:
        a+=3;b+=3
        adj[a].append(b);adj[b].append(a)
    seen=set();pairs=[];loops=0
    for i in range(9):
        if i in seen: continue
        todo=[i];comp=set()
        while todo:
            j=todo.pop()
            if j in comp: continue
            comp.add(j);todo.extend(adj[j])
        seen.update(comp)
        ends=[j for j in comp if j<3 or j>=6]
        if not ends: loops+=1
        else:
            assert len(ends)==2
            pairs.append(tuple(j if j<3 else j-3 for j in ends))
    return diagram(*pairs),loops

def multiply(A,B):
    C=defaultdict(lambda:s.S.Zero)
    for da,ca in A.items():
        for db,cb in B.items():
            d,loops=compose(da,db)
            C[d]+=ca*cb*delta**loops
    return {d:s.expand(c) for d,c in C.items() if s.expand(c)!=0}

def subtract(A,B):
    C=dict(A)
    for d,c in B.items(): C[d]=C.get(d,s.S.Zero)-c
    return {d:s.factor(c) for d,c in C.items() if s.expand(c)!=0}

def chain(*xs):
    r={I:s.S.One}
    for x in xs:r=multiply(r,x)
    return r

def R12(z,k=None,qsign=1):
    if k is None:k=delta/2-1
    return {I:z*(z-k),S1:-(z-k),E1:qsign*z}

def R23(z,k=None,qsign=1):
    if k is None:k=delta/2-1
    return {I:z*(z-k),S2:-(z-k),E2:qsign*z}

def R13(z,k=None,qsign=1):
    return chain({S2:1},R12(z,k,qsign),{S2:1})

def residual(k=None,qsign=1):
    return subtract(chain(R12(u,k,qsign),R13(u+v,k,qsign),R23(v,k,qsign)),
                    chain(R23(v,k,qsign),R13(u+v,k,qsign),R12(u,k,qsign)))

def matchings(points):
    if not points:
        yield ()
        return
    a=points[0]
    for b in points[1:]:
        rest=[x for x in points if x not in (a,b)]
        for m in matchings(rest):yield diagram((a,b),*m)

if __name__=='__main__':
    basis=list(matchings(list(range(6))))
    assert len(basis)==15 and len(set(basis))==15
    for D in basis:
        assert compose(I,D)==(D,0) and compose(D,I)==(D,0)
    assert compose(S1,S1)==(I,0)
    assert compose(E1,E1)==(E1,1)
    assert compose(S1,E1)==(E1,0)
    assert chain({S1:1},{S2:1},{S1:1})==chain({S2:1},{S1:1},{S2:1})
    assert chain({E1:1},{E2:1},{E1:1})=={E1:1}
    assert chain({E1:1},{S2:1},{E1:1})=={E1:1}
    out=residual()
    assert not out
    print('PASS Brauer B_3(delta): 15/15 YBE diagram coefficients identically zero.')
    for name,k,qs in [('wrong kappa',delta/2+1,1),('wrong Q sign',None,-1)]:
        wrong=residual(k,qs)
        assert wrong
        d,c=next(iter(wrong.items()))
        print('NEGATIVE '+name+': detected; witness',d,'=',c)
    print('General orthogonal specialization: delta=N, z=s.')
    print('General symplectic specialization: delta=-N, z=-s, generators S=-P,E=-Q.')
