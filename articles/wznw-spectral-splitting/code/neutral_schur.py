"""Exact Schur-sector certificates for the positive-neutral shifted limit.
All numbers are integers or rational; no numerical eigensolver.
"""
from functools import lru_cache
from collections import defaultdict, Counter
from fractions import Fraction as F
from math import factorial

@lru_cache(None)
def partitions(n, m=None):
    if not n: return ((),)
    m = n if m is None else min(n,m)
    return tuple((r,)+p for r in range(m,0,-1) for p in partitions(n-r,r))

def grade(p):return sum(p)
def content(p):return [j-i for i,r in enumerate(p) for j in range(r)]
def kappa(p):return 2*sum(content(p))
def tau(p):return sum(c*c for c in content(p))
def hooks(p):return [r-j+sum(s>j for s in p[i+1:]) for i,r in enumerate(p) for j in range(r)]

def beta(p,L):return tuple((p[i] if i<len(p) else 0)+L-1-i for i in range(L))
def unbeta(b):return tuple(x for i,y in enumerate(b) if (x:=y-(len(b)-1-i))>0)

# Murnaghan--Nakayama in a finite beta set; moving one fermion.
@lru_cache(None)
def move(p,r):
    # r>0 raises the partition size, r<0 lowers it.
    L=grade(p)+abs(r)+2
    b=beta(p,L); occ=set(b); d=defaultdict(int)
    for x in b:
        y=x+r
        if y<0 or y in occ:continue
        z=tuple(sorted((occ-{x})|{y}, reverse=True))
        pp=unbeta(z)
        if grade(pp)!=grade(p)+r:continue
        d[pp]+=(-1)**sum(min(x,y)<v<max(x,y) for v in b)
    return dict(d)

@lru_cache(None)
def J(p):
    d=defaultdict(int)
    for r in range(1,grade(p)+1):
        for v,c in move(p,-r).items():
            for w,b in move(v,r).items():d[w]+=r*r*b*c
    return {w:c for w,c in d.items() if c}

def constant(j,d,C,S,g,tau_):
    return F(2,3)*(C+g*S)+(4*d-2*g*g)*j+F(j*j,2)+F(j,6)+F(9,2)*tau_

def neutral_check(N=15):
    for j in range(N+1):
        ps=partitions(j); groups=defaultdict(list)
        for p in ps:
            assert sum(r*r for r in hooks(p))==j*j+tau(p)
            col=J(p);assert col.get(p,0)==j*j+tau(p),(p,col)
            for v,b in col.items():
                assert J(v).get(p,0)==b
                assert p==v or kappa(p)!=kappa(v),(p,v,b)
            groups[kappa(p),tau(p)].append(p)
        dup=[v for v in groups.values() if len(v)>1]
        print('neutral grade',j,'partitions',len(ps),'(kappa,tau) classes',len(groups),'repeated classes',len(dup),flush=True)
        if dup:print(' collisions',dup,flush=True)

def higher_top(j=15):
    groups=defaultdict(list)
    for p in partitions(j):groups[kappa(p),tau(p)].append(p)
    for (k,T),ps in groups.items():
        if len(ps)<=1:continue
        # Multiply the order-u effective operator by 4/(3 sqrt(2));
        # drop the common scalar arising from the p(u) expansion.
        K=[[sum(F(a*J(v).get(w,0),k-kappa(v)) for v,a in J(p).items() if kappa(v)!=k) for p in ps] for w in ps]
        print('top cluster',j,'kappa',k,'tau',T,'partitions',ps,'reduced K',K,flush=True)
        import sympy as sp
        M=sp.Matrix(K);f=M.charpoly().as_poly()
        print('charpoly',f.as_expr(),'simple',f.gcd(f.diff()).degree()==0,flush=True)

if __name__=='__main__':
    import sys
    neutral_check(int(sys.argv[1]) if len(sys.argv)>1 else 15)
    higher_top()
