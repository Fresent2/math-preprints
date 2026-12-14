"""Exact u^2 normal form of the maximal neutral cluster at gamma=0.
Uses sparse Schur scattering, independently of the Ward Verma matrix code.
"""
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from neutral_schur import partitions,content,kappa,tau,move,J

@lru_cache(None)
def J5(p):
    out=defaultdict(int)
    for r in range(1,sum(p)+1):
        for v,c in move(p,-r).items():
            for w,b in move(v,r).items():out[w]+=r**4*b*c
    return dict(out)

@lru_cache(None)
def labels(p):
    c=content(p);return (sum(p),2*sum(c),sum(x*x for x in c),sum(x**3 for x in c))

@lru_cache(None)
def vec(p):
    k=kappa(p)
    return {v:F(a,k-kappa(v)) for v,a in J(p).items() if kappa(v)!=k}

@lru_cache(None)
def vmat(p):
    out={v:F(3,2)*a for v,a in J(p).items() if v!=p}
    out[p]=F(9,2)*tau(p) # common grade scalar removed
    return out

@lru_cache(None)
def apply_v(p):
    out=defaultdict(F)
    for v,a in vec(p).items():
        for w,b in vmat(v).items():out[w]+=a*b
    return dict(out)

def entry(p,q):
    assert labels(p)[:3]==labels(q)[:3]
    vp,vq=vec(p),vec(q);V=apply_v(p)
    s=sum(a*(V.get(w,0)-F(9,2)*tau(p)*vp.get(w,0)) for w,a in vq.items())
    return -F(2,15)*(J5(p).get(q,0)-(sum(p) if p==q else 0))+F(1,2)*s

def crosscheck(N=5):
    from ward_neutral_jet import zeta,mod,P
    for n in range(1,N+1):
        for p in partitions(n):
            a=entry(p,p); b=zeta(0,n,F(0),F(0),F(0),p)
            assert mod(a)==b,(p,a,mod(a),b)
        print('Ward crosscheck gamma=0 grade',n,len(partitions(n)),flush=True)

def collision(n=24):
    groups=defaultdict(list)
    for p in partitions(n):groups[labels(p)].append(p)
    for ps in groups.values():
        if len(ps)>1:
            K=[[entry(p,q) for q in ps] for p in ps]
            print('collision',n,ps,'matrix',K,flush=True)
            import sympy as s
            M=s.Matrix(K); pol=M.charpoly().as_poly();print('simple:',pol.gcd(pol.diff()).degree()==0,flush=True)
            assert M==M.T

if __name__=='__main__':
    import sys
    if sys.argv[1]=='crosscheck':crosscheck(int(sys.argv[2]))
    elif sys.argv[1]=='collision':collision(int(sys.argv[2]))
