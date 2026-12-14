"""Free-boson contraction of the reduced SU(2) WZNW spin-3 charge.
Symbolic matrices for fixed highest-weight defect m, n >= 2m.
The variable n denotes the depth. x_j,y_j,z_j are oscillator creators of
charges +1,0,-1, with [x_j^*, x_j]=j etc (bilinear x,z paired).
"""
import sympy as S
from functools import lru_cache
from collections import defaultdict
from itertools import product
n=S.Symbol('n',integer=True)
P0=S.Integer(1) # neutral zero-mode momentum

def states(m):
    """All tails other than x_1 with cost m. n>=2m makes all tails legal."""
    modes=[(j,t) for j in range(1,m+2) for t in range(3) if 0<j-(1-t)<=m]
    def rec(i,d,w):
        if d==0:
            yield tuple(w); return
        if i==len(modes):return
        a=modes[i]; c=a[0]-1+a[1]
        for r in range(d//c+1):yield from rec(i+1,d-r*c,w+[a]*r)
    return list(rec(0,m,[]))

def plus(d,w,c):
    if c!=0:d[w]=S.expand(d.get(w,0)+c)
    if d.get(w)==0:d.pop(w,None)

# monomials: (integer shift of exponent of x_1 from n, other modes sorted)
E=(1,0)
def create(w,a):
    p,b=w
    return (p+1,b) if a==E else (p,tuple(sorted(b+(a,))))
def annih(w,a):
    p,b=w
    if a==E:return (p-1,b),n+p
    r=b.count(a)
    if not r:return w,0
    i=b.index(a);return (p,b[:i]+b[i+1:]),r

def modes(w):return set(w[1])|{E}
def vir(j,w):
    d={}
    # shift mode r -> r-j, coefficient r
    for a in modes(w):
        r,t=a
        if r-j>0:
            u,c=annih(w,a)
            if c!=0:plus(d,create(u,(r-j,t)),r*c)
    if j>0:
        u,c=annih(w,(j,1))
        if c!=0:plus(d,u,P0*j*c)
        for r in range(1,j):
            for t in range(3):
                u,c=annih(w,(r,t)); v,b=annih(u,(j-r,2-t))
                if c!=0 and b!=0:plus(d,v,S.Rational(r*(j-r),2)*c*b)
    else:
        plus(d,create(w,(-j,1)),P0)
        for r in range(1,-j):
            for t in range(3):plus(d,create(create(w,(r,t)),(-j-r,2-t)),S.Rational(1,2))
    return d

def charge(m,w):
    d={}
    # subtract common scalar (2/3)n
    plus(d,w,S.Rational(2,3)*(w[0]+sum(r**3 for r,t in w[1])))
    for j in range(1,m+1):
        for u,c in vir(j,w).items():
            for v,b in vir(-j,u).items():plus(d,v,2*c*b)
    return d

def matrix(m):
    bs=[(-sum(r for r,t in b),b) for b in states(m)]
    inds={w:i for i,w in enumerate(bs)}
    M=S.zeros(len(bs))
    for j,w in enumerate(bs):
        for v,c in charge(m,w).items():
            # pair terms with impossible exponent may occur only for n<2m
            M[inds[v],j]=c
    return bs,M

if __name__=='__main__':
    import sys
    for m in map(int,sys.argv[1:] or ['1','2','3']):
        bs,M=matrix(m)
        print('m',m,'dim',len(bs),'basis',bs,flush=True)
        if m<=2:print(M,flush=True)
        x=S.Symbol('x'); cp=M.charpoly(x).as_expr(); print('charpoly factors:',S.factor(cp),flush=True)
        if m<=2:
            D=S.factor(S.discriminant(cp,x)); print('discriminant:',D,flush=True)
            print('integer roots:',S.polys.polytools.ground_roots(D,n),flush=True)
