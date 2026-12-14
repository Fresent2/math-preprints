"""Exact mode proof of the commutation relations, independent of cylinder residues.
No CAS. Run from any directory. Variables are signed grade changes, not mode indices.
For a k-fold matching the contraction sum is polynomial on the two half-lines
by reciprocity. Symmetrise the external variables, then set the last to minus
the sum of the rest. All arithmetic is rational.
"""
import json
from pathlib import Path
from fractions import Fraction as Q
from functools import cache
from itertools import product, permutations
from math import factorial
from collections import Counter, defaultdict

def times(A,B): return [sum((A[i]*B[n-i] for i in range(len(A)) if 0<=n-i<len(B)),Q(0)) for n in range(len(A)+len(B)-1)]
@cache
def sums(powers):
    # number of positive compositions of s weighted by prod p_i^powers[i].
    # z+... representation has denominator (1-z)^(sum(powers)+len(powers)).
    d=sum(powers)+len(powers)-1
    v=[int(i==0) for i in range(d+1)]
    for p in powers:
        v=[sum(v[i-j]*j**p for j in range(1,i+1)) for i in range(d+1)]
    # Newton forward interpolation.
    a=[Q(0)]*(d+1); poly=[1]
    for k in range(d+1):
        for i,x in enumerate(poly):a[i]+=Q(x*v[0],factorial(k))
        poly=times(poly,[-k,1])
        v=[y-x for x,y in zip(v,v[1:])]
    assert a[0]==0 and all(x==0 or (t-d)%2==0 for t,x in enumerate(a))
    return tuple(a)
@cache
def multis(n,k):
    if k==0:return [((),1)] if n==0 else []
    return [((i,)+e, b*factorial(n)//(factorial(i)*factorial(n-i))) for i in range(n+1)
            for e,b in multis(n-i,k-1)]
def slots(x=(),z=(),b=()):
    return tuple((s,i) for s,grp in zip((1,-1,0),(x,z,b)) for i in grp)
def match(A,B,left=(),paired=(),sign=1):
    if not A:
        if paired and left and B:yield left,B,tuple(sorted(paired)),sign
        return
    a=A[0]
    yield from match(A[1:],B,left+(a,),paired,sign)
    for i,b in enumerate(B):
        if a[0]+b[0]==0:
            yield from match(A[1:],B[:i]+B[i+1:],left,paired+(1+a[1]+b[1],),sign*(-1)**a[1])
@cache
def orbit(sl):
    parts=[tuple(i for x,i in sl if x==s) for s in (1,-1,0)]
    return [((len(parts[0]),len(parts[1]),len(parts[2])),a+b+c)
            for a,b,c in product(*(sorted(set(permutations(part))) for part in parts))]
@cache
def hyper(sl):
    out=Counter()
    for species,v in orbit(sl):
        for e,c in multis(v[-1],len(v)-1):
            out[species,tuple(x+y for x,y in zip(v,e))]+=c*(-1)**v[-1]
    return {k:c for k,c in out.items() if c}
def collect(poly):
    # A monomial in elementary fields is the average over indicated slots.
    out=defaultdict(Q)
    for (i,h,sl),a in poly.items():
        o=orbit(sl)
        for (sizes,e),c in hyper(sl).items():
            out[i,h,sizes,e]+=a*c/len(o)
    return {k:x for k,x in out.items() if x}
def append(P,i,h,c,x=(),z=(),b=()):
    P[i,h,slots(x,z,b)]+=Q(c)
def read_u():
    P=defaultdict(Q)
    for i,level in enumerate(json.loads((Path(__file__).parent/'charge_U.json').read_text(encoding='utf-8'))):
        for t in level:
            append(P,i,t['H_power'],t['coeff'],t['x'],t['z'],t['b'])
    return P
def read_b():
    P=defaultdict(Q)
    append(P,0,2,'3/2',b=[0,0])
    append(P,0,1,-2,[1],[0])
    append(P,0,0,'-3/2',b=[2,0])
    append(P,0,0,'2/3',[0],[0])
    append(P,0,0,'-8/3',[2],[0])
    append(P,0,0,-2,[0,0],[0,0])
    append(P,1,1,'3/2',b=[0]*3)
    append(P,1,1,3,[0],[0],[0])
    append(P,1,0,1,[0],[1],[0])
    append(P,1,0,-1,[1],[0],[0])
    append(P,2,0,'3/8',b=[0]*4)
    append(P,2,0,'3/2',[0],[0],[0,0])
    append(P,2,0,'3/2',[0,0],[0,0])
    append(P,2,0,'5/4',b=[2,0])
    append(P,2,0,'5/2',[2],[0])
    return P
def adj(P):
    out=defaultdict(Q)
    for (i,h,sl),a in P.items():
        out[i,h,tuple((-s,k) for s,k in sl)]+=(-1)**sum(k for s,k in sl)*a
    return out
def bracket(P,R):
    poly=defaultdict(Q)
    count=Counter()
    for (i,h,A),a in P.items():
        for (j,g,B),b in R.items():
            for l,r,c,sign in match(A,B):
                count[len(c)]+=1
                for t,f in enumerate(sums(c)):
                    if not f:continue
                    for e,m in multis(t,len(l)):
                        sl=tuple(sorted(r+tuple((s,u+y) for (s,u),y in zip(l,e))))
                        poly[i+j,h+g,sl]+=a*b*f*sign*m
    return {k:c for k,c in poly.items() if c},count
def verify():
    B=read_b(); U=read_u()
    assert len(U)==93 and len(B)==15
    for name,X in [('B',B),('U',U)]:
        assert collect(X)==collect(adj(X))
        print(name,len(X),'terms, Hall adjoint OK')
    P,n=bracket(B,U)
    print('labelled matchings by contraction count',dict(n))
    print('nonzero monomials before restricting to total frequency zero',len(P))
    print('by power of u',dict(sorted(Counter(k[0] for k in P).items())))
    D=collect(P)
    print('residual coefficients on the hyperplane',len(D))
    assert not D
    # Negative control: remove one derivative term from B_1.
    B.pop((1,0,slots([0],[1],[0])))
    D=collect(bracket(B,U)[0])
    assert D
    print('control with a missing mixed term, residual coefficients',len(D))
    print('PASS exact signed-frequency identities at every grade')
if __name__=='__main__':verify()
