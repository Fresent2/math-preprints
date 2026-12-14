"""First inverse-H coefficient of the charged eigenvalue.
Signed word +a for x_{-a}, -a for z_{-a}. Exact, with no H specialization.
"""
from collections import Counter,defaultdict
from functools import cache
from fractions import Fraction as F
from math import comb
from itertools import combinations, combinations_with_replacement

@cache
def h2(n):
    return sum((F(1,k*k) for k in range(1,n+1)),F(0))

def sign(a):return 1 if a>0 else -1

@cache
def single(a):
    n=abs(a)
    return sign(a)*4*n*n*(n*n*h2(n-1)-F((n-1)*(5*n+2),3))

@cache
def repeat(a,b):
    # unordered multiset a,a,b in the binomial basis
    return F(4*a*a*abs(b)*(2*a-b),(a-b)**2) if a!=b else F(0)

@cache
def pair(a,b):
    if a==b:
        n=abs(a)
        return sign(a)*4*n*n*(n*n*h2(n-1)-(n-1))
    return repeat(a,b)+repeat(b,a)-8*abs(a*b)*(a+b)

def jet(w):
    m=Counter(w)
    return (sum(single(a)*t+pair(a,a)*comb(t,2) for a,t in m.items())
            +sum(pair(a,b)*m[a]*m[b] for a,b in combinations(m,2))
            +sum(repeat(a,b)*comb(t,2)*m[b] for a,t in m.items() if t>=2 for b in m if b!=a))

def jet_poly(w):
    """tau(w extended by +1 to charged grade d) in ascending powers of d."""
    m=Counter(w); assert 1 not in m
    e=sum(abs(a) for a in w)
    A=jet(w)
    B=sum(pair(1,a)*t+repeat(a,1)*comb(t,2) for a,t in m.items())
    C=sum(repeat(1,a)*t/2 for a,t in m.items())
    return (A-e*B+e*(e+1)*C,B-(2*e+1)*C,C)

def check(n=12,r=7):
    # Direct action of T followed by its adjoint, from the historical representation.
    from dres import res
    from dp import ws
    hits=[0,0]
    for k in range(1,4):
        for w in combinations_with_replacement(tuple(a for a in range(-r,r+1) if a),k):
            z=jet(w)
            assert z==res(w),(w,z,res(w))
            hits[0]+=1
    print('Tested all words of length 1, 2, 3 on signed frequencies through',r,hits[0],flush=True)
    for d in range(n+1):
        for q in range(-d,d+1):
            for w in ws(d,q):
                z=jet(w)
                assert z==res(w),(w,z,res(w))
                x=tuple(a for a in w if a!=1)
                p=jet_poly(x)
                assert z==sum(b*d**i for i,b in enumerate(p)),(w,z,p)
                hits[1]+=1
    print('Tested arbitrary lengths through charged grade',n,hits[1],flush=True)
    from fourth import pair41,pair78
    for a,b in [pair41,pair78]:
        print('grade',sum(map(abs,a)),'first inverse-H gap',jet(a)-jet(b))
        assert jet(a)!=jet(b)
    print('PASS via direct scattering sums for the charged pencil')
if __name__=='__main__':check()
