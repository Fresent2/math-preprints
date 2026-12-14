"""Independent rational verification of six all-spin positivity proofs.

Rather than evaluating any Legendre recurrence we triangularly expand the
power series in the SL(2) basis. Each entire Newton polynomial is checked
on a unisolvent triangular lattice. No optimization is used.
"""
from fractions import Fraction as Q
from itertools import permutations
from functools import lru_cache
from pathlib import Path
from math import comb
import json
FILE=Path(__file__).resolve().parents[1]/"certificates"/"lattice_families.json"

def check(c,s):
    if not c:raise ArithmeticError(s)

@lru_cache(None)
def series(t,b,N):
    # z^t (1-z)^(-b) = sum c[h] k_{2h}(z) through power N, k_0=1.
    c=[Q(0)]*(N+1)
    r=Q(1)
    for l in range(N+1-t):
        c[t+l]=r
        r*=Q(b+l,l+1)
    for h in range(1,N+1):
        r=c[h]
        for l in range(N-h):
            r*=Q((h+l)**2,(2*h+l)*(l+1))
            c[h+l+1]-=r
    return c
def summands(powers,N):
    return [(w,series(t,b,N),series(t-1,b,N)) for w,t,b in powers]
def wedge(terms,m,n):
    # weight / (ell+1), m+1 high index, n+1 low index.
    return sum(w*(f[m+1]*g[n+1]-g[m+1]*f[n+1]) for w,f,g in terms)
@lru_cache(None)
def ratio(k):
    r=k//2
    b=Q(comb(2*r,r)**2,16**r)
    if k%2:b*=k*k
    return b/comb(2*k,k)
def positivity(row):
    T=row["T"];D=row["degree"]
    # Ordered as multiples of sums over all six permutations, repeats included.
    expected=[
        [[1,2,0,0],[1,1,1,0]], [[1,3,1,0],[1,2,1,1]],
        [[1,3,1,1],[1,2,2,1]], [[1,4,2,1],[1,3,2,2]],
        [[11,4,2,2],[2,3,3,2]], [[1,5,3,2],[1,4,3,3]]]
    check(row["recipe"]==expected[T-1] and D==4*(T//2+2),"family or degree")
    a=Q(3*T+4+(1-T%2),2)
    def powers():
        for w,*o in row["recipe"]:
            for i,j,k in permutations(o):
                check(Q(3,2)+i+j+k==a and i+j+1>=T,"support")
                yield w,i+j+1,i+Q(1,2)
    base=max(T-2,0)
    cutoff=base+2*D+4
    terms=summands(powers(),cutoff)
    if T==1:
        for l in range(0,cutoff,2):
            check(wedge(terms,l,-1)==2*ratio(l),"lowest twist")
    signs=[]
    check(len(row["coefficients"])==2,"both parities required")
    for q,t in enumerate([base,base+1]):
        r=row["coefficients"][q]
        nodes=[(i,j) for i in range(D+1) for j in range(D+1-i)]
        check(len(r)==len(nodes),"number of Newton coefficients")
        coeff={(i,j):Q(v) for (i,j),v in zip(nodes,r)}
        check(min(coeff.values())>=0 and coeff[0,0]>0,"strict positivity")
        values={key:v for key,v in coeff.items() if v}
        for x,y in nodes:
            n=t+2*x;m=n+2*y+1
            odd=m if m%2 else n
            den=odd*(odd+1) if T==1 else 1
            val=sum(v*comb(x,i)*comb(y,j) for (i,j),v in values.items() if i<=x and j<=y)
            p=wedge(terms,m,n)
            check(p==ratio(m)*ratio(n)*val/den,f"triangular inversion failed {T,n,m}")
        signs.append([str(coeff[0,0]),len(values),len(nodes)-len(values)])
    return {"T":T,"external":str(a),"degree":D,"signs_constant_positive_zero":signs}

def low_tests():
    # r labels spin-zero dimension 2(T+r).
    def scalar(T,orbit,r):
        a=Q(3*T+sum(orbit),2)
        walks=[(1,T+i,a-T-j) for i,j,k in sorted(set(permutations(orbit)))]
        return wedge(summands(walks,T+r),T+r-1,T+r-2)
    out={}
    for T in [1,3,5]:
        c=scalar(T,(1,1,0),2)
        check(c==Q(T*T*(T*T-32*T+16),64*(2*T-1)*(2*T+1))<0,"degree two")
        out[str(T)]=str(c)
    for T in [2,4,6]:
        r=scalar(T,(2,1,0),0)
        check(r==2 and scalar(T,(1,1,1),0)==0,"degree three leading")
        a,b=[scalar(T,o,2) for o in [(2,1,0),(1,1,1)]]
        c,d=[scalar(T,o,5) for o in [(2,1,0),(1,1,1)]]
        check(b<0<d and -a/b<-c/d,"inconsistent linear inequalities")
        out[str(T)]=[str(-a/b),str(-c/d)]
    return out

def verify(file=FILE,verbose=True):
    data=json.loads(Path(file).read_text(encoding="ascii"))
    check([r["T"] for r in data["families"]]==list(range(1,7)),"family count")
    result={"positive_families":[positivity(f) for f in data["families"]],"small_degree_exclusions":low_tests()}
    if verbose:print(json.dumps(result,indent=1))
    return result
if __name__=="__main__":verify()

